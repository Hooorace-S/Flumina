"""Maintain EMA weights and save or restore state for epoch-boundary training resumes."""

import os
import random
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from source.checkpoints import CheckpointRecord, TopKCheckpointManager, save_run_file
from source.config import TrainingConfig
from source.core.lr_scheduler import CosineLRScheduler
from source.paths import REPOSITORY_ROOT, resolve_dataset_root
from source.utils.runtime import clone_state_dict, load_model_state_dict, unwrap_model


def _swap_named_tensors(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    shadow_tensors: dict[str, torch.Tensor],
) -> None:
    """
    Exchange live and EMA values while preserving tensor storage.

    Args:
        named_tensors (Iterable[tuple[str, torch.Tensor]]): Live named tensors with shapes matching their EMA counterparts.
        shadow_tensors (dict[str, torch.Tensor]): EMA tensors with the same names and shapes;
            each side keeps its device and dtype.
    """

    for name, tensor in named_tensors:
        shadow = shadow_tensors[name]
        live_value = tensor.detach().clone()
        tensor.copy_(shadow.to(device=tensor.device, dtype=tensor.dtype))
        shadow.copy_(live_value.to(device=shadow.device, dtype=shadow.dtype))


class StatefulEMA:
    """
    Exponential moving average of model parameters with copied buffers.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        """
        Args:
            model (nn.Module): Model used to initialize shadow parameters and buffers.
            decay (float): Exponential decay strictly between zero and one.
        """
        self.decay = float(decay)
        self.num_updates = 0
        base_model = unwrap_model(model)
        self.shadow_params = {
            name: parameter.detach().clone()
            for name, parameter in base_model.named_parameters()
        }
        self.shadow_buffers = {
            name: buffer.detach().clone() for name, buffer in base_model.named_buffers()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """
        Average parameters and copy buffers from the live model.

        Args:
            model (nn.Module): Model with parameter and buffer names and shapes matching the EMA state. Values are converted to
                shadow dtypes/devices.
        """

        base_model = unwrap_model(model)
        if self.shadow_params:
            parameters = dict(base_model.named_parameters())
            shadows = list(self.shadow_params.values())
            live = [
                parameters[name].to(shadow)
                for name, shadow in self.shadow_params.items()
            ]
            # Preserve the two rounding steps of the original multiply and add.
            torch._foreach_mul_(shadows, self.decay)
            torch._foreach_add_(shadows, live, alpha=1.0 - self.decay)
        for name, buffer in base_model.named_buffers():
            shadow = self.shadow_buffers[name]
            shadow.copy_(buffer.detach().to(device=shadow.device, dtype=shadow.dtype))
        self.num_updates += 1

    @contextmanager
    def use_ema_weights(self, model: nn.Module) -> Iterator[None]:
        """
        Temporarily replace live model values with EMA values.

        Args:
            model (nn.Module): Model whose named tensors match the EMA state.

        Yields:
            None: Control with EMA weights installed; live values are restored when the context exits, including on exceptions.
        """

        base_model = unwrap_model(model)
        current_params = tuple(base_model.named_parameters())
        current_buffers = tuple(base_model.named_buffers())
        with torch.no_grad():
            _swap_named_tensors(current_params, self.shadow_params)
            _swap_named_tensors(current_buffers, self.shadow_buffers)
        try:
            yield
        finally:
            with torch.no_grad():
                _swap_named_tensors(current_params, self.shadow_params)
                _swap_named_tensors(current_buffers, self.shadow_buffers)

    def state_dict(self) -> dict[str, Any]:
        """
        Serialize EMA progress and independent CPU tensor copies.

        Returns:
            dict[str, float | int | dict[str, torch.Tensor]]: Decay, update count, and named parameter/buffer copies preserving
                source shapes and dtypes.
        """

        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow_params": clone_state_dict(self.shadow_params),
            "shadow_buffers": clone_state_dict(self.shadow_buffers),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """
        Restore EMA settings and tensors after checking names and shapes.

        Args:
            state_dict (Mapping[str, float | int | Mapping[str, torch.Tensor]]): Saved decay, update count,
                parameters, and buffers.
        """

        decay = float(state_dict["decay"])
        if not 0.0 < decay < 1.0:
            raise ValueError(f"Checkpoint EMA decay must be in (0, 1), got {decay}.")

        shadow_params = state_dict.get("shadow_params")
        shadow_buffers = state_dict.get("shadow_buffers")
        if not isinstance(shadow_params, Mapping) or not isinstance(
            shadow_buffers, Mapping
        ):
            raise TypeError(
                "EMA checkpoint must contain parameter and buffer mappings."
            )

        self._load_tensor_mapping("parameter", self.shadow_params, shadow_params)
        self._load_tensor_mapping("buffer", self.shadow_buffers, shadow_buffers)
        self.decay = decay
        self.num_updates = int(state_dict.get("num_updates", 0))
        if self.num_updates < 0:
            raise ValueError("EMA num_updates cannot be negative.")

    @staticmethod
    def _load_tensor_mapping(
        kind: str,
        destination: dict[str, torch.Tensor],
        source: Mapping[str, Any],
    ) -> None:
        """
        Copy checkpoint tensors into existing storage after validation.

        Args:
            kind (str): Inventory name used in errors.
            destination (dict[str, torch.Tensor]): Tensors whose storage, dtype, and device are retained.
            source (Mapping[str, torch.Tensor]): Saved tensors with matching names and shapes, converted to the destination
                dtype and device.
        """

        tensor_source = {
            str(name): value
            for name, value in source.items()
            if isinstance(value, torch.Tensor)
        }
        if len(tensor_source) != len(source):
            raise TypeError(f"EMA {kind} state contains non-tensor values.")
        missing = sorted(destination.keys() - tensor_source.keys())
        extra = sorted(tensor_source.keys() - destination.keys())
        if missing or extra:
            raise ValueError(
                f"EMA {kind} inventory changed; missing={missing}, extra={extra}."
            )
        mismatched = {
            name: (tuple(tensor.shape), tuple(tensor_source[name].shape))
            for name, tensor in destination.items()
            if tensor.shape != tensor_source[name].shape
        }
        if mismatched:
            raise ValueError(f"EMA {kind} shapes changed: {mismatched}.")
        for name, value in tensor_source.items():
            tensor = destination[name]
            tensor.copy_(value.detach().to(device=tensor.device, dtype=tensor.dtype))


def _relative_dataset_path(data_path: str | Path, dataset_name: str) -> str:
    """
    Resolve the actual dataset directory relative to the repository.

    Args:
        data_path (str | Path): Shared data parent or direct processed dataset root.
        dataset_name (str): Training dataset directory name.

    Returns:
        str: Normalized dataset path for resume identity comparisons.
    """
    dataset_root = resolve_dataset_root(data_path, dataset_name)
    return os.path.relpath(dataset_root.resolve(strict=False), REPOSITORY_ROOT)


def _training_identity(args: TrainingConfig) -> dict[str, Any]:
    """
    Collect normalized settings used to validate training continuation.

    Args:
        args (TrainingConfig): Requested training configuration.

    Returns:
        dict[str, str | int | float | bool | list[int] | None]: Resume identity, including the optimizer, schedule, and
            repository-relative run path.
    """
    return {
        "run_id": args.run_id,
        "model_name": args.model_name,
        "model_variant": args.model_variant,
        "decoder": args.decoder,
        "augmentation": args.augmentation,
        "dataset_name": args.dataset_name,
        "data_path": _relative_dataset_path(args.data_path, args.dataset_name),
        "in_channels": args.in_channels,
        "num_classes": args.num_classes,
        "crop_size": [int(size) for size in args.crop_size],
        "batch_size": args.batch_size,
        "base_lr": args.base_lr,
        "weight_decay": args.weight_decay,
        "optimizer_eps": args.optimizer_eps,
        "adam_beta1": args.adam_beta1,
        "adam_beta2": args.adam_beta2,
        "num_epochs": args.num_epochs,
        "iter_per_epoch": args.iter_per_epoch,
        "warmup_ratio": args.warmup_ratio,
        "warmup_lr": args.warmup_lr,
        "min_lr": args.min_lr,
        "grad_clip": args.grad_clip,
        "overlap": args.overlap,
        "top_k": args.top_k,
        "validation_interval": args.validation_interval,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "mixed_precision": args.mixed_precision,
        "gradient_checkpointing": args.gradient_checkpointing,
        "num_workers": args.num_workers,
        "persistent_workers": args.persistent_workers,
        "prefetch_factor": args.prefetch_factor,
        "validation_start_epoch": args.validation_start_epoch,
        "checkpoint_interval": args.checkpoint_interval,
        "compile": args.compile,
        "use_ema": args.use_ema,
        "ema_decay": args.ema_decay,
        "optimizer": "adamw",
        "lr_scheduler": "cosine",
        "run_dir": os.path.relpath(args.run_dir.resolve(), REPOSITORY_ROOT),
    }


def _validate_training_identity(state: Mapping[str, Any], args: TrainingConfig) -> None:
    """
    Check saved settings against the requested resume configuration.

    Args:
        state (Mapping[str, Any]): Training checkpoint containing an identity mapping.
        args (TrainingConfig): Requested configuration and resume policy.
    """
    stored = state.get("identity")
    if not isinstance(stored, Mapping):
        raise ValueError("Training state is missing its configuration identity")
    stored = dict(stored)
    stored.setdefault("decoder", "original")
    # Checkpoints predating the mode selector used the basic transform sequence.
    stored.setdefault("augmentation", "basic")
    # Retired selectors must describe the fixed membership used for continuation.
    for name, default in (("split_type", "Normal"), ("train_ratio", None)):
        if stored.get(name, default) != default:
            raise ValueError(f"Resume state uses unsupported {name}: {stored[name]!r}")
    if "data_path" in stored and isinstance(stored.get("dataset_name"), str):
        stored["data_path"] = _relative_dataset_path(
            REPOSITORY_ROOT / stored["data_path"],
            stored["dataset_name"],
        )
    if "run_dir" in stored:
        stored["run_dir"] = os.path.relpath(
            REPOSITORY_ROOT / stored["run_dir"], REPOSITORY_ROOT
        )
    expected = _training_identity(args)
    if args.allow_nonexact_resume:
        for name in (
            "num_workers",
            "persistent_workers",
            "prefetch_factor",
            "checkpoint_interval",
        ):
            del expected[name]
    changed = [name for name, value in expected.items() if stored.get(name) != value]
    if changed:
        raise ValueError(
            f"Resume configuration fields changed or missing: {sorted(changed)}"
        )


def _load_state_payload(path: Path, args: TrainingConfig) -> Mapping[str, Any]:
    """
    Load training state and validate its identity and resume contract.

    Args:
        path (Path): Requested last_state.pth path for this run.
        args (TrainingConfig): Requested configuration and resume policy.

    Returns:
        Mapping[str, Any]: Supported training-state payload after validation.
    """
    run_dir = args.run_dir
    directory = run_dir / "checkpoints"
    expected = directory / "last_state.pth"
    if any(member.is_symlink() for member in (run_dir, directory, path, expected)):
        raise ValueError("Resume paths cannot be symlinks")
    if path.resolve(strict=True) != expected.resolve(strict=True) or not path.is_file():
        raise ValueError(f"Resume must use this run's state: {expected}")

    state = torch.load(expected, map_location="cpu", weights_only=False)
    if not isinstance(state, Mapping):
        raise ValueError(f"Unsupported training state: {expected}")
    _validate_training_identity(state, args)
    contract = state.get("resume_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("Training state is missing its resume contract")
    if contract.get("granularity") != "configured_checkpoint_boundary":
        raise ValueError("Training state has an unsupported resume contract")
    interval = contract.get("checkpoint_interval")
    if type(interval) is not int or interval <= 0:
        raise ValueError("Training state has an invalid checkpoint interval")
    if interval != args.checkpoint_interval and not args.allow_nonexact_resume:
        raise ValueError("Checkpoint interval changed on exact resume")
    if (
        contract.get("exact_resume_supported") is not True
        and not args.allow_nonexact_resume
    ):
        raise ValueError(
            f"This state cannot be resumed exactly: {contract.get('reason', '')}"
        )
    return state


def prepare_run_directory(args: TrainingConfig) -> Path:
    """
    Create an empty run directory or validate the requested resumed run.

    Args:
        args (TrainingConfig): Run path, configuration identity, and resume settings.

    Returns:
        Path: Prepared run directory.
    """

    run_dir = args.run_dir
    if args.resume is None:
        if run_dir.is_symlink():
            raise FileExistsError(
                f"Refusing to use a symlink as a fresh run: {run_dir}"
            )
        if run_dir.exists() and (not run_dir.is_dir() or any(run_dir.iterdir())):
            raise FileExistsError(
                f"Refusing to mix a fresh run with existing artifacts: {run_dir}"
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    _load_state_payload(Path(args.resume), args)
    return run_dir


def _loader_random_state(loader: DataLoader) -> dict[str, Any]:
    """
    Capture worker settings and the generator shared by the loader and its sampler.

    Args:
        loader (DataLoader): Seeded training or validation loader.

    Returns:
        dict[str, Any]: Worker settings and the historical named generator inventory.
    """
    generator = cast(torch.Generator, loader.generator)
    return {
        "num_workers": loader.num_workers,
        "persistent_workers": loader.persistent_workers,
        "generators": [
            {
                "name": "loader.generator",
                "state": generator.get_state().detach().cpu().clone(),
            }
        ],
    }


def _exact_resume_blockers(train_loader: DataLoader) -> tuple[str, ...]:
    """
    Describe training workers whose local augmentation RNG cannot be recovered.

    Args:
        train_loader (DataLoader): Training loader built with the configured worker count.

    Returns:
        tuple[str, ...]: Historical resume diagnostics, empty when exact continuation is supported.
    """
    workers = train_loader.num_workers
    if workers == 0:
        return ()
    suffix = " with persistent workers" if train_loader.persistent_workers else ""
    return (
        f"configuration uses num_workers={workers}",
        f"training loader uses {workers} workers{suffix}",
    )


def _resume_contract(
    args: TrainingConfig,
    train_loader: DataLoader,
) -> dict[str, Any]:
    """
    Describe the checkpoint boundary and supported resume guarantees.

    Args:
        args (TrainingConfig): Checkpoint interval and worker settings.
        train_loader (DataLoader): Training loader with the configured worker count.

    Returns:
        dict[str, str | int | bool | None]: Checkpoint boundary, interval, exact-resume status, and optional blocker reason.
    """

    blockers = _exact_resume_blockers(train_loader)
    reason = None
    if blockers:
        reason = (
            "; ".join(blockers)
            + ". Worker-local Python/NumPy augmentation RNG is not serializable; "
            "start the run with --num-workers 0 to enable exact resume"
        )
    return {
        "granularity": "configured_checkpoint_boundary",
        "checkpoint_interval": int(args.checkpoint_interval),
        "exact_resume_supported": not blockers,
        "reason": reason,
    }


def _restore_loader_random_state(
    loader: DataLoader,
    payload: object,
    *,
    role: str,
    allow_worker_change: bool = False,
) -> None:
    """
    Restore named loader/sampler generators and check worker settings.

    Args:
        loader (DataLoader): Destination training or validation loader.
        payload (object): Saved mapping of worker settings and generator byte-state tensors.
        role (str): Loader name used in compatibility errors.
        allow_worker_change (bool): Permit different worker settings on resume.
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"Missing {role} loader RNG state")
    saved_settings = (payload["num_workers"], payload["persistent_workers"])
    if not allow_worker_change and saved_settings != (
        loader.num_workers,
        loader.persistent_workers,
    ):
        raise ValueError(f"{role} loader worker settings changed on exact resume")
    entries = payload["generators"]
    if len(entries) != 1 or entries[0]["name"] != "loader.generator":
        raise ValueError(f"{role} loader generator inventory changed")
    generator = cast(torch.Generator, loader.generator)
    generator.set_state(entries[0]["state"].detach().cpu())


def _restore_cuda_random_state(
    payload: object, *, allow_device_change: bool = False
) -> None:
    """
    Restore CUDA random states by logical device index.

    Args:
        payload (list[torch.Tensor] | tuple[torch.Tensor, ...] | None): Saved CPU byte-state tensors, one per CUDA device, or no
            CUDA state.
        allow_device_change (bool): Restore overlapping device indices when the saved and current device counts differ.
    """
    if payload is None or not torch.cuda.is_available():
        return
    if not isinstance(payload, (list, tuple)):
        raise ValueError("Invalid CUDA RNG inventory")
    count = torch.cuda.device_count()
    if len(payload) != count and not allow_device_change:
        raise ValueError(
            "CUDA device count changed; use --allow-nonexact-resume to restore overlapping devices"
        )
    for device, state in enumerate(payload[:count]):
        torch.cuda.set_rng_state(state.detach().cpu(), device=device)


def save_training_state(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: CosineLRScheduler,
    scaler: torch.amp.GradScaler | None,
    args: TrainingConfig,
    *,
    ema: StatefulEMA | None,
    epoch: int,
    successful_updates: int,
    top_checkpoints: Iterable[CheckpointRecord],
    train_loader: DataLoader,
    val_loader: DataLoader,
    pending_validation_epoch: int | None = None,
) -> None:
    """
    Save live weights, optimizer progress and random streams for resuming training.

    Args:
        path (Path): Destination of the resumable training checkpoint.
        model (nn.Module): Live model supplying unwrapped training weights.
        optimizer (Optimizer): Optimizer supplying parameter-group and update state.
        scheduler (CosineLRScheduler): Learning-rate schedule and progress.
        scaler (torch.amp.GradScaler | None): Optional FP16 gradient-scaler state.
        args (TrainingConfig): Configuration identity and resume settings.
        ema (StatefulEMA | None): Optional moving-average state.
        epoch (int): Last completed training epoch.
        successful_updates (int): Total accepted optimizer updates.
        top_checkpoints (Iterable[CheckpointRecord]): Current retained checkpoints.
        train_loader (DataLoader): Training loader supplying generator state.
        val_loader (DataLoader): Validation loader with generator state.
        pending_validation_epoch (int | None): Completed training epoch whose validation must be replayed after resume, or None.
    """
    payload = {
        "identity": _training_identity(args),
        "resume_contract": _resume_contract(args, train_loader),
        "loader_random_state": {
            "training": _loader_random_state(train_loader),
            "validation": _loader_random_state(val_loader),
        },
        "epoch": int(epoch),
        "pending_validation_epoch": pending_validation_epoch,
        "successful_updates": int(successful_updates),
        "model_state_dict": unwrap_model(model).state_dict(),
        "ema_state_dict": None if ema is None else ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": None if scaler is None else scaler.state_dict(),
        "top_checkpoints": [
            {
                "epoch": record.epoch,
                "filename": record.path.name,
                "validation_score": record.validation_score,
            }
            for record in top_checkpoints
        ],
        "random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.random.get_rng_state(),
        "cuda_random_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    save_run_file(path, payload)


def restore_training_state(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: CosineLRScheduler,
    scaler: torch.amp.GradScaler | None,
    ema: StatefulEMA | None,
    manager: TopKCheckpointManager,
    args: TrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    validation_epochs: range,
) -> tuple[int, int, int | None]:
    """
    Restore checkpoint state and the random streams needed for continuation.

    Args:
        path (Path): Full training-state checkpoint path.
        model (nn.Module): Destination model for live training weights.
        optimizer (Optimizer): Optimizer whose update state is restored.
        scheduler (CosineLRScheduler): Scheduler whose progress is restored.
        scaler (torch.amp.GradScaler | None): Optional destination gradient scaler.
        ema (StatefulEMA | None): Optional destination EMA state.
        manager (TopKCheckpointManager): Manager receiving retained checkpoints.
        args (TrainingConfig): Requested training configuration and resume policy.
        train_loader (DataLoader): Training loader receiving saved generator states.
        val_loader (DataLoader): Validation loader to restore.
        validation_epochs (range): Epochs in the configured validation schedule.

    Returns:
        tuple[int, int, int | None]: Completed epoch, accepted-update count, and pending validation epoch, in that order.
    """
    state = _load_state_payload(path, args)
    blockers = _exact_resume_blockers(train_loader)
    if blockers and not args.allow_nonexact_resume:
        raise ValueError(
            "Exact epoch-boundary resume requires --num-workers 0; "
            + "; ".join(blockers)
        )

    epoch = state.get("epoch")
    successful_updates = state.get("successful_updates")
    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or not 0 <= epoch <= args.num_epochs
    ):
        raise ValueError("Training-state epoch is outside the configured schedule")
    if (
        isinstance(successful_updates, bool)
        or not isinstance(successful_updates, int)
        or not 0 <= successful_updates <= epoch * args.iter_per_epoch
    ):
        raise ValueError("Training-state successful_updates is inconsistent with epoch")

    if "pending_validation_epoch" not in state:
        raise ValueError("Training state is missing pending-validation state")
    pending_validation_epoch = state["pending_validation_epoch"]
    saved_checkpoint_interval = state["resume_contract"]["checkpoint_interval"]
    if pending_validation_epoch is not None and (
        isinstance(pending_validation_epoch, bool)
        or not isinstance(pending_validation_epoch, int)
        or pending_validation_epoch != epoch
        or pending_validation_epoch not in validation_epochs
        or not (
            pending_validation_epoch % saved_checkpoint_interval == 0
            or pending_validation_epoch == int(args.num_epochs)
        )
    ):
        raise ValueError("Training state has an invalid pending validation epoch")

    manager.restore(
        state.get("top_checkpoints", ()),
        completed_epoch=epoch,
        pending_validation_epoch=pending_validation_epoch,
        validation_epochs=validation_epochs,
    )

    load_model_state_dict(model, state["model_state_dict"])
    ema_state = state.get("ema_state_dict")
    if ema is not None:
        ema.load_state_dict(cast(Mapping[str, Any], ema_state))
        if ema.num_updates != successful_updates:
            raise ValueError(
                "EMA progress does not match training-state successful_updates"
            )
    elif ema_state is not None:
        raise ValueError("Training state contains EMA state but EMA is disabled")
    optimizer_state = state["optimizer_state_dict"]
    if optimizer.defaults.get("fused"):
        # PyTorch uses the saved flags to place Adam's step counters during load.
        for group in optimizer_state["param_groups"]:
            group.update(fused=True, foreach=None)
    optimizer.load_state_dict(optimizer_state)
    scheduler.load_state_dict(state["scheduler_state_dict"])
    if scheduler.last_update != successful_updates:
        raise ValueError(
            "Scheduler progress does not match training-state successful_updates"
        )
    if scaler is not None and state.get("scaler_state_dict") is not None:
        scaler.load_state_dict(state["scaler_state_dict"])
    random.setstate(state["random_state"])
    np.random.set_state(state["numpy_random_state"])
    torch.random.set_rng_state(state["torch_random_state"])
    _restore_cuda_random_state(
        state.get("cuda_random_state"),
        allow_device_change=args.allow_nonexact_resume,
    )
    loader_random_state = state["loader_random_state"]
    _restore_loader_random_state(
        train_loader,
        loader_random_state.get("training"),
        role="training",
        allow_worker_change=args.allow_nonexact_resume,
    )
    _restore_loader_random_state(
        val_loader,
        loader_random_state.get("validation"),
        role="validation",
        allow_worker_change=args.allow_nonexact_resume,
    )
    manager.commit_inventory()
    return epoch, successful_updates, pending_validation_epoch
