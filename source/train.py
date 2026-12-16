"""Train Flumina and coordinate scheduled validation and checkpoint saves."""

from __future__ import annotations

import gc
import time
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from torch import nn
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from source.checkpoints import (
    CheckpointRecord,
    TopKCheckpointManager,
    save_inference_weights,
    save_run_file,
)
from source.config import TrainingConfig
from source.core.loss_function import SegmentationLoss
from source.core.lr_scheduler import CosineLRScheduler
from source.core.training_state import (
    StatefulEMA,
    prepare_run_directory,
    restore_training_state,
    save_training_state,
)
from source.csv_outputs import initialize_validation_history, write_validation_history
from source.dataset.dataset import TrainingDataset
from source.dataset.triton_augmentation import AugmentationPrefetcher, Crops
from source.logger import Logger
from source.validate import validate_model

if TYPE_CHECKING:
    from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter
    from torch.utils.tensorboard import SummaryWriter


@dataclass(frozen=True, slots=True)
class EpochStats:
    """
    Update counts and scalar summaries for one training epoch.

    Args:
        epoch (int): One-based epoch index.
        attempted_updates (int): Number of batches attempted in the epoch.
        successful_updates (int): Number of accepted optimizer updates.
        nonfinite_skips (int): Updates skipped for nonfinite loss or FP16 overflow.
        mean_loss (float): Mean accepted-update loss, or NaN if none succeeded.
        learning_rate (float): Highest parameter-group rate at the end of the epoch.
    """

    epoch: int
    attempted_updates: int
    successful_updates: int
    nonfinite_skips: int
    mean_loss: float
    learning_rate: float


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """
    Run artifacts and completed training progress.

    Args:
        run_dir (Path): Run artifact directory.
        last_checkpoint (Path): Final inference-weights path.
        top_checkpoints (tuple[CheckpointRecord, ...]): Retained checkpoints in validation-rank order.
        completed_epochs (int): Total completed epochs.
        successful_updates (int): Total accepted optimizer updates.
    """

    run_dir: Path
    last_checkpoint: Path
    top_checkpoints: tuple[CheckpointRecord, ...]
    completed_epochs: int
    successful_updates: int


def train_model(
    model: nn.Module,
    args: TrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    device: torch.device | str,
    writer: SummaryWriter,
    logger: Logger,
) -> TrainingResult:
    """
    Train in the prepared run directory and retain the highest-scoring validation checkpoints.

    Args:
        model (nn.Module): Segmentation model mapping (B, C, D, H, W) images to (B, K, D, H, W) class logits.
        args (TrainingConfig): Training, checkpoint, and validation settings.
        train_loader (DataLoader): Seeded loader yielding raw patches and GPU augmentation parameters.
        val_loader (DataLoader): Seeded loader yielding validation cases and their physical-space metadata.
        device (torch.device | str): Device used for training and validation.
        writer (SummaryWriter): Run's TensorBoard metric writer.
        logger (Logger): Run's text and JSONL logger. The caller opens both outputs after prepare_run_directory succeeds.

    Returns:
        TrainingResult: Run paths, retained checkpoints, and completed progress.
    """

    resolved_device = torch.device(device)
    num_epochs = args.num_epochs
    validation_epochs = range(
        args.validation_start_epoch, num_epochs + 1, args.validation_interval
    )
    if len(validation_epochs) < args.top_k:
        raise ValueError(
            f"top_k={args.top_k} requires at least {args.top_k} validation epochs; "
            f"this schedule provides {len(validation_epochs)}"
        )
    run_dir = args.run_dir
    if not run_dir.is_dir() or run_dir.is_symlink():
        raise ValueError(f"Prepared run directory is invalid: {run_dir}")

    model.to(resolved_device)
    ema = StatefulEMA(model, decay=args.ema_decay) if args.use_ema else None
    if ema is not None:
        logger.write(f"Batched EMA enabled with decay={ema.decay:.6f}.\n")
    optimizer = AdamW(
        model.parameters(),
        lr=args.base_lr,
        weight_decay=args.weight_decay,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.optimizer_eps,
        fused=True,
    )
    scheduler = CosineLRScheduler(args, optimizer)
    loss_function = SegmentationLoss()

    checkpoints_dir = run_dir / "checkpoints"
    top_dir = checkpoints_dir / "top_k"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    if args.resume is None:
        save_run_file(run_dir / "config.json", args.as_dict())
    manager = TopKCheckpointManager(top_dir, args.top_k)

    scaler = (
        torch.amp.GradScaler("cuda")
        if resolved_device.type == "cuda" and args.mixed_precision == "fp16"
        else None
    )
    if args.resume is None:
        start_epoch, successful_updates, pending_validation_epoch = 0, 0, None
    else:
        start_epoch, successful_updates, pending_validation_epoch = (
            restore_training_state(
                Path(args.resume),
                model,
                optimizer,
                scheduler,
                scaler,
                ema,
                manager,
                args,
                train_loader,
                val_loader,
                validation_epochs,
            )
        )
        if args.allow_nonexact_resume:
            logger.write(
                "WARNING: non-exact resume enabled; model, EMA, optimizer, "
                "scheduler, and compatible process RNG state were restored, but "
                "data-loader worker or CUDA device-topology RNG continuity is not "
                "guaranteed.\n"
            )
            logger.flush()

    logger.write(
        f"Fused AdamW enabled. Starting epoch {start_epoch + 1} after {successful_updates} updates.\n"
    )
    prefetcher = AugmentationPrefetcher(
        resolved_device, args.crop_size, args.num_classes, args.augmentation
    )

    last_checkpoint = checkpoints_dir / "last.pth"
    state_path = checkpoints_dir / "last_state.pth"
    validation_history_path = initialize_validation_history(
        run_dir / "valid.csv",
        dataset_name=args.dataset_name,
    )

    def inference_metadata(epoch: int) -> dict[str, Any]:
        """
        Collect model identity and EMA fields for an inference checkpoint.

        Args:
            epoch (int): Epoch associated with the saved weights.

        Returns:
            dict[str, str | int | float]: Epoch, dataset/model identity, channel counts, and optional EMA metadata.
        """
        metadata: dict[str, Any] = {
            "epoch": int(epoch),
            "dataset": args.dataset_name,
            "model": args.model_name,
            "variant": args.model_variant,
            "decoder": args.decoder,
            "in_channels": args.in_channels,
            "num_classes": args.num_classes,
        }
        if ema is not None:
            metadata.update(
                weights_variant="ema",
                ema_decay=ema.decay,
                ema_num_updates=ema.num_updates,
            )
        return metadata

    def save_checkpoint(
        epoch: int,
        *,
        when: Literal["before_validation", "after_validation", "without_validation"],
    ) -> None:
        """
        Commit recovery state before publishing the retained checkpoint inventory.

        Args:
            epoch (int): Last completed training epoch.
            when (Literal["before_validation", "after_validation", "without_validation"]):
                Save point within the epoch. After validation, refresh only the recovery state and checkpoint inventory.
        """
        pending_validation = None
        action, phase = "committed", "checkpoint"
        match when:
            case "before_validation":
                pending_validation = epoch
                message = (
                    f"Saving pre-validation recovery checkpoint at epoch {epoch}...\n"
                )
            case "after_validation":
                action, phase = "refreshed", "checkpoint_state_refresh"
                message = f"Refreshing resumable checkpoint after validation at epoch {epoch}...\n"
            case "without_validation":
                message = (
                    f"Saving inference and resumable checkpoints at epoch {epoch}...\n"
                )
        logger.write(message)
        logger.flush()

        checkpoint_started = time.perf_counter()
        if when != "after_validation":
            with ema.use_ema_weights(model) if ema is not None else nullcontext():
                save_inference_weights(
                    last_checkpoint,
                    model,
                    metadata=inference_metadata(epoch),
                )
        save_training_state(
            state_path,
            model,
            optimizer,
            scheduler,
            scaler,
            args,
            ema=ema,
            epoch=epoch,
            successful_updates=successful_updates,
            top_checkpoints=manager.records,
            train_loader=train_loader,
            val_loader=val_loader,
            pending_validation_epoch=pending_validation,
        )
        manager.commit_inventory()
        checkpoint_seconds = time.perf_counter() - checkpoint_started
        logger.write(
            f"Checkpoint epoch {epoch} {action} in {checkpoint_seconds:.2f}s.\n"
        )
        logger.log_metrics(
            {
                "type": "timing",
                "phase": phase,
                "epoch": epoch,
                "duration_seconds": checkpoint_seconds,
            }
        )

    def prepare_validation_memory(epoch: int) -> None:
        """
        Release gradients and persistent training workers before validation.

        Args:
            epoch (int): Validation epoch used in progress messages.
        """
        optimizer.zero_grad(set_to_none=True)
        # The next training traversal recreates the released loader iterator.
        released_workers = _release_persistent_loader_workers(train_loader)
        if released_workers:
            logger.write(
                f"Released {released_workers} persistent training data-loader "
                f"workers before validation epoch {epoch}.\n"
            )
            logger.flush()

    def perform_validation(epoch: int) -> None:
        """
        Evaluate current inference weights and stage any qualifying checkpoint.

        Args:
            epoch (int): Epoch used for validation records and checkpoint ranking.
        """
        logger.write(
            f"Starting validation at epoch {epoch} "
            f"(every {args.validation_interval} epochs from "
            f"epoch {args.validation_start_epoch})...\n"
        )
        logger.flush()
        validation_started = time.perf_counter()
        with ema.use_ema_weights(model) if ema is not None else nullcontext():
            validation = validate_model(
                model, args, val_loader, epoch, device=resolved_device
            )
            writer.add_scalar(
                "validation/composite_score", validation.selection_score, epoch
            )
            for region, score in validation.region_scores.items():
                writer.add_scalar(f"validation/dice/{region}", score, epoch)
            validation.log(logger)
            write_validation_history(validation_history_path, validation)
        validation_seconds = time.perf_counter() - validation_started
        logger.write(
            f"Validation epoch {epoch} completed in {validation_seconds:.2f}s.\n"
        )
        logger.log_metrics(
            {
                "type": "timing",
                "phase": "validation",
                "epoch": epoch,
                "duration_seconds": validation_seconds,
            }
        )

        top_k_started = time.perf_counter()
        with ema.use_ema_weights(model) if ema is not None else nullcontext():
            saved = manager.consider(
                model,
                epoch=epoch,
                validation_score=float(validation.selection_score),
                metadata=inference_metadata(epoch),
            )
        top_k_seconds = time.perf_counter() - top_k_started
        if saved:
            logger.write(
                f"Top-k inference weights for epoch {epoch} saved in "
                f"{top_k_seconds:.2f}s.\n"
            )
            logger.log_metrics(
                {
                    "type": "timing",
                    "phase": "top_k_checkpoint",
                    "epoch": epoch,
                    "duration_seconds": top_k_seconds,
                }
            )

    if pending_validation_epoch is not None:
        logger.write(
            f"Replaying pending validation at epoch "
            f"{pending_validation_epoch} before training resumes.\n"
        )
        logger.flush()
        prepare_validation_memory(pending_validation_epoch)
        perform_validation(pending_validation_epoch)
        save_checkpoint(pending_validation_epoch, when="after_validation")

    for epoch in range(start_epoch + 1, num_epochs + 1):
        stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            loss_function,
            epoch=epoch,
            iter_per_epoch=args.iter_per_epoch,
            device=resolved_device,
            grad_clip=args.grad_clip,
            mixed_precision=args.mixed_precision,
            scaler=scaler,
            ema=ema,
            show_progress=args.progress,
            total_epochs=num_epochs,
            prefetcher=prefetcher,
        )
        if stats.successful_updates == 0:
            raise FloatingPointError(
                f"Epoch {epoch} completed with zero successful optimizer updates "
                f"(attempted={stats.attempted_updates}, "
                f"nonfinite={stats.nonfinite_skips})"
            )
        successful_updates += stats.successful_updates
        logger.write(
            f"Epoch {epoch}/{args.num_epochs}: loss={stats.mean_loss:.6f}, "
            f"updates={stats.successful_updates}/{stats.attempted_updates}, "
            f"lr={stats.learning_rate:.8g}\n"
        )
        logger.log_metrics(
            {
                "type": "training",
                "epoch": epoch,
                "loss": stats.mean_loss,
                "attempted_updates": stats.attempted_updates,
                "successful_updates": stats.successful_updates,
                "nonfinite_skips": stats.nonfinite_skips,
                "learning_rate": stats.learning_rate,
            }
        )
        writer.add_scalar("training/loss", stats.mean_loss, epoch)
        writer.add_scalar("training/learning_rate", stats.learning_rate, epoch)

        validation_due = epoch in validation_epochs
        checkpoint_due = epoch % args.checkpoint_interval == 0 or epoch == num_epochs

        match validation_due, checkpoint_due:
            case True, True:
                prepare_validation_memory(epoch)
                # Save first so an interrupted validation can be replayed.
                save_checkpoint(epoch, when="before_validation")
                perform_validation(epoch)
                save_checkpoint(epoch, when="after_validation")
            case True, False:
                prepare_validation_memory(epoch)
                perform_validation(epoch)
            case False, True:
                save_checkpoint(epoch, when="without_validation")

    writer.flush()
    return TrainingResult(
        run_dir=run_dir,
        last_checkpoint=last_checkpoint,
        top_checkpoints=manager.records,
        completed_epochs=num_epochs,
        successful_updates=successful_updates,
    )


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    scheduler: CosineLRScheduler,
    loss_function: nn.Module,
    *,
    epoch: int,
    total_epochs: int,
    iter_per_epoch: int,
    device: torch.device,
    grad_clip: float | None = None,
    mixed_precision: str = "no",
    scaler: torch.amp.GradScaler | None = None,
    ema: StatefulEMA | None = None,
    show_progress: bool = False,
    prefetcher: AugmentationPrefetcher | None = None,
) -> EpochStats:
    """
    Run a fixed number of attempted optimizer updates.

    Args:
        model (nn.Module): Maps images (B, C, D, H, W) to logits (B, K, D, H, W).
        train_loader (DataLoader): Raw crops and sampled parameters for the CUDA prefetcher.
        optimizer (Optimizer): Optimizer for the model parameters.
        scheduler (CosineLRScheduler): Schedule advanced after accepted updates.
        loss_function (nn.Module): Objective consuming logits, one-hot targets and integer class maps.
        epoch (int): One-based epoch index.
        total_epochs (int): Total epochs shown beside the current epoch.
        iter_per_epoch (int): Number of attempted updates.
        device (torch.device): Training device.
        grad_clip (float | None): Maximum gradient norm; None disables clipping.
        mixed_precision (str): Autocast mode: no, fp16, or bf16.
        scaler (torch.amp.GradScaler | None): Optional FP16 gradient scaler.
        ema (StatefulEMA | None): Moving average updated after accepted steps.
        show_progress (bool): Display a training progress bar.
        prefetcher (AugmentationPrefetcher | None): Transfer and augment raw training crops on CUDA.

    Returns:
        EpochStats: Attempt, success, and skip counts, mean accepted loss, and the ending learning rate for this epoch.
    """

    model.train()
    attempted = 0
    successful = 0
    loss_sum = 0.0
    if prefetcher is None:
        dataset = cast(TrainingDataset, train_loader.dataset)
        prefetcher = AugmentationPrefetcher(
            device, dataset.crop_size, dataset.num_classes, dataset.augmentation
        )
    # Bound lookahead to this epoch, even when the loader is restarted mid-epoch.
    crops = fixed_iteration_batches(train_loader, iter_per_epoch)
    batches = prefetcher.batches(cast(Iterator[Crops], crops))
    progress_bar = (
        tqdm(
            batches,
            total=iter_per_epoch,
            desc=f"Train {epoch}/{total_epochs}",
            unit="iter",
            dynamic_ncols=True,
            leave=True,
        )
        if show_progress
        else None
    )
    iterator = progress_bar if progress_bar is not None else batches

    def refresh_progress(last_loss: float | None) -> None:
        """
        Refresh the progress bar with loss, rate, and update counts.

        Args:
            last_loss (float | None): Latest accepted loss; None marks a skipped step.
        """
        if progress_bar is None:
            return
        learning_rate = float(optimizer.param_groups[0]["lr"])
        postfix = {
            "loss": "nonfinite" if last_loss is None else f"{last_loss:.5g}",
            "mean": f"{loss_sum / successful:.5g}" if successful else "n/a",
            "lr": f"{learning_rate:.3g}",
            "ok": successful,
            "skip": attempted - successful,
        }
        progress_bar.set_postfix(postfix, refresh=False)

    try:
        for images, targets, _ in iterator:
            attempted += 1
            optimizer.zero_grad(set_to_none=True)

            match mixed_precision:
                case "bf16":
                    autocast = torch.autocast(device.type, dtype=torch.bfloat16)
                case "fp16" if device.type == "cuda":
                    autocast = torch.autocast("cuda", dtype=torch.float16)
                case _:
                    autocast = nullcontext()
            with autocast:
                logits = model(images)
                loss = loss_function(logits, targets)
            if not torch.isfinite(loss.detach()):
                optimizer.zero_grad(set_to_none=True)
                refresh_progress(None)
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()

            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            if scaler is None:
                optimizer.step()
            else:
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    optimizer.zero_grad(set_to_none=True)
                    refresh_progress(None)
                    continue

            if ema is not None:
                ema.update(model)
            successful += 1
            scheduler.step()
            scalar_loss = float(loss.detach().float().cpu())
            loss_sum += scalar_loss
            refresh_progress(scalar_loss)
    finally:
        if progress_bar is not None:
            progress_bar.close()

    mean_loss = loss_sum / successful if successful else float("nan")
    learning_rate = float(optimizer.param_groups[0]["lr"])

    return EpochStats(
        epoch=int(epoch),
        attempted_updates=attempted,
        successful_updates=successful,
        nonfinite_skips=attempted - successful,
        mean_loss=mean_loss,
        learning_rate=learning_rate,
    )


def fixed_iteration_batches(loader: DataLoader, count: int) -> Iterator[Sequence[Any]]:
    """
    Yield the requested number of training batches, restarting the loader as needed.

    Args:
        loader (DataLoader): Training loader yielding raw crops and case identifiers.
        count (int): Positive number of batches in the epoch.

    Yields:
        Sequence: Next training batch with its original tensors and case identifiers.
    """
    iterator = iter(loader)
    for _ in range(count):
        batch = next(iterator, None)
        if batch is None:
            iterator = iter(loader)
            batch = next(iterator, None)
            if batch is None:
                raise ValueError("Training loader is empty")
        yield batch


def _release_persistent_loader_workers(loader: DataLoader) -> int:
    """
    Release a persistent training iterator and its prefetched batches.

    Args:
        loader (DataLoader): Training loader. Its next traversal recreates the released iterator.

    Returns:
        int: Number of released workers, or zero if no pool is running.
    """
    iterator = loader._iterator
    if iterator is None:
        return 0
    # DataLoader caches the iterator only for active persistent multiprocessing workers.
    cast("_MultiProcessingDataLoaderIter", iterator)._shutdown_workers()
    loader._iterator = None
    del iterator
    gc.collect()
    return loader.num_workers


__all__ = [
    "CheckpointRecord",
    "EpochStats",
    "TopKCheckpointManager",
    "TrainingResult",
    "fixed_iteration_batches",
    "prepare_run_directory",
    "train_model",
    "train_one_epoch",
]
