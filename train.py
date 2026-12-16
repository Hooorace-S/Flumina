from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from models import build_model
from source.config import TrainingConfig, setup_seed
from source.core.training_state import prepare_run_directory
from source.dataset.dataloader import (
    setup_evaluation_dataloader,
    setup_train_val_dataloaders,
    validate_training_splits,
)
from source.logger import Logger
from source.test import evaluate_checkpoints
from source.train import TrainingResult, train_model


def resolve_device(requested: str) -> torch.device:
    """
    Resolve automatic device selection and validate CUDA availability.

    Args:
        requested (str): Device name, CUDA index, or "auto".

    Returns:
        torch.device: Requested device, or available CUDA/CPU for "auto".
    """

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def run(args: TrainingConfig) -> TrainingResult:
    """
    Train a model and evaluate the selected checkpoints on its held-out test set.

    Args:
        args (TrainingConfig): Training, checkpoint, and evaluation settings.

    Returns:
        TrainingResult: Training artifacts and final update count.
    """

    device = resolve_device(args.device)
    if device.type != "cuda":
        raise RuntimeError("Flumina training requires CUDA for both augmentation modes")
    run_dir = prepare_run_directory(args)
    splits = validate_training_splits(args)
    setup_seed(args.seed, deterministic=args.deterministic)
    model = build_model(
        variant=args.model_variant,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        crop_size=args.crop_size,
        use_checkpoint=args.gradient_checkpointing,
        decoder=args.decoder,
    )
    if args.compile:
        model = cast(nn.Module, torch.compile(model, mode="default"))

    train_loader, val_loader = setup_train_val_dataloaders(args, splits)
    with (
        Logger(
            run_dir / "run.log",
            run_dir / "metrics.jsonl",
            clear_metrics=args.resume is None,
        ) as logger,
        SummaryWriter(log_dir=str(run_dir / "tensorboard")) as writer,
    ):
        logger.log_config(args.as_dict())
        result = train_model(
            model,
            args,
            train_loader,
            val_loader,
            device=device,
            writer=writer,
            logger=logger,
        )
        if len(result.top_checkpoints) != args.top_k:
            raise RuntimeError(
                f"Training produced {len(result.top_checkpoints)} ranked checkpoints; "
                f"top_k={args.top_k} requires at least that many validation epochs"
            )
        evaluation_top_k = args.resolved_evaluation_top_k
        checkpoints = result.top_checkpoints[:evaluation_top_k]
        logger.write(
            f"Final evaluation uses ranks 1..{evaluation_top_k} from "
            f"the {args.top_k} retained checkpoints.\n"
        )
        test_loader, selection = setup_evaluation_dataloader(args)
        results_path = run_dir / "test_results.csv"
        cases_path = run_dir / "test_results_per_case.csv"
        evaluate_checkpoints(
            checkpoints,
            model,
            args,
            test_loader,
            device=device,
            logger=logger,
            results_path=results_path,
            cases_path=cases_path,
        )
        logger.write(
            f"Final evaluation {args.dataset_name}/test: "
            f"{len(selection.included)} labeled cases, "
            f"{len(selection.excluded)} excluded\n"
        )
        logger.write(f"Final aggregate CSV: {results_path}\n")
        logger.write(f"Final per-case CSV: {cases_path}\n")
        return result


def main(argv: Sequence[str] | None = None) -> int:
    """
    Parse command-line arguments and run training.

    Args:
        argv (Sequence[str] | None): Arguments to parse; None uses sys.argv.

    Returns:
        int: Zero after training and evaluation complete.
    """

    run(TrainingConfig.from_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
