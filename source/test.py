from __future__ import annotations

from collections.abc import Iterable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.utils.data import DataLoader

from source.core.inference import sliding_window_inference
from source.csv_outputs import write_evaluation_csvs
from source.inference import inference_with_augmentation, predict_tta_labels_in_slabs
from source.utils.runtime import load_model_state_dict, unwrap_model
from source.validate import ValidationResult, validate_model

if TYPE_CHECKING:
    from source.checkpoints import CheckpointRecord
    from source.config import TrainingConfig
    from source.logger import Logger


def evaluate_checkpoint(
    checkpoint: CheckpointRecord,
    model: nn.Module,
    args: TrainingConfig,
    test_loader: DataLoader,
    *,
    device: torch.device | str,
    logger: Logger,
) -> ValidationResult:
    """
    Load the trainer's retained weights and evaluate one held-out cohort.

    Args:
        checkpoint (CheckpointRecord): Retained weights and the epoch recorded by the training run.
        model (nn.Module): Model receiving the checkpoint weights.
        args (TrainingConfig): Dataset and inference settings, including optional flip augmentation.
        test_loader (DataLoader): Held-out native-shape case batches.
        device (torch.device | str): Inference device.
        logger (Logger): Run logger.

    Returns:
        ValidationResult: Per-case Dice and aggregate scores for these weights.
    """
    checkpoint_data = torch.load(checkpoint.path, map_location="cpu", weights_only=True)
    load_model_state_dict(model, checkpoint_data["model_state_dict"])
    del checkpoint_data
    predictor = None
    if args.inference_augument:
        predict_logits = partial(
            sliding_window_inference,
            unwrap_model(model),
            num_classes=args.num_classes,
            crop_size=args.crop_size,
            overlap=args.overlap,
            return_logits=True,
        )

        def predict_labels(images: torch.Tensor) -> torch.Tensor:
            """
            Args:
                images (torch.Tensor): Volume batch shaped (B, C, D, H, W).

            Returns:
                torch.Tensor: Int64 labels (B, D, H, W) from averaged flip logits.
            """
            if args.dataset_name == "AMOS-2022":
                return predict_tta_labels_in_slabs(images, predict_logits)
            return inference_with_augmentation(images, predict_logits).argmax(dim=1)

        predictor = predict_labels
    result = validate_model(
        model, args, test_loader, checkpoint.epoch, device=device, predictor=predictor
    )
    result.log(logger)
    return result


def evaluate_checkpoints(
    checkpoint_records: Iterable[CheckpointRecord],
    model: nn.Module,
    args: TrainingConfig,
    test_loader: DataLoader,
    *,
    device: torch.device | str,
    logger: Logger,
    results_path: Path,
    cases_path: Path,
) -> None:
    """
    Evaluate retained checkpoints on the pooled test cohort and write its Dice reports.

    Args:
        checkpoint_records (Iterable[CheckpointRecord]): Retained weights in validation-rank order.
        model (nn.Module): Segmentation model reused for each checkpoint.
        args (TrainingConfig): Dataset and inference settings.
        test_loader (DataLoader): Reusable loader of native-shape test cases.
        device (torch.device | str): Inference device.
        logger (Logger): Run logger.
        results_path (Path): Compact Dice CSV destination.
        cases_path (Path): Per-case CSV destination.
    """
    evaluations = []
    for checkpoint in checkpoint_records:
        result = evaluate_checkpoint(
            checkpoint, model, args, test_loader, device=device, logger=logger
        )
        evaluations.append((checkpoint, result))
    write_evaluation_csvs(evaluations, results_path=results_path, cases_path=cases_path)
