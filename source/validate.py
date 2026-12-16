from __future__ import annotations

from collections.abc import Callable, Sized
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from source.core.inference import sliding_window_inference
from source.evaluation import MetricRecord, evaluate_case, region_dice_means
from source.utils.runtime import unwrap_model

if TYPE_CHECKING:
    from source.config import TrainingConfig
    from source.logger import Logger


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """
    Subject-level Dice and checkpoint score from one evaluation traversal.

    Args:
        dataset_name (str): Canonical dataset name.
        epoch (int): Epoch of the evaluated weights.
        selection_score (float): Full-precision mean of per-case region scores used to rank checkpoints.
        num_cases (int): Number of cases in the evaluated cohort.
        records (tuple[MetricRecord, ...]): Per-case Dice records in traversal order.
        region_scores (dict[str, float]): Case-macro Dice scores in registered region order.
    """

    dataset_name: str
    epoch: int
    selection_score: float
    num_cases: int
    records: tuple[MetricRecord, ...]
    region_scores: dict[str, float]

    def log(self, logger: Logger) -> None:
        """
        Write the validation summary to the run log and its metrics stream.

        Args:
            logger (Logger): Run logger for training validation or held-out testing.
        """
        logger.write(
            f"Validation epoch {self.epoch}: {self.num_cases} cases, composite_score={self.selection_score:.6f}\n"
        )
        logger.log_metrics(
            {
                "type": "validation",
                "epoch": self.epoch,
                "dataset": self.dataset_name,
                "num_cases": self.num_cases,
                "composite_score": self.selection_score,
            }
        )
        logger.flush()


def validate_model(
    model: nn.Module,
    args: TrainingConfig,
    val_loader: DataLoader,
    epoch: int,
    *,
    device: torch.device | str,
    predictor: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> ValidationResult:
    """
    Evaluate native-shape cases and restore the model's original training mode.

    Args:
        model (nn.Module): Segmentation model.
        args (TrainingConfig): Dataset, inference window, overlap, and progress settings.
        val_loader (DataLoader): Batches of individual (image, target, name, metadata) samples in stored spatial-axis order.
        epoch (int): Epoch of the evaluated weights.
        device (torch.device | str): Inference device.
        predictor (Callable[[torch.Tensor], torch.Tensor] | None): Optional predictor mapping images (B, C, D, H, W) to
            categorical labels (B, D, H, W). The default uses unaugmented sliding-window inference.

    Returns:
        ValidationResult: Per-case Dice, regional means, and the full-precision checkpoint-selection score.
    """
    if predictor is None:
        predictor = partial(
            sliding_window_inference,
            unwrap_model(model),
            num_classes=args.num_classes,
            crop_size=args.crop_size,
            overlap=args.overlap,
        )
    num_cases = len(cast(Sized, val_loader.dataset))
    records = []
    was_training = model.training
    progress = None
    try:
        model.eval()
        if args.progress:
            progress = tqdm(
                total=num_cases,
                desc=f"Validate epoch {epoch}",
                unit="case",
                dynamic_ncols=True,
                leave=True,
            )
            progress.set_postfix({"stage": "loading"}, refresh=True)
        for batch in val_loader:
            for image, target, case_id, metadata in batch:
                if progress is not None:
                    progress.set_postfix(
                        {"case": case_id, "stage": "inference"}, refresh=True
                    )
                image_batch = image.unsqueeze(0).to(
                    device, dtype=torch.float32, non_blocking=True
                )
                prediction = predictor(image_batch)[0].cpu().numpy()
                del image_batch
                target_classes = target.argmax(dim=0) if target.ndim == 4 else target
                if progress is not None:
                    progress.set_postfix(
                        {"case": case_id, "stage": "metrics"}, refresh=True
                    )
                records.extend(
                    evaluate_case(
                        args.dataset_name,
                        prediction,
                        target_classes.numpy(),
                        case_id=case_id,
                        metadata=metadata,
                    )
                )
                if progress is not None:
                    progress.update(1)
                    progress.set_postfix({"stage": "loading"}, refresh=True)
    finally:
        if progress is not None:
            progress.close()
        model.train(was_training)

    return ValidationResult(
        dataset_name=args.dataset_name,
        epoch=epoch,
        selection_score=float(
            np.mean([record.value for record in records], dtype=np.float64)
        ),
        num_cases=num_cases,
        records=tuple(records),
        region_scores=region_dice_means(records),
    )
