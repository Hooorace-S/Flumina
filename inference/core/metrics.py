from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import numpy as np

from source.evaluation.registry import TaskDefinition
from source.evaluation.surface_distance import (
    compute_robust_hausdorff,
    compute_surface_distances,
)


def region_is_annotated(dataset: str, region: str) -> bool:
    """
    Determine whether the benchmark labels a region for an evaluation dataset.

    Args:
        dataset (str): Canonical evaluation dataset name, including any AMOS modality suffix.
        region (str): Registered region name.

    Returns:
        bool: Whether the region is annotated and included in the benchmark.
    """
    return dataset != "AMOS-2022-MRI" or region not in {"bladder", "prostate/uterus"}


def _score_binary_masks(
    pred: np.ndarray,
    ref: np.ndarray,
    spacing: Sequence[float],
    *,
    included: bool,
    empty_penalty_mm: float,
) -> tuple[dict[str, float], str, int, int]:
    """
    Score aligned binary masks and count their foreground voxels.

    Args:
        pred (np.ndarray): Boolean prediction of shape (S0, S1, S2).
        ref (np.ndarray): Boolean reference of the same shape.
        spacing (Sequence[float]): Validated spacing triple in array axis order, in mm.
        included (bool): Whether the masks represent an annotated region.
        empty_penalty_mm (float): Precomputed physical diagonal of the full processed volume.

    Returns:
        tuple[dict[str, float], str, int, int]: Ordered scores, annotation or emptiness status, prediction count, and
            reference count.
    """
    pred_count = int(np.count_nonzero(pred))
    target_count = int(np.count_nonzero(ref))
    match pred_count, target_count:
        case _ if not included:
            if target_count:
                raise ValueError("AMOS MRI target contains an unannotated label")
            dsc = hd95 = iou = asd = float("nan")
            status = "not_annotated"
        case 0, 0:
            dsc = iou = 1.0
            hd95 = asd = 0.0
            status = "both_empty"
        case (0, _) | (_, 0):
            dsc = iou = 0.0
            hd95 = asd = empty_penalty_mm
            status = "prediction_empty" if pred_count == 0 else "target_empty"
        case _:
            intersection = int(np.count_nonzero(pred & ref))
            union = pred_count + target_count - intersection
            distances = compute_surface_distances(ref, pred, spacing)
            area_gt = distances["surfel_areas_gt"]
            area_pred = distances["surfel_areas_pred"]
            total_area = float(np.sum(area_gt) + np.sum(area_pred))
            numerator = float(
                np.sum(distances["distances_gt_to_pred"] * area_gt)
                + np.sum(distances["distances_pred_to_gt"] * area_pred)
            )
            dsc = float(2.0 * intersection / (pred_count + target_count))
            hd95 = float(compute_robust_hausdorff(distances, 95.0))
            iou = float(intersection / union)
            asd = float(numerator / total_area)
            status = "ok"
    values = {"DSC": dsc, "HD95": hd95, "IoU": iou, "ASD": asd}
    return values, status, pred_count, target_count


@dataclass(frozen=True, slots=True)
class MetricRecord:
    """
    A region metric with case identity, foreground counts, and annotation status.

    Args:
        dataset (str): Canonical evaluation dataset, including any AMOS modality suffix.
        case_id (str): Case identifier used for aggregation.
        region (str): Registered region name.
        metric (str): Benchmark metric name: DSC, HD95, IoU, or ASD.
        value (float): Metric value; unannotated regions use NaN.
        status (str): Mask emptiness or not_annotated status.
        included (bool): Whether the record contributes to aggregate metrics.
        pred_voxels (int): Number of predicted region voxels.
        gt_voxels (int): Number of reference region voxels.
        unit (str): ratio for overlap metrics or mm for distances.
        empty_penalty_mm (float): Computed physical diagonal of this case's complete processed volume, in mm.
    """

    dataset: str
    case_id: str
    region: str
    metric: str
    value: float
    status: str
    included: bool
    pred_voxels: int
    gt_voxels: int
    unit: str
    empty_penalty_mm: float
    protocol_id: ClassVar[str] = "unibench.case_macro_surfel_hd95_iou_pooled_asd"

    def to_dict(self) -> dict[str, Any]:
        """
        Convert every metric and audit field to a serializable mapping.

        Returns:
            dict[str, str | float | bool | int]: Field names and their scalar values.
        """
        return {**asdict(self), "protocol_id": self.protocol_id}


def evaluate_case_records(
    prediction: np.ndarray,
    target: np.ndarray,
    dataset_name: str,
    task: TaskDefinition,
    *,
    spacing: tuple[float, float, float],
    case_id: str = "case",
) -> tuple[MetricRecord, ...]:
    """
    Score registered regions while retaining emptiness and annotation status.

    Args:
        prediction (np.ndarray): Valid class indices on the complete processed grid with shape (S0, S1, S2).
        target (np.ndarray): Validated categorical reference on the same grid.
        dataset_name (str): Canonical evaluation dataset, including any AMOS modality suffix.
        task (TaskDefinition): Region definitions for the physical dataset.
        spacing (tuple[float, float, float]): Validated positive voxel spacing in stored array axis order, in mm.
        case_id (str): Validated nonempty case identifier stored in every metric record.

    Returns:
        tuple[MetricRecord, ...]: Four metric records per registered region. AMOS MRI bladder and prostate/uterus entries carry
            NaN and are excluded.
    """

    penalty = float(
        np.linalg.norm(np.asarray(prediction.shape, dtype=np.float64) * spacing)
    )
    records: list[MetricRecord] = []
    for region in task.regions:
        included = region_is_annotated(dataset_name, region.name)
        values, status, pred_count, target_count = _score_binary_masks(
            np.isin(prediction, region.labels),
            np.isin(target, region.labels),
            spacing,
            included=included,
            empty_penalty_mm=penalty,
        )
        records.extend(
            MetricRecord(
                dataset=dataset_name,
                case_id=case_id,
                region=region.name,
                metric=metric,
                value=value,
                status=status,
                included=included,
                pred_voxels=pred_count,
                gt_voxels=target_count,
                unit="mm" if metric in {"HD95", "ASD"} else "ratio",
                empty_penalty_mm=penalty,
            )
            for metric, value in values.items()
        )
    return tuple(records)


def aggregate_records(records: Iterable[MetricRecord]) -> dict[str, dict[str, float]]:
    """
    Average region scores over equally weighted cases.

    Args:
        records (Iterable[MetricRecord]): Generated records for one cohort, with metrics and regions in benchmark order.

    Returns:
        dict[str, dict[str, float]]: Case means indexed by metric and region. Unannotated regions remain NaN, and included
            infinities propagate.
    """
    groups: dict[str, dict[str, list[float]]] = {}
    for record in records:
        scores = groups.setdefault(record.metric, {}).setdefault(record.region, [])
        if record.included:
            if np.isnan(record.value):
                raise ValueError(
                    f"Included {record.metric} value is NaN; exclude only explicit not-annotated rows"
                )
            scores.append(record.value)
    return {
        metric: {
            region: float(np.mean(scores, dtype=np.float64)) if scores else float("nan")
            for region, scores in regions.items()
        }
        for metric, regions in groups.items()
    }


def metric_protocol() -> dict[str, Any]:
    """
    Describe the benchmark formulas and empty-region rules for run metadata.

    Returns:
        dict[str, Any]: Serializable metric, unit, aggregation, and annotation rules.
    """

    return {
        "id": MetricRecord.protocol_id,
        "scope": "whole_volume_per_case",
        "aggregation": "mean_over_cases_per_region_then_mean_over_included_regions",
        "DSC": "2 * intersection / (prediction_voxels + target_voxels)",
        "IoU": "intersection / union; ratio in core, percentage in CSV",
        "HD95": "max of directional area-weighted surfel distance 95th percentiles",
        "ASD": "sum of area * distance over both directions / total area of both surfaces",
        "distance_unit": "mm; spacing follows array axis order",
        "both_empty": "DSC=IoU=1; HD95=ASD=0; included",
        "one_sided_empty": "DSC=IoU=0; HD95=ASD=empty_penalty_mm; included",
        "empty_penalty_rule": "case-diagonal",
        "empty_penalty_formula": "sqrt(sum((shape[k] * spacing[k]) ** 2 for k in range(len(shape))))",
        "empty_penalty_note": "shape and spacing describe the complete processed volume in stored array axis order",
        "unannotated_regions": "AMOS-2022-MRI bladder and prostate/uterus only; NaN excluded, CSV '-'",
        "voxel_ignore_labels": "unsupported; invalid labels and NaN inputs raise",
        "infinite_distance": "included in case and region means; never silently filtered",
        "surface_backend": "BraTS-2023-Metrics 43c905242b2eecf421d4ab2da7af8ece9777d322, vendored through repository",
    }
