from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from source.evaluation.registry import get_task


@dataclass(frozen=True, slots=True)
class MetricRecord:
    """
    One segmentation metric with case and protocol metadata.

    Args:
        dataset (str): Canonical dataset name.
        case_id (str): Processed case identifier.
        region (str): Name of the evaluated binary region.
        metric (str): Metric identifier.
        value (float): Whole-volume Dice score.
        applicable (bool): True for each registered region in the Dice protocol.
        gt_voxels (int): Foreground reference voxel count.
        pred_voxels (int): Foreground prediction voxel count.
        aggregation (str): Reduction label, such as case or case_macro.
        patient_id (str | None): Patient identifier when available.
        protocol_id (str): Evaluation protocol identifier.
        protocol_status (str): Relationship to the referenced evaluation protocol.
        metric_scope (str): Unit of evaluation, such as subject.
        lesion_matching_method (str): Lesion matching policy, when applicable.
        lesion_matching_threshold (float | None): Matching threshold, when used.
        tolerance_mm (float | None): Surface distance tolerance in millimetres.
        unit (str): Unit of the metric value.
        true_positive (int | None): Matched lesion count, when measured.
        false_positive (int | None): Unmatched predicted lesion count, when measured.
        false_negative (int | None): Missed reference lesion count, when measured.
        evaluation_space (str): Spatial domain on which the metric was computed.
        data_integrity_status (str): Whether cropping removed foreground labels.
        dropped_nonzero_label_voxels (int): Foreground label voxels lost to cropping.
    """

    dataset: str
    case_id: str
    region: str
    metric: str
    value: float
    applicable: bool
    gt_voxels: int
    pred_voxels: int
    aggregation: str = "case"
    patient_id: str | None = None
    protocol_id: str = ""
    protocol_status: str = ""
    metric_scope: str = ""
    lesion_matching_method: str = ""
    lesion_matching_threshold: float | None = None
    tolerance_mm: float | None = None
    unit: str = "unitless"
    true_positive: int | None = None
    false_positive: int | None = None
    false_negative: int | None = None
    evaluation_space: str = "processed_crop"
    data_integrity_status: str = "complete"
    dropped_nonzero_label_voxels: int = 0

    def to_dict(self) -> dict[str, Any]:
        """
        Convert all record fields to a dictionary.

        Returns:
            dict[str, Any]: Field names and their stored values.
        """
        return asdict(self)


def evaluate_case(
    dataset_name: str,
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    case_id: str,
    metadata: Mapping[str, Any],
) -> tuple[MetricRecord, ...]:
    """
    Compute whole-volume Dice for the dataset's evaluation regions.

    Args:
        dataset_name (str): Canonical dataset name.
        prediction (numpy.ndarray): Categorical prediction on the processed spatial grid, shaped (S0, S1, S2).
        target (numpy.ndarray): Categorical reference on the same grid.
        case_id (str): Processed case identifier.
        metadata (Mapping[str, Any]): Patient identity and crop provenance when recorded with the case.

    Returns:
        tuple[MetricRecord, ...]: One subject-level Dice score per registered region, in CSV column order.
            Two empty masks score one. One-sided emptiness scores zero.
    """
    task = get_task(dataset_name)
    records = []
    for region in task.regions:
        predicted = np.isin(prediction, region.labels)
        reference = np.isin(target, region.labels)
        pred_count = int(np.count_nonzero(predicted))
        gt_count = int(np.count_nonzero(reference))
        total = pred_count + gt_count
        dice = 2.0 * np.count_nonzero(predicted & reference) / total if total else 1.0
        records.append(
            MetricRecord(
                dataset=task.dataset_name,
                case_id=case_id,
                region=region.name,
                metric="dice",
                value=dice,
                applicable=True,
                gt_voxels=gt_count,
                pred_voxels=pred_count,
                patient_id=metadata.get("patient_id"),
                protocol_id=task.protocol_id,
                protocol_status=task.protocol_status,
                metric_scope=task.metric_scope,
                lesion_matching_method=task.lesion_matching_method,
                data_integrity_status=metadata.get("data_integrity_status", "complete"),
                dropped_nonzero_label_voxels=metadata.get(
                    "dropped_nonzero_label_voxels", 0
                ),
            )
        )
    return tuple(records)


def region_dice_means(records: Iterable[MetricRecord]) -> dict[str, float]:
    """
    Average each region's Dice across cases in evaluation order.

    Args:
        records (Iterable[MetricRecord]): Per-case Dice observations from one cohort.

    Returns:
        dict[str, float]: Mean Dice by region, in the registered order of the first case.
    """
    scores = defaultdict(list)
    for record in records:
        scores[record.region].append(record.value)
    return {
        region: float(np.mean(values, dtype=np.float64))
        for region, values in scores.items()
    }
