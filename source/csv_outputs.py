from __future__ import annotations

import csv
import os
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from source.evaluation.registry import TaskDefinition, get_task

if TYPE_CHECKING:
    from source.checkpoints import CheckpointRecord
    from source.validate import ValidationResult


def _dice_row(result: ValidationResult) -> list[str]:
    """
    Format one epoch's regional Dice scores and their mean.

    Args:
        result (ValidationResult): Complete evaluation in registered region order.

    Returns:
        list[str]: Epoch, region scores and arithmetic mean, with six decimal places for scores.
    """
    values = result.region_scores.values()
    average = sum(values) / len(values)
    return [str(result.epoch), *(f"{score:.6f}" for score in values), f"{average:.6f}"]


def _replace_history(
    path: Path, task: TaskDefinition, rows: Iterable[list[str]]
) -> None:
    """
    Flush the new validation history to disk before replacing the previous file.

    Args:
        path (Path): History destination.
        task (TaskDefinition): Dataset defining the ordered region columns.
        rows (Iterable[list[str]]): Formatted epoch rows in file order.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        with temporary as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["Epoch", *task.selection_regions, "Average"])
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def initialize_validation_history(path: str | Path, *, dataset_name: str) -> Path:
    """
    Create the dataset-specific validation header at the beginning of a run.

    Args:
        path (str | Path): Validation history CSV path.
        dataset_name (str): Registered dataset defining its columns.

    Returns:
        Path: History path for the training run.
    """
    path = Path(path)
    if not path.exists():
        _replace_history(path, get_task(dataset_name), ())
    return path


def write_validation_history(path: str | Path, result: ValidationResult) -> None:
    """
    Record the latest scores for an epoch, replacing its row when validation is replayed.

    Args:
        path (str | Path): Compact history created for this run.
        result (ValidationResult): Completed evaluation with scores in registered region order.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        rows = {int(row[0]): row for row in reader}
    row = _dice_row(result)
    if rows.get(result.epoch) == row:
        return
    rows[result.epoch] = row
    _replace_history(
        path, get_task(result.dataset_name), (rows[epoch] for epoch in sorted(rows))
    )


def write_evaluation_csvs(
    evaluations: Sequence[tuple[CheckpointRecord, ValidationResult]],
    *,
    results_path: Path,
    cases_path: Path,
) -> None:
    """
    Write compact Dice summaries by epoch and case metrics by validation rank.

    Args:
        evaluations (Sequence[tuple[CheckpointRecord, ValidationResult]]): Selected weights and their metrics in rank order.
        results_path (Path): Compact Dice summary destination.
        cases_path (Path): Per-case metric destination.
    """
    if results_path.resolve() == cases_path.resolve():
        raise ValueError("results_path and cases_path must refer to different files")
    task = get_task(evaluations[0][1].dataset_name)
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Epoch", *task.selection_regions, "Average"])
        for _, result in sorted(evaluations, key=lambda pair: pair[0].epoch):
            writer.writerow(_dice_row(result))

    with cases_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "rank",
                "epoch",
                "checkpoint",
                "validation_score",
                "dataset",
                "protocol_id",
                "protocol_status",
                "selection_proxy_id",
                "subset",
                "evaluation_space",
                "data_integrity_status",
                "dropped_nonzero_label_voxels",
                "case_id",
                "patient_id",
                "metric_scope",
                "lesion_matching_method",
                "lesion_matching_threshold",
                "metric",
                "region",
                "tolerance_mm",
                "unit",
                "true_positive",
                "false_positive",
                "false_negative",
                "value",
            )
        )
        for rank, (checkpoint, result) in enumerate(evaluations, start=1):
            for record in sorted(
                result.records, key=lambda row: (row.case_id, row.region)
            ):
                # Published per-case CSVs use the complete-crop defaults for these two provenance columns.
                writer.writerow(
                    (
                        rank,
                        checkpoint.epoch,
                        checkpoint.path.name,
                        f"{checkpoint.validation_score:.17g}",
                        record.dataset,
                        record.protocol_id,
                        record.protocol_status,
                        task.selection_proxy_id,
                        "test",
                        record.evaluation_space,
                        "complete",
                        0,
                        record.case_id,
                        record.patient_id,
                        record.metric_scope,
                        record.lesion_matching_method,
                        record.lesion_matching_threshold,
                        record.metric,
                        record.region,
                        record.tolerance_mm,
                        record.unit,
                        record.true_positive,
                        record.false_positive,
                        record.false_negative,
                        f"{record.value:.17g}",
                    )
                )
