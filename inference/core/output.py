import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def portable_values(value: Any) -> Any:
    """
    Convert metadata paths and nonfinite numbers to portable JSON values.

    Args:
        value (Mapping | list | tuple | Path | str | int | float | bool | None): Nested metadata containing JSON scalars,
            containers, and file paths.

    Returns:
        dict | list | str | int | float | bool | None: Converted metadata with basename-only paths, list containers, and text
            for NaN or infinities.
    """
    match value:
        case float() if not math.isfinite(value):
            return str(value)
        case Path():
            return value.name
        case str() if value.startswith("/") or ":\\" in value:
            return value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        case Mapping():
            return {str(key): portable_values(item) for key, item in value.items()}
        case tuple() | list():
            return [portable_values(item) for item in value]
        case _:
            return value


def write_json(path: Path, value: Any) -> None:
    """
    Save indented JSON after converting metadata to portable values.

    Args:
        path (Path): Destination JSON file.
        value (Mapping | list | tuple | Path | str | int | float | bool | None): Input metadata tree accepted by
            portable_values.
    """
    path.write_text(
        json.dumps(portable_values(value), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="",
    )


def write_csv(
    path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]
) -> None:
    """
    Save a header and rows as CSV with newline-terminated records.

    Args:
        path (Path): Destination CSV file.
        header (Sequence[str]): Ordered column names.
        rows (Sequence[Sequence[str | int | float | bool | None]]): Values in column order.
    """
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def metric_cell(value: float) -> str:
    """
    Format a metric value for a summary CSV cell.

    Args:
        value (float): Metric value, including NaN or infinity.

    Returns:
        str: Six-decimal finite value, a dash for NaN, or signed infinity text.
    """
    return "-" if math.isnan(value) else f"{value:.6f}"


def summary_row(
    epoch: int, values: Mapping[str, float], scale: float = 1.0
) -> list[str]:
    """
    Format region values and their unweighted mean for one epoch.

    Args:
        epoch (int): Checkpoint epoch written in the first column.
        values (Mapping[str, float]): Ordered region scores with at least one non-NaN value.
        scale (float): Multiplier applied to every score and the mean.

    Returns:
        list[str]: Epoch, region cells, and the mean over non-NaN regions; included infinities are retained.
    """
    included = [value for value in values.values() if not math.isnan(value)]
    average = sum(included) / len(included)
    return [
        str(epoch),
        *(metric_cell(value * scale) for value in values.values()),
        metric_cell(average * scale),
    ]
