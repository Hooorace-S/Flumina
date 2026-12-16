from __future__ import annotations

import os
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def configured_data_path(explicit: str | Path | None = None) -> Path:
    """
    Select the configured data path and expand its user directory.

    Args:
        explicit (str | Path | None): Data parent or direct processed dataset path.

    Returns:
        Path: First configured path from explicit, DATA_PATH, FLUMINA_DATA_ROOT, or the repository's data directory,
            in that order.
    """

    if explicit is not None and explicit != "":
        return Path(explicit).expanduser()

    for variable in ("DATA_PATH", "FLUMINA_DATA_ROOT"):
        value = os.environ.get(variable)
        if value:
            return Path(value).expanduser()
    return REPOSITORY_ROOT / "data"


def _looks_like_processed_dataset(path: Path) -> bool:
    """
    Recognize a dataset directory by its case-list files.

    Args:
        path (Path): Candidate processed dataset directory.

    Returns:
        bool: Whether labeled.txt and a train, val, or test list exist.
    """

    return (path / "labeled.txt").is_file() and any(
        (path / f"{role}.txt").is_file() for role in ("train", "val", "test")
    )


def resolve_dataset_root(data_path: str | Path, dataset_name: str) -> Path:
    """
    Resolve a processed dataset directory from a shared parent or a direct root.

    Args:
        data_path (str | Path): Shared data parent or processed dataset directory.
        dataset_name (str): Canonical directory name from the dataset registry.

    Returns:
        Path: Resolved dataset path; the selected path may not yet exist.
    """

    base = Path(data_path).expanduser()
    if not base.is_dir() and (base.exists() or base.is_symlink()):
        raise NotADirectoryError(f"Configured data path is not a directory: {base}")

    nested = base / dataset_name
    if _looks_like_processed_dataset(base):
        if _looks_like_processed_dataset(nested):
            raise ValueError(
                "Configured data path is ambiguous: both the path itself and its "
                f"{dataset_name!r} child look like processed datasets: {base}"
            )
        return base

    if base.name == dataset_name and not nested.is_dir():
        return base
    return nested


__all__ = [
    "REPOSITORY_ROOT",
    "configured_data_path",
    "resolve_dataset_root",
]
