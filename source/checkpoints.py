"""Write inference weights and maintain the validation-ranked checkpoint inventory."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
from torch import nn

from source.utils.runtime import clone_state_dict, unwrap_model


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """
    Inference checkpoint ranked by its validation score.

    Args:
        epoch (int): One-based checkpoint epoch.
        path (Path): Inference-weights path.
        validation_score (float): Score used to rank the checkpoint.
    """

    epoch: int
    path: Path
    validation_score: float


def save_run_file(path: Path, payload: object) -> None:
    """
    Write a complete run file before replacing the destination.

    Args:
        path (Path): Destination ending in .json or .pth.
        payload (object): JSON-serializable data or a PyTorch checkpoint.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex}")
    try:
        with temporary.open("wb") as handle:
            match path.suffix:
                case ".json":
                    document = json.dumps(
                        payload, indent=2, sort_keys=True, allow_nan=False
                    )
                    handle.write((document + "\n").encode("utf-8"))
                case _:
                    torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_inference_weights(
    path: Path,
    model: nn.Module,
    *,
    metadata: Mapping[str, Any],
) -> None:
    """
    Save unwrapped model weights as independent CPU tensors.

    Args:
        path (Path): Output inference-checkpoint path.
        model (nn.Module): Model whose current weights are saved.
        metadata (Mapping[str, Any]): Checkpoint identity and descriptive fields.
    """

    save_run_file(
        path,
        {
            "model_state_dict": clone_state_dict(unwrap_model(model).state_dict()),
            "metadata": dict(metadata),
        },
    )


class TopKCheckpointManager:
    """
    Validation-ranked inference checkpoints with atomic inventory updates.
    """

    def __init__(self, directory: str | Path, k: int) -> None:
        """
        Args:
            directory (str | Path): Directory owned by this checkpoint inventory.
            k (int): Positive number of highest-scoring checkpoints to retain.
        """
        self.directory = Path(directory)
        if self.directory.is_symlink():
            raise ValueError("Checkpoint directory cannot be a symlink")
        self.directory.mkdir(parents=True, exist_ok=True)
        self._canonical_directory = self.directory.resolve(strict=True)
        self.k = k
        # Keep the worst retained checkpoint last for candidate comparison.
        self._records: list[CheckpointRecord] = []

    @property
    def records(self) -> tuple[CheckpointRecord, ...]:
        """
        Returns:
            tuple[CheckpointRecord, ...]: Retained records sorted by descending validation score, then ascending epoch.
        """
        return tuple(self._records)

    def _validated_directory(self) -> Path:
        """
        Verify that the managed directory still has its original identity.

        Returns:
            Path: Canonical managed directory after checking for path changes.
        """
        resolved = self.directory.resolve(strict=True)
        if (
            self.directory.is_symlink()
            or resolved != self._canonical_directory
            or not resolved.is_dir()
        ):
            raise ValueError("Checkpoint directory identity changed")
        return resolved

    @staticmethod
    def _is_checkpoint_filename(name: str) -> bool:
        """
        Args:
            name (str): Candidate filename in the top-k directory.

        Returns:
            bool: Whether the name is the canonical epoch_NNNN.pth form for a positive epoch.
        """
        if not name.startswith("epoch_") or not name.endswith(".pth"):
            return False
        encoded = name[6:-4]
        if not encoded.isascii() or not encoded.isdigit():
            return False
        epoch = int(encoded)
        return epoch > 0 and name == f"epoch_{epoch:04d}.pth"

    def consider(
        self,
        model: nn.Module,
        *,
        epoch: int,
        validation_score: float,
        metadata: Mapping[str, Any],
    ) -> bool:
        """
        Stage weights when the candidate enters the retained checkpoint set.

        Args:
            model (nn.Module): Model supplying the candidate inference weights.
            epoch (int): Positive epoch not already in the retained set.
            validation_score (float): Finite ranking score; higher is better.
            metadata (Mapping[str, Any]): Inference identity and optional EMA settings.

        Returns:
            bool: Whether this checkpoint entered the retained set.
        """
        score = float(validation_score)
        if len(self._records) == self.k and score <= self._records[-1].validation_score:
            return False
        self._validated_directory()
        path = self.directory / f"epoch_{epoch:04d}.pth"
        save_inference_weights(
            path,
            model,
            metadata={
                **metadata,
                "epoch": epoch,
                "validation_score": score,
            },
        )
        candidate = CheckpointRecord(epoch, path, score)
        self._records = sorted(
            (*self._records, candidate),
            key=lambda record: (-record.validation_score, record.epoch),
        )[: self.k]
        return True

    def commit_inventory(self) -> None:
        """
        Publish the inventory and remove stale owned weight files.

        Commit resumable training state first so it references only retained files.
        """
        directory = self._validated_directory()
        records = self.records
        save_run_file(
            self.directory / "top_k.json",
            {
                "top_k": self.k,
                "checkpoints": [
                    {
                        "rank": rank,
                        "epoch": record.epoch,
                        "checkpoint": record.path.name,
                        "validation_score": record.validation_score,
                    }
                    for rank, record in enumerate(records, 1)
                ],
            },
        )
        retained = {record.path.name for record in records}
        for candidate in self.directory.iterdir():
            if candidate.name in retained or not self._is_checkpoint_filename(
                candidate.name
            ):
                continue
            if (
                not candidate.is_symlink()
                and candidate.is_file()
                and candidate.resolve().parent == directory
            ):
                candidate.unlink()

    def restore(
        self,
        entries: Iterable[Mapping[str, Any]],
        *,
        completed_epoch: int,
        pending_validation_epoch: int | None,
        validation_epochs: range,
    ) -> None:
        """
        Read retained records from disk and check them before installing the ranking.

        Args:
            entries (Iterable[Mapping[str, Any]]): Saved epochs, filenames and validation scores.
            completed_epoch (int): Last completed training epoch.
            pending_validation_epoch (int | None): Validation still to replay.
            validation_epochs (range): Configured validation schedule.
        """
        records = []
        for entry in entries:
            if "filename" not in entry:
                raise ValueError("Top-k checkpoint inventory entry has no filename")
            filename = str(entry["filename"])
            if Path(filename).name != filename or filename in {"", ".", ".."}:
                raise ValueError(f"Invalid top-k checkpoint filename: {filename!r}")
            records.append(
                CheckpointRecord(
                    int(entry["epoch"]),
                    self.directory / filename,
                    float(entry["validation_score"]),
                )
            )
        if any(
            record.epoch > completed_epoch
            or record.epoch == pending_validation_epoch
            or record.epoch not in validation_epochs
            for record in records
        ):
            raise ValueError(
                "Retained checkpoint epochs conflict with the validation schedule"
            )
        if len(records) > self.k or len({record.epoch for record in records}) != len(
            records
        ):
            raise ValueError("Invalid retained checkpoint count or duplicate epochs")
        for record in records:
            path = record.path
            if (
                path.is_symlink()
                or not path.is_file()
                or path.resolve().parent != self._validated_directory()
            ):
                raise ValueError(
                    f"Checkpoint must be a regular file in {self.directory}: {path}"
                )
            if (
                not math.isfinite(record.validation_score)
                or path.name != f"epoch_{record.epoch:04d}.pth"
            ):
                raise ValueError(f"Invalid retained checkpoint: {path}")
        records.sort(key=lambda record: (-record.validation_score, record.epoch))
        self._records = records
