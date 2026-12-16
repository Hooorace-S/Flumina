from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from source.dataset.dataset import EvaluationDataset, TrainingDataset
from source.dataset.runtime_contracts import (
    DatasetRuntimeContract,
    get_dataset_contract,
    voxel_spacing,
)
from source.dataset.selection import (
    CaseSelection,
    case_identifier,
    ensure_disjoint_splits,
    read_case_list,
)
from source.paths import resolve_dataset_root

if TYPE_CHECKING:
    from source.config.training import TrainingConfig


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """
    Validated memberships and metadata for one stage of a run.

    Args:
        root (Path): Processed dataset directory.
        contract (DatasetRuntimeContract): Registered geometry and loader defaults.
        train (tuple[str, ...]): Labeled training cases in file order.
        validation (tuple[str, ...]): Labeled validation cases in file order.
        test (CaseSelection): Pooled test membership after filtering unlabeled scans.
        metadata (dict[str, dict[str, Any]]): Selected cases' spacing and optional patient identity.
    """

    root: Path
    contract: DatasetRuntimeContract
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: CaseSelection
    metadata: dict[str, dict[str, Any]]


def _case_metadata(
    root: Path, contract: DatasetRuntimeContract, names: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """
    Args:
        root (Path): Processed directory with optional name_mapping.json.
        contract (DatasetRuntimeContract): Source of spacing when a case has no override.
        names (Sequence[str]): Selected case identifiers from all three splits.

    Returns:
        dict[str, dict[str, Any]]: Per-case spacing and optional patient_id. Stored spacing takes precedence.
    """
    metadata: dict[str, dict[str, Any]] = {
        name: {"spacing": contract.canonical_spacing} for name in names
    }
    path = root / "name_mapping.json"
    if not path.is_file():
        return metadata
    samples = json.loads(path.read_text(encoding="utf-8"))["samples"]
    if not isinstance(samples, list):
        raise ValueError(f"Expected a samples list in {path}")
    seen = set()
    for row in samples:
        name = case_identifier(row["processed_name"])
        if name in seen:
            raise ValueError(f"Duplicate processed_name {name!r} in {path}")
        seen.add(name)
        if name not in metadata:
            continue
        spacing = row.get("spacing")
        if spacing is not None:
            metadata[name]["spacing"] = voxel_spacing(spacing, case_id=name)
        patient = row.get("patient_id")
        if patient is not None:
            if not isinstance(patient, str):
                raise ValueError(f"Invalid patient_id for {name!r} in {path}")
            metadata[name]["patient_id"] = patient
    return metadata


def validate_training_splits(args: TrainingConfig) -> DatasetSplits:
    """
    Read train, validation, pooled test and labeled lists, then check case and patient separation.

    Args:
        args (TrainingConfig): Processed dataset location and registered identity.

    Returns:
        DatasetSplits: Ordered labeled cases and metadata from this read of the files.

    Raises:
        ValueError: If a split is empty, repeats a case, contains no labeled case or overlaps another split.
            BraTS also requires disjoint patient identities for its labeled cases.
    """
    contract = get_dataset_contract(args.dataset_name)
    root = resolve_dataset_root(args.data_path, contract.dataset_name)
    requested = {
        role: read_case_list(root / f"{role}.txt") for role in ("train", "val", "test")
    }
    ensure_disjoint_splits(requested, "case_id")
    labeled = set(read_case_list(root / "labeled.txt"))
    selected = {}
    for role, names in requested.items():
        included = tuple(name for name in names if name in labeled)
        if not included:
            raise ValueError(
                f"No labeled cases from {root / (role + '.txt')} are available"
            )
        selected[role] = included
    metadata = _case_metadata(
        root, contract, (*selected["train"], *selected["val"], *selected["test"])
    )
    if contract.dataset_name == "BraTS-2025-GLI":
        patients = {}
        for role, names in selected.items():
            ids = set()
            for name in names:
                patient = metadata[name].get("patient_id", "").strip()
                if not patient:
                    raise ValueError(
                        f"Missing patient_id for {name!r} in the {role} split"
                    )
                ids.add(patient)
            patients[role] = ids
        ensure_disjoint_splits(patients, "patient_id")
    excluded = tuple(name for name in requested["test"] if name not in labeled)
    return DatasetSplits(
        root,
        contract,
        selected["train"],
        selected["val"],
        CaseSelection(selected["test"], excluded),
        metadata,
    )


def _seed_worker(_worker_id: int) -> None:
    """
    Args:
        _worker_id (int): Worker index already included in the initial PyTorch seed.
    """
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)


def _make_loader(
    dataset: Dataset,
    args: TrainingConfig,
    *,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    seed_offset: int,
    shuffle: bool = False,
    pin_memory: bool | None = None,
    collate_fn: Callable | None = None,
) -> DataLoader:
    """
    Args:
        dataset (Dataset): Selected cases.
        args (TrainingConfig): Random seed and worker persistence.
        batch_size (int): Cases per batch.
        num_workers (int): Number of loader subprocesses.
        prefetch_factor (int): Batches queued by each worker.
        seed_offset (int): Split-specific offset from the training seed.
        shuffle (bool): Shuffle training cases for each iteration.
        pin_memory (bool | None): Pin host memory, with None selecting CUDA availability.
        collate_fn (Callable | None): Batch assembly function, or None for PyTorch's default.

    Returns:
        DataLoader: Seeded loader with the requested batch and worker settings.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(args.seed + seed_offset),
        worker_init_fn=_seed_worker if num_workers else None,
        persistent_workers=bool(num_workers and args.persistent_workers),
        prefetch_factor=prefetch_factor if num_workers else None,
        pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
        collate_fn=collate_fn,
    )


def _evaluation_dataset(
    splits: DatasetSplits, names: Sequence[str]
) -> EvaluationDataset:
    """
    Args:
        splits (DatasetSplits): Checked files and metadata for this run stage.
        names (Sequence[str]): Ordered validation or test cases.

    Returns:
        EvaluationDataset: Native-shape cases with the registered target encoding.
    """
    contract = splits.contract
    return EvaluationDataset(
        splits.root,
        names,
        num_classes=contract.num_classes,
        in_channels=contract.in_channels,
        one_hot_targets=not contract.categorical_evaluation_targets,
        metadata_by_name=splits.metadata,
    )


def setup_train_val_dataloaders(
    args: TrainingConfig, splits: DatasetSplits
) -> tuple[DataLoader, DataLoader]:
    """
    Args:
        args (TrainingConfig): Sampling, crop, batch size and worker settings.
        splits (DatasetSplits): Memberships and metadata checked before training.

    Returns:
        tuple[DataLoader, DataLoader]: Shuffled training crops and native-shape validation sample lists.
    """
    contract = splits.contract
    train = TrainingDataset(
        splits.root,
        splits.train,
        num_classes=contract.num_classes,
        in_channels=contract.in_channels,
        crop_size=args.crop_size,
        augmentation=args.augmentation,
    )
    validation = _evaluation_dataset(splits, splits.validation)
    return (
        _make_loader(
            train,
            args,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            seed_offset=0,
            shuffle=True,
            # Extensive crops have different amounts of context for each affine transform.
            collate_fn=list if args.augmentation == "extensive" else None,
        ),
        _make_loader(
            validation,
            args,
            batch_size=1,
            num_workers=contract.evaluation_num_workers,
            prefetch_factor=1,
            seed_offset=1,
            pin_memory=contract.evaluation_pin_memory,
            collate_fn=list,
        ),
    )


def setup_evaluation_dataloader(
    args: TrainingConfig,
) -> tuple[DataLoader, CaseSelection]:
    """
    Args:
        args (TrainingConfig): Processed dataset, batch size and loader settings.

    Returns:
        tuple[DataLoader, CaseSelection]: Pooled test loader and the membership checked after training. Each batch is a list
            of native-shape image, target, case ID and metadata tuples.
    """
    splits = validate_training_splits(args)
    contract = splits.contract
    test = _evaluation_dataset(splits, splits.test.included)
    batch_size = args.batch_size if contract.dataset_name == "BraTS-2025-GLI" else 1
    prefetch = 1 if contract.dataset_name == "AMOS-2022" else args.prefetch_factor
    loader = _make_loader(
        test,
        args,
        batch_size=batch_size,
        num_workers=contract.evaluation_num_workers,
        prefetch_factor=prefetch,
        seed_offset=2,
        pin_memory=contract.evaluation_pin_memory,
        collate_fn=list,
    )
    return loader, splits.test
