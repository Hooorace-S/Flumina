from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from source.dataset.selection import read_case_list
from source.dataset.runtime_contracts import get_dataset_contract, voxel_spacing


def dataset_identity(dataset: str) -> tuple[str, str]:
    """
    Resolve the evaluation name and its physical dataset.

    Args:
        dataset (str): Dataset alias or AMOS modality view.

    Returns:
        tuple[str, str]: Canonical name with any AMOS modality suffix, followed by the shared storage and label schema name.
    """
    match dataset:
        case "AMOS-2022-CT" | "AMOS-2022-MRI":
            return dataset, "AMOS-2022"
        case _:
            name = get_dataset_contract(dataset).dataset_name
            return name, name


def sha256_file(path: Path) -> str:
    """
    Hash a file in bounded memory.

    Args:
        path (Path): File to read as bytes.

    Returns:
        str: Hexadecimal SHA-256 digest of the full file.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """
    Read a UTF-8 JSON document and require an object at its root.

    Args:
        path (Path): JSON file to load.

    Returns:
        dict[str, Any]: Decoded object with its stored fields preserved.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _relative_file(root: Path, value: object, *, kind: str) -> Path:
    """
    Resolve a manifest file path within the processed dataset root.

    Args:
        root (Path): Resolved dataset directory.
        value (str): Nonempty relative file path without parent traversal.
        kind (str): File role used in validation errors.

    Returns:
        Path: Existing resolved file contained by root.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"Manifest {kind} path is missing")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(
            f"Manifest {kind} path must remain inside dataset root: {value}"
        )
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(
            f"Manifest {kind} file is missing or escapes dataset root: {root / path}"
        )
    return resolved


@dataclass(frozen=True)
class Case:
    """
    Files and geometry for one processed image and label pair.

    Args:
        case_id (str): Unique case identifier.
        volume_path (Path): Stored image array file.
        label_path (Path): Stored categorical label array file.
        spacing (tuple[float, float, float]): Voxel spacing in stored spatial axis order, in mm.
        metadata (dict[str, Any]): Case identity, modality, and label integrity fields.
        output (dict[str, Any]): Manifest output descriptor containing the declared shapes and dtypes.
    """

    case_id: str
    volume_path: Path
    label_path: Path
    spacing: tuple[float, float, float]
    metadata: dict[str, Any]
    output: dict[str, Any]


@dataclass(frozen=True)
class EvaluationData:
    """
    Selected evaluation cases with their membership and manifest provenance.

    Args:
        cases (tuple[Case, ...]): Validated labeled cases in evaluation order.
        provenance (dict[str, Any]): Manifest hashes, split hashes, selection, and storage metadata.
    """

    cases: tuple[Case, ...]
    provenance: dict[str, Any]


def _validate_release_list(
    payload: Mapping[str, Any], path: Path, names: Sequence[str]
) -> None:
    """
    Verify the declared case count when release metadata names the file.

    Args:
        payload (Mapping[str, Any]): Processed manifest with optional release_lists entries.
        path (Path): Membership file whose release metadata is checked.
        names (Sequence[str]): Case identifiers already read from the file.

    Raises:
        ValueError: If the declared case count disagrees with the list.
    """
    release = payload.get("release_lists", {}).get(path.stem, {})
    if release.get("path") == path.name and release.get("count", len(names)) != len(
        names
    ):
        raise ValueError(f"Case count differs from manifest release_lists: {path}")


def prepare_data(
    dataset: str,
    config: Mapping[str, Any],
    data_path: str | Path,
    *,
    membership_file: str | Path | None = None,
) -> EvaluationData:
    """
    Resolve labeled test cases and validate their manifest and split separation.

    Args:
        dataset (str): Canonical evaluation dataset name or AMOS modality view.
        config (Mapping[str, Any]): Validated physical dataset settings and optional saved membership file.
        data_path (str | Path): Processed dataset directory or shared parent.
        membership_file (str | Path | None): Explicit case list overriding the saved membership_file or default test.txt.

    Returns:
        EvaluationData: Selected case descriptors with validated spacing, label contracts, and split provenance. Image and label
            arrays are opened by load_case.

    Raises:
        ValueError: If the cohort membership, case geometry, or label or storage metadata is invalid.
        FileNotFoundError: If the manifest, split list, or a selected array file is missing or an array path escapes the root.
    """
    physical = config["dataset_name"]
    contract = get_dataset_contract(physical)
    supplied = Path(data_path).expanduser()
    root = supplied if (supplied / "manifest.json").is_file() else supplied / physical
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset manifest not found: {manifest_path}"
        )
    payload = read_json(manifest_path)
    descriptor = payload["dataset"]
    actual = get_dataset_contract(descriptor["name"]).dataset_name
    if actual != physical:
        raise ValueError(
            f"Dataset mismatch: requested {physical}, manifest declares {actual}"
        )
    root = root.resolve()

    channels = descriptor.get("channel_order")
    if channels is None:
        channels = [item["name"] for item in descriptor["modalities"]]
    if tuple(channels) != contract.channel_names:
        raise ValueError(f"Channel order differs from trained contract: {channels}")

    labels = descriptor.get("label_names", descriptor.get("labels"))
    ids = (
        sorted(int(key) for key in labels)
        if isinstance(labels, dict)
        else sorted(int(key) for key, _ in labels)
    )
    if ids != list(range(contract.num_classes)):
        raise ValueError(f"Manifest label set differs from {physical}: {ids}")

    records: dict[str, dict[str, Any]] = {}
    for record in payload["cases"]:
        name = record["case_id"]
        if (
            not name
            or Path(name).name != name
            or name in {".", ".."}
            or name in records
        ):
            raise ValueError(f"Invalid or repeated manifest case_id: {name!r}")
        records[name] = record

    membership_path = (
        root / (membership_file or config.get("membership_file") or "test.txt")
    ).resolve()
    requested = read_case_list(membership_path)
    labeled_path = root / "labeled.txt"
    labeled_names = read_case_list(labeled_path)
    _validate_release_list(payload, labeled_path, labeled_names)
    _validate_release_list(payload, membership_path, requested)
    labeled = set(labeled_names)
    selected = tuple(name for name in requested if name in labeled)
    excluded = tuple(name for name in requested if name not in labeled)
    if not selected:
        raise ValueError(f"Test list has no labeled cases: {membership_path}")
    if any(name not in records for name in selected):
        raise ValueError("Selected labeled case is absent from processed manifest")

    train_path = root / "train.txt"
    val_path = root / "val.txt"
    train_names, val_names = read_case_list(train_path), read_case_list(val_path)
    _validate_release_list(payload, train_path, train_names)
    _validate_release_list(payload, val_path, val_names)
    cohorts = {
        "train": set(train_names) & labeled,
        "val": set(val_names) & labeled,
        "test": set(selected),
    }
    split_pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for left, right in split_pairs:
        overlap = cohorts[left] & cohorts[right]
        if overlap:
            raise ValueError(f"{left}/{right} case overlap: {sorted(overlap)[:5]}")
    if physical == "BraTS-2025-GLI":
        patients: dict[str, set[str]] = {}
        for role, names in cohorts.items():
            ids = [records.get(name, {}).get("patient_id") for name in names]
            if any(not isinstance(pid, str) or not pid.strip() for pid in ids):
                raise ValueError(
                    f"Missing patient_id prevents patient separation verification for {role}"
                )
            patients[role] = {pid.strip() for pid in cast(list[str], ids)}
        for left, right in split_pairs:
            if patients[left] & patients[right]:
                raise ValueError(f"{left}/{right} patient overlap")

    modality = dataset.removeprefix(f"{physical}-") if dataset != physical else None
    if physical == "AMOS-2022" and any(
        records[name].get("modality") not in {"CT", "MRI"} for name in selected
    ):
        raise ValueError(
            "AMOS evaluation requires explicit CT/MRI modality for every selected case"
        )
    if modality:
        selected = tuple(
            name for name in selected if records[name]["modality"] == modality
        )
        if not selected:
            raise ValueError(f"No {modality} cases in selected AMOS cohort")

    cases: list[Case] = []
    for case_id in selected:
        record = records[case_id]
        spacing = voxel_spacing(
            record["geometry"]["canonical_spacing"], case_id=case_id
        )
        dropped = record["label_support"]["dropped_nonzero_label_voxels"]
        if type(dropped) is not int or dropped < 0:
            raise ValueError(f"{case_id}: invalid dropped_nonzero_label_voxels")
        if record["label_status"] != "labeled":
            raise ValueError(
                f"{case_id}: labeled.txt conflicts with manifest label_status"
            )
        if record["storage_backend"] != "b2nd":
            raise ValueError(f"{case_id}: expected canonical b2nd storage")
        output = record["output"]
        transform = output["transform"]
        if not all(
            transform[key].startswith("identity")
            for key in ("volume_axis", "label_axis")
        ):
            raise ValueError(
                f"{case_id}: canonical B2ND data must declare identity spatial transforms"
            )
        if modality == "MRI":
            counts = output["canonical"]["label"]["counts"]
            if any(counts.get(str(label), 0) != 0 for label in (14, 15)):
                raise ValueError(f"{case_id}: MRI labels 14/15 must be absent")

        metadata = {
            "patient_id": record.get("patient_id"),
            "modality": record.get("modality"),
            "dropped_nonzero_label_voxels": dropped,
            "data_integrity_status": "complete"
            if dropped == 0
            else "cropped_nonzero_label_loss",
        }
        cases.append(
            Case(
                case_id=case_id,
                volume_path=_relative_file(root, output.get("volume"), kind="volume"),
                label_path=_relative_file(root, output.get("label"), kind="label"),
                spacing=spacing,
                metadata=metadata,
                output=output,
            )
        )

    provenance = {
        "physical_dataset": physical,
        "dataset_root": root.name,
        "processed_manifest": manifest_path.name,
        "processed_manifest_sha256": sha256_file(manifest_path),
        "membership_file": membership_path.name,
        "membership_sha256": sha256_file(membership_path),
        "train_membership_sha256": sha256_file(train_path),
        "val_membership_sha256": sha256_file(val_path),
        "requested_case_count": len(requested),
        "excluded_unlabeled_cases": list(excluded),
        "modality_filter": modality,
        "case_ids": list(selected),
        "case_count": len(cases),
        "evaluation_space": "processed_crop",
        "preprocessing": "stored normalization and geometry; dtype conversion and channel-last to channel-first only",
        "spacing_source": "cases[].geometry.canonical_spacing in stored array axis order",
        "label_support_masking": "none; preserves source evaluation on canonical labels including mapped background",
        "cropped_nonzero_label_voxels": sum(
            case.metadata["dropped_nonzero_label_voxels"] for case in cases
        ),
        "storage_backends": ["b2nd"],
    }
    return EvaluationData(tuple(cases), provenance)


def _read_array(path: Path) -> np.ndarray:
    """
    Decode a complete canonical B2ND array with one decompression thread.

    Args:
        path (Path): Read-only B2ND array file.

    Returns:
        np.ndarray: Decoded array in stored axis order and dtype.
    """
    import blosc2

    # Blosc2 4.1.2 types all open keywords as dicts, including its string mmap_mode.
    open_array = cast(Callable[..., blosc2.NDArray], blosc2.open)
    store = open_array(str(path), mode="r", mmap_mode="r", dparams={"nthreads": 1})
    return np.asarray(store[:])


def load_case(
    case: Case, *, in_channels: int, num_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a canonical spatial-last B2ND image and its categorical reference.

    Args:
        case (Case): Input files and their declared array descriptors.
        in_channels (int): Expected image channel count C.
        num_classes (int): Number of categorical classes, including background.

    Returns:
        tuple[np.ndarray, np.ndarray]: Contiguous float32 image (C, S0, S1, S2) and uint8 target (S0, S1, S2).
            The spatial axes are XYZ for BraTS and DHW for the other datasets.
    """
    image = _read_array(case.volume_path)
    target = _read_array(case.label_path)
    for key, array in (("volume", image), ("label", target)):
        native = case.output["native"][key]
        canonical = case.output["canonical"][key]
        if not native["shape"] == canonical["shape"] == list(array.shape):
            raise ValueError(
                f"{case.case_id}: decoded {key} shape disagrees with manifest"
            )
        if (
            np.dtype(native["dtype"]) != array.dtype
            or np.dtype(canonical["dtype"]) != array.dtype
        ):
            raise ValueError(
                f"{case.case_id}: decoded {key} dtype disagrees with manifest"
            )
    if (
        target.ndim != 3
        or 0 in target.shape
        or image.shape != (*target.shape, in_channels)
    ):
        raise ValueError(
            f"{case.case_id}: image/label shape mismatch {image.shape} / {target.shape}"
        )
    if not np.issubdtype(image.dtype, np.floating) or not np.issubdtype(
        target.dtype, np.integer
    ):
        raise ValueError(
            f"{case.case_id}: expected floating image and integer categorical labels"
        )
    if not np.isfinite(image).all() or target.min() < 0 or target.max() >= num_classes:
        raise ValueError(f"{case.case_id}: nonfinite image or invalid class label")
    return (
        np.ascontiguousarray(np.moveaxis(image, -1, 0), dtype=np.float32),
        np.ascontiguousarray(target, dtype=np.uint8),
    )
