from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import repeat
from pathlib import Path
from typing import cast

import blosc2
import nibabel as nib
import numpy as np
import yaml


DATASET = "BraTS-2025-GLI"
CHANNEL_NAMES = {"t2f": "FLAIR", "t1c": "T1ce", "t1n": "T1", "t2w": "T2"}
LABEL_NAMES = ("background", "NETC", "SNFH", "ET", "RC")


def load_config(path: str | Path) -> dict:
    """
    Load and validate preprocessing and storage settings.

    Args:
        path (str | Path): YAML configuration file; project_root is relative to its directory.

    Returns:
        dict: Settings with absolute Path values for raw_root, output_root, and split_root.
    """
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("dataset") != DATASET:
        raise ValueError(f"Expected dataset {DATASET}")
    base = (path.parent / config.get("project_root", "../..")).resolve()
    for key in ("raw_root", "output_root", "split_root"):
        config[key] = (base / config[key]).resolve()
    processing = config["processing"]
    processing.update(
        channel_order=list(CHANNEL_NAMES), label_values=list(range(len(LABEL_NAMES)))
    )
    if processing["minimum_size"] < 1:
        raise ValueError("minimum_size must be positive")
    if config.get("workers", 1) < 1:
        raise ValueError("workers must be positive")
    storage = config["storage"]
    storage.update(
        backend="b2nd",
        codec="LZ4HC",
        support_bitorder="little",
        foreground_dtype="uint32",
    )
    if (
        storage["chunk_spatial"] < storage["block_spatial"]
        or storage["block_spatial"] < 1
    ):
        raise ValueError("Storage chunks must contain positive blocks")
    return config


def safe_id(value: str) -> str:
    """
    Validate a case identifier for use as one path component.

    Args:
        value (str): Candidate case identifier.

    Returns:
        str: Validated case identifier, unchanged.
    """
    if not value or value in (".", "..") or any(c in value for c in "/\\\x00"):
        raise ValueError(f"Unsafe case ID: {value!r}")
    return value


def read_inventory(config: dict) -> tuple[list[dict], dict[str, list[str]]]:
    """
    Resolve source scans and validate the frozen split assignments.

    Args:
        config (dict): Resolved raw_root and split_root plus the source directory mapping.

    Returns:
        tuple[list[dict], dict[str, list[str]]]: Case records in CSV order with modality paths, optional segmentation paths, and
            membership, followed by ordered case lists keyed by split.
    """
    root = config["split_root"]
    primary_roles = ("train", "val", "test")
    lists = {}
    for role in (*primary_roles, "labeled", "unlabeled"):
        lines = (root / f"{role}.txt").read_text(encoding="utf-8").splitlines()
        names = [safe_id(line) for line in lines]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate IDs in {role}")
        lists[role] = names
    partition = [(name, role) for role in primary_roles for name in lists[role]]
    membership = dict(partition)
    if len(membership) != len(partition):
        raise ValueError("Train, validation, and test overlap")
    labeled, unlabeled = set(lists["labeled"]), set(lists["unlabeled"])
    if labeled & unlabeled or set(membership) != labeled | unlabeled:
        raise ValueError("Split membership disagrees with labeled cases")
    with (root / "cases.csv").open(newline="") as handle:
        cases = list(csv.DictReader(handle))
    ids = [safe_id(row["case_id"]) for row in cases]
    if len(ids) != len(set(ids)) or set(ids) != labeled | unlabeled:
        raise ValueError("Frozen case mapping disagrees with the split lists")
    patient_roles, component_roles = {}, {}
    for case in cases:
        role = membership[case["case_id"]]
        for key, assignments in (
            ("patient_id", patient_roles),
            ("duplicate_component", component_roles),
        ):
            identifier = (case[key] or "").strip()
            if identifier and assignments.setdefault(identifier, role) != role:
                raise ValueError(f"{key} crosses train/validation/test boundaries")
    channels = config["processing"]["channel_order"]
    seen_source_files = set()
    for case in cases:
        case_id = case["case_id"]
        original = safe_id(case["raw_case_id"])
        source = config["raw_root"] / config["sources"][case["source_key"]]
        case_dir = source / original
        if not case_dir.is_dir():
            matches = list(source.glob(f"**/{original}"))
            matches = [path for path in matches if path.is_dir()]
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one source directory for {case_id}")
            case_dir = matches[0]
        files = {token: case_dir / f"{original}-{token}.nii.gz" for token in channels}
        is_labeled = case_id in labeled
        files["seg"] = case_dir / f"{original}-seg.nii.gz" if is_labeled else None
        for path in files.values():
            if path is not None and not path.is_file():
                raise FileNotFoundError(path)
        first_channel = files[channels[0]]
        if first_channel in seen_source_files:
            raise ValueError(f"Repeated source scan for {case_id}")
        seen_source_files.add(first_channel)
        case["files"] = files
        case["subset"] = membership[case_id]
        case["status"] = "labeled" if is_labeled else "unlabeled"
        case["label_status"] = case["status"]
        case["source_role"] = case["source_key"]
    return cases, lists


def load_canonical(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    """
    Read one NIfTI image in canonical RAS orientation.

    Args:
        path (Path): MRI channel or categorical segmentation NIfTI file.

    Returns:
        tuple[np.ndarray, nib.Nifti1Image]: Float32 data with shape (X, Y, Z), followed by the reoriented image containing its
            affine and voxel spacing.
    """
    image = cast(nib.Nifti1Image, nib.load(path))
    affine = cast(np.ndarray, image.affine)
    if len(image.shape) != 3 or not np.isfinite(affine).all():
        raise ValueError(f"Expected a finite 3-D NIfTI: {path.name}")
    if abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        raise ValueError(f"Singular affine: {path.name}")
    image = nib.as_closest_canonical(image)
    if nib.aff2axcodes(image.affine) != ("R", "A", "S"):
        raise ValueError(f"Canonical orientation is not RAS: {path.name}")
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite image: {path.name}")
    return data, image


def crop_bounds(volume: np.ndarray, minimum: int) -> tuple[tuple, tuple, dict]:
    """
    Compute mmFormer bounds using foreground maxima as exclusive stops.

    Crop support uses the raw maximum across channels. Short axes are expanded within the source grid, then padded if needed to
    reach minimum.

    Args:
        volume (np.ndarray): Raw float32 MRI with shape (4, X, Y, Z), in FLAIR, T1ce, T1, T2 order.
        minimum (int): Minimum output extent for each spatial axis after padding.

    Returns:
        tuple[tuple[slice, ...], tuple[tuple[int, int], ...], dict]: XYZ crop slices, per-axis (before, after) zero padding, and
            crop/repair geometry.
    """
    coordinates = np.where(np.amax(volume, axis=0) != 0)
    if not coordinates[0].size:
        raise ValueError("MRI crop support is empty")
    bounds = []
    padding = []
    foreground_bounds = []
    legacy_bounds = []
    legacy_shape = []
    corrected_axes = []
    for axis, positions in enumerate(coordinates):
        low, high = int(positions.min()), int(positions.max())
        foreground_bounds.append([low, high])
        if high - low < minimum:
            extra = int((minimum - (high - low)) / 2)
            high += extra + 1
            low -= extra
        if low < 0:
            high -= low
            low = 0
        legacy_bounds.append([low, high])
        size = volume.shape[axis + 1]
        high = min(high, size)
        legacy_shape.append(high - low)
        needs_repair = high - low < minimum
        corrected_axes.append(needs_repair)
        before = after = 0
        if needs_repair:
            extent = min(minimum, size)
            extra = extent - (high - low)
            low = min(max(0, low - extra // 2), size - extent)
            high = low + extent
            missing = minimum - extent
            before, after = missing // 2, missing - missing // 2
        bounds.append(slice(low, high))
        padding.append((before, after))
    geometry = {
        "crop_support": "np.amax(canonical_raw_cxyz, axis=0) != 0",
        "crop_mode": "mmformer",
        "mri_foreground_bounds_inclusive": foreground_bounds,
        "mmformer_legacy_bounds_max_as_exclusive": legacy_bounds,
        "mmformer_legacy_realized_shape": legacy_shape,
        "crop_bounds": [[s.start, s.stop] for s in bounds],
        "padding": [list(pair) for pair in padding],
        "corrected_axes": corrected_axes,
    }
    return tuple(bounds), tuple(padding), geometry


def normalize(
    volume: np.ndarray, channels: Sequence[str] = tuple(CHANNEL_NAMES)
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Z-normalize each modality on shared nonzero MRI support.

    Each channel uses every voxel where any modality is nonzero; values outside that support remain zero. Statistics are
    computed before cropping.

    Args:
        volume (np.ndarray): Finite uncropped float32 MRI with shape (4, X, Y, Z), in FLAIR, T1ce, T1, T2 order.
        channels (Sequence[str]): NIfTI modality tokens in the same order as the volume channels.

    Returns:
        tuple[np.ndarray, np.ndarray, list[dict]]: Float32 normalized MRI with the input shape, bool support with shape
            (X, Y, Z), and per-channel statistics in the input modality order.
    """
    support = np.any(volume != 0, axis=0)
    output = np.zeros_like(volume, dtype=np.float32)
    statistics = []
    for index, channel in enumerate(volume):
        own = channel[channel != 0].astype(np.float64, copy=False)
        own_std = float(own.std()) if own.size else 0.0
        if own_std < 1e-6:
            raise ValueError(f"Degenerate MRI channel {channels[index]}")
        values = channel[support].astype(np.float64, copy=False)
        mean, std = float(values.mean()), float(values.std())
        if std < 1e-6:
            raise ValueError("Invalid shared-support normalization statistics")
        output[index, support] = ((values - mean) / std).astype(np.float32)
        statistics.append(
            {
                "channel": channels[index],
                "raw_mean": mean,
                "raw_std": std,
                "raw_min": float(values.min()),
                "raw_max": float(values.max()),
                "raw_nonzero_voxels": int(own.size),
                "raw_nonzero_std": own_std,
                "normalized_min": float(output[index, support].min()),
                "normalized_max": float(output[index, support].max()),
                "normalized_mean": float(output[index, support].mean(dtype=np.float64)),
                "normalized_std": float(output[index, support].std(dtype=np.float64)),
            }
        )
    return output, support, statistics


def preprocess_case(case: dict, config: dict) -> tuple[dict, dict]:
    """
    Normalize the full scan, then crop and pad the storage arrays.

    Args:
        case (dict): Source case metadata and files mapping modality tokens to NIfTI paths. The segmentation path is None
            for an unlabeled case.
        config (dict): Processing settings for the modality order, labels, and minimum crop extent, plus sidecar storage
            settings.

    Returns:
        tuple[dict, dict]: Named arrays and a case record with geometry and statistics. Arrays contain float32 volume
            (X, Y, Z, 4) in FLAIR, T1ce, T1, T2 order and 1D uint8 support packed in C order with little bit order. Labeled
            cases also include uint8 labels (X, Y, Z) and sorted uint32 C-order foreground indices (F,), where F is the number
            of nonzero labels.
    """
    processing, storage = config["processing"], config["storage"]
    channels = processing["channel_order"]
    images, arrays = [], []
    for token in channels:
        array, image = load_canonical(case["files"][token])
        arrays.append(array)
        images.append(image)
    reference = images[0]
    label = None
    label_path = case["files"]["seg"]
    if label_path is not None:
        label, image = load_canonical(label_path)
        images.append(image)
        if not set(np.unique(label)) <= set(processing["label_values"]):
            raise ValueError(f"Invalid categorical labels: {case['case_id']}")
        label = label.astype(np.uint8)
    for image in images[1:]:
        if image.shape != reference.shape or not np.allclose(
            image.affine, reference.affine, rtol=1e-5, atol=1e-4
        ):
            raise ValueError(f"Image/label geometry mismatch: {case['case_id']}")
    raw = np.stack(arrays, axis=0)
    crop, padding, geometry = crop_bounds(raw, processing["minimum_size"])
    normalized, uncropped_support, statistics = normalize(raw, channels)
    volume = np.ascontiguousarray(
        np.pad(
            np.moveaxis(normalized[(slice(None), *crop)], 0, -1), (*padding, (0, 0))
        ),
        dtype=np.float32,
    )
    support = np.pad(uncropped_support[crop], padding)
    result = {
        "volume": volume,
        "support": np.packbits(
            support.reshape(-1), bitorder=storage["support_bitorder"]
        ),
    }
    outside = dropped = 0
    if label is not None:
        outside = int(np.count_nonzero((label != 0) & ~uncropped_support))
        dropped = int(np.count_nonzero(label) - np.count_nonzero(label[crop]))
        result["label"] = np.ascontiguousarray(
            np.pad(label[crop], padding), dtype=np.uint8
        )
        foreground_dtype = np.dtype(storage["foreground_dtype"])
        if result["label"].size > np.iinfo(foreground_dtype).max:
            raise ValueError("Foreground indexing exceeds uint32 capacity")
        result["foreground_index"] = np.flatnonzero(
            result["label"].reshape(-1) != 0
        ).astype(foreground_dtype)
    affine = reference.affine.copy()
    offset = np.array([s.start - padding[axis][0] for axis, s in enumerate(crop)])
    affine[:3, 3] = reference.affine[:3, :3] @ offset + reference.affine[:3, 3]
    geometry.update(
        {
            "canonical_shape": list(reference.shape),
            "canonical_orientation": ["R", "A", "S"],
            "canonical_spacing": [float(x) for x in reference.header.get_zooms()[:3]],
            "canonical_affine": reference.affine.tolist(),
            "output_affine": affine.tolist(),
            "output_shape": list(volume.shape[:3]),
        }
    )
    record = {key: value for key, value in case.items() if key != "files"}
    record.update(
        {
            "geometry": geometry,
            "normalization": statistics,
            "label_support": {
                "outside_shared_mri_foreground_voxels": outside,
                "dropped_nonzero_label_voxels": dropped,
                "valid_support_voxels": int(np.count_nonzero(support)),
            },
        }
    )
    return result, record


def write_case(case: dict, config: dict) -> dict:
    """
    Write one B2ND case and verify the saved data.

    Args:
        case (dict): Source case record with resolved file paths and case metadata.
        config (dict): Resolved output_root, processing settings, and storage settings for preprocessing, compression, tiling,
            and NumPy sidecars.

    Returns:
        dict: Case record with output paths, array shapes and dtypes, and storage metadata.
    """
    arrays, record = preprocess_case(case, config)
    case_id, output = case["case_id"], config["output_root"]
    storage = config["storage"]
    layout = {
        "volume": ("vol", "vol", "b2nd"),
        "label": ("seg", "seg", "b2nd"),
        "support": ("support", "support", "npy"),
        "foreground_index": ("sampling", "foreground", "npy"),
    }
    saved = {
        **dict.fromkeys(layout),
        "canonical": {},
        "native": {},
        "transform": {
            "volume_axis": "identity XYZC",
            "label_axis": "identity XYZ",
            "label_values": "identity",
            "support": "identity stored packed uint8 little-bit-order",
            "foreground_index": "numpy.flatnonzero(label.reshape(-1,C-order)!=0) cast to uint32",
        },
    }
    for kind, array in arrays.items():
        folder, suffix, extension = layout[kind]
        path = output / folder / f"{case_id}_{suffix}.{extension}"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        array_metadata = {"shape": list(array.shape), "dtype": str(array.dtype)}
        if extension == "b2nd":
            spatial_shape, channel_shape = array.shape[:3], array.shape[3:]
            chunks = tuple(min(storage["chunk_spatial"], n) for n in spatial_shape)
            blocks = tuple(min(storage["block_spatial"], n) for n in spatial_shape)
            chunks, blocks = chunks + channel_shape, blocks + channel_shape
            store = blosc2.empty(
                array.shape,
                dtype=array.dtype,
                urlpath=str(path),
                mode="w",
                chunks=chunks,
                blocks=blocks,
                cparams={
                    "codec": blosc2.Codec[storage["codec"]],
                    "clevel": storage["clevel"],
                    "nthreads": 1,
                },
            )
            # Slice assignment preserves the B2ND block layout in Blosc2 4.1.2.
            chunk_depth = chunks[0]
            slices = [
                slice(start, start + chunk_depth)
                for start in range(0, len(array), chunk_depth)
            ]
            for chunk_slice in slices:
                store[chunk_slice] = array[chunk_slice]
            del store
            store = cast(
                blosc2.NDArray,
                blosc2.open(str(path), mode="r", dparams={"nthreads": 1}),
            )
            matches = (
                store.dtype == array.dtype
                and store.shape == array.shape
                and all(
                    np.array_equal(
                        cast(np.ndarray, store[chunk_slice]), array[chunk_slice]
                    )
                    for chunk_slice in slices
                )
            )
            saved["native"][kind] = {
                **array_metadata,
                "chunks": list(store.chunks),
                "blocks": list(store.blocks),
            }
            del store
        else:
            np.save(path, array, allow_pickle=False)
            decoded = np.load(path, allow_pickle=False)
            matches = decoded.dtype == array.dtype and decoded.shape == array.shape
        if not matches:
            raise ValueError(f"Storage roundtrip changed {case_id}: {kind}")
        saved[kind] = path.relative_to(output).as_posix()
        saved["canonical"][kind] = array_metadata
        match kind:
            case "label":
                values, counts = np.unique(array, return_counts=True)
                saved["canonical"][kind].update(
                    {
                        "values": values.tolist(),
                        "counts": {
                            str(int(value)): int(count)
                            for value, count in zip(values, counts)
                        },
                    }
                )
            case "support":
                saved["canonical"][kind].update(
                    {
                        "encoding": "numpy uint8 packbits, C-order, little bit order",
                        "valid_support_voxels": record["label_support"][
                            "valid_support_voxels"
                        ],
                    }
                )
            case "foreground_index":
                saved["canonical"][kind]["encoding"] = (
                    "C-order flat uint32 indices where canonical label != 0, strictly increasing"
                )
    record["output"] = saved
    record["storage_backend"] = storage["backend"]
    return record


def run(config: dict, selected: list[str] | None = None, dry_run: bool = False) -> dict:
    """
    Build all cases or a selected subset from the frozen inventory.

    Args:
        config (dict): Resolved source, split, processing, and storage settings; workers controls the number of preprocessing
            processes.
        selected (list[str] | None): Case IDs for a partial build; None or an empty list selects all cases.
        dry_run (bool): Validate the source inventory and split lists without preprocessing or writing files.

    Returns:
        dict: Dataset name, selected case count, partial-build flag, and split counts.
    """
    cases, lists = read_inventory(config)
    if selected:
        requested = set(selected)
        if not requested <= {case["case_id"] for case in cases}:
            raise ValueError("Selected case is absent from the frozen inventory")
        cases = [case for case in cases if case["case_id"] in requested]
        lists = {
            role: [name for name in names if name in requested]
            for role, names in lists.items()
        }
    summary = {
        "dataset": DATASET,
        "cases": len(cases),
        "partial": bool(selected),
        "splits": {role: len(names) for role, names in lists.items()},
    }
    if dry_run:
        return summary
    required_version = config["storage"]["blosc2_version"]
    if blosc2.__version__ != required_version:
        raise RuntimeError(f"Storage requires blosc2 {required_version}")
    output, raw = config["output_root"], config["raw_root"]
    if raw.is_relative_to(output) or output.is_relative_to(raw):
        raise ValueError("Raw and output directories must be separate")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output must be absent or empty")
    output.mkdir(parents=True, exist_ok=True)
    workers = config.get("workers", 1)
    records = []
    executor = (
        nullcontext() if workers == 1 else ProcessPoolExecutor(max_workers=workers)
    )
    with executor as pool:
        results = (
            (write_case(case, config) for case in cases)
            if pool is None
            else pool.map(write_case, cases, repeat(config))
        )
        for index, record in enumerate(results, 1):
            records.append(record)
            print(f"[{index}/{len(cases)}] {record['case_id']}", flush=True)
    for role, names in lists.items():
        (output / f"{role}.txt").write_text("".join(f"{name}\n" for name in names))
    manifest = {
        **summary,
        "dataset": {
            "key": "brats2025_gli",
            "name": DATASET,
            "channel_order": [
                CHANNEL_NAMES[token] for token in config["processing"]["channel_order"]
            ],
            "labels": {str(i): label for i, label in enumerate(LABEL_NAMES)},
        },
        "volume_axes": "XYZC",
        "label_axes": "XYZ",
        "processing": config["processing"],
        "storage": config["storage"],
        "cases": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "name_mapping.json").write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "processed_name": row["case_id"],
                        "original_name": row["raw_case_id"],
                        "patient_id": row["patient_id"],
                        "treatment_status": row.get("treatment_status"),
                        "source_role": row["source_role"],
                        "spacing": row["geometry"]["canonical_spacing"],
                        "subset": row["subset"],
                    }
                    for row in records
                ]
            },
            indent=2,
        )
        + "\n"
    )
    return summary


def main() -> None:
    """
    Parse command-line settings and run preprocessing or an inventory check.

    Returns:
        None: Prints the selected case and split counts as JSON.
    """
    parser = argparse.ArgumentParser(
        description=f"Rebuild {DATASET} from official NIfTI"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--case", action="append", help="Build only this case; may be repeated"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate inventory without writing"
    )
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config), args.case, args.dry_run), indent=2))


if __name__ == "__main__":
    main()
