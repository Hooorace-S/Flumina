from __future__ import annotations

import math
import os
import random
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import blosc2
import numpy as np
from numpy.lib.format import open_memmap


@dataclass(frozen=True, slots=True)
class CaseFiles:
    """
    Validated files for one labeled, channel-last B2ND case.

    Args:
        name (str): Processed case identifier.
        volume (Path): Float32 image file.
        label (Path): Aligned uint8 categorical label file.
        foreground (Path): Flat uint32 foreground-index file used during training.
        shape (tuple[int, int, int]): Spatial extents in stored order.
    """

    name: str
    volume: Path
    label: Path
    foreground: Path
    shape: tuple[int, int, int]


def _open_array(path: Path) -> blosc2.NDArray:
    """
    Args:
        path (Path): Local B2ND array file.

    Returns:
        blosc2.NDArray: Read-only memory-mapped array using one decompression thread.
    """
    # Blosc2 4.1.2 accepts a string mmap_mode although its annotation types every extra keyword as a dict.
    return cast(Callable[..., blosc2.NDArray], blosc2.open)(
        path, mode="r", mmap_mode="r", dparams={"nthreads": 1}
    )


def _check_foreground(path: Path, voxel_count: int) -> None:
    """
    Check that a sidecar holds strictly increasing, in-bounds C-order offsets.

    Args:
        path (Path): Foreground-index NPY file. A zero-length array represents an empty foreground.
        voxel_count (int): Number of voxels in the associated label map.
    """
    if voxel_count > np.iinfo(np.uint32).max:
        raise ValueError(f"Case exceeds the uint32 foreground-index format: {path}")
    indices = open_memmap(path, mode="r")
    try:
        if indices.ndim != 1 or indices.dtype != np.uint32:
            raise ValueError(
                f"Expected a one-dimensional uint32 foreground index: {path}"
            )
        previous = -1
        for start in range(0, indices.size, 1_000_000):
            stop = start + 1_000_000
            block = indices[start:stop]
            if block[0] <= previous or np.any(block[1:] <= block[:-1]):
                raise ValueError(
                    f"Foreground indices must be strictly increasing: {path}"
                )
            previous = int(block[-1])
        if previous >= voxel_count:
            raise ValueError(f"Foreground index exceeds the label shape: {path}")
    finally:
        getattr(indices, "_mmap").close()


def validated_cases(
    root: Path,
    names: Sequence[str],
    *,
    in_channels: int,
    num_classes: int,
    training: bool,
) -> tuple[CaseFiles, ...]:
    """
    Check the stored geometry and label vocabulary before sampling any case.

    Args:
        root (Path): Processed dataset directory, which may be a symlink.
        names (Sequence[str]): Validated case identifiers in iteration order.
        in_channels (int): Expected trailing image channel count.
        num_classes (int): Number of segmentation classes including background.
        training (bool): Require the foreground sidecars used by patch sampling.

    Returns:
        tuple[CaseFiles, ...]: Files and spatial extents for each selected case.
    """
    root = root.resolve()
    directories = ("vol", "seg", "sampling") if training else ("vol", "seg")
    for directory in directories:
        if (root / directory).is_symlink():
            raise ValueError(
                f"Case files must not use child symlinks: {root / directory}"
            )
    cases = []
    for name in names:
        volume_path = root / "vol" / f"{name}_vol.b2nd"
        label_path = root / "seg" / f"{name}_seg.b2nd"
        index_path = root / "sampling" / f"{name}_foreground.npy"
        required = (
            (volume_path, label_path, index_path)
            if training
            else (volume_path, label_path)
        )
        for path in required:
            if path.is_symlink():
                raise ValueError(f"Case files must not use child symlinks: {path}")
            if not path.resolve().is_relative_to(root) or not path.is_file():
                raise FileNotFoundError(
                    f"Missing case file or path outside the dataset: {path}"
                )

        volume = _open_array(volume_path)
        labels = _open_array(label_path)
        if (
            len(volume.shape) != 4
            or volume.shape[-1] != in_channels
            or volume.dtype != np.float32
        ):
            raise ValueError(
                f"{volume_path}: expected a float32 channel-last image with {in_channels} channels"
            )
        if (
            labels.shape != volume.shape[:3]
            or labels.dtype != np.uint8
            or min(labels.shape) <= 0
        ):
            raise ValueError(
                f"{label_path}: expected a positive-size uint8 map aligned with the image"
            )
        shape = cast(tuple[int, int, int], labels.shape)
        for start in range(0, shape[0], 32):
            stop = min(start + 32, shape[0])
            if np.any(np.asarray(labels[start:stop, :, :]) >= num_classes):
                raise ValueError(f"{label_path}: labels must lie in [0, {num_classes})")
        if training:
            _check_foreground(index_path, math.prod(shape))
        cases.append(CaseFiles(name, volume_path, label_path, index_path, shape))
    return tuple(cases)


def _foreground_start(
    indices: np.ndarray,
    labels: blosc2.NDArray,
    shape: tuple[int, int, int],
    crop: tuple[int, int, int],
) -> tuple[int, ...]:
    """
    Args:
        indices (np.ndarray): Nonempty C-order offsets of foreground voxels.
        labels (blosc2.NDArray): Stored uint8 label map.
        shape (tuple[int, int, int]): Stored spatial extents.
        crop (tuple[int, int, int]): Requested patch extents.

    Returns:
        tuple[int, ...]: Source origin of a patch centered on a uniformly sampled foreground voxel and clamped to the case.
    """
    flat = int(indices[random.randrange(indices.size)])
    center = tuple(int(axis) for axis in np.unravel_index(flat, shape))
    if np.asarray(labels[center]).item() == 0:
        raise ValueError("Foreground-index sidecar contains a background coordinate")
    return tuple(
        min(max(0, point - size // 2), max(0, extent - size))
        for point, extent, size in zip(center, shape, crop)
    )


def _background_start(
    labels: blosc2.NDArray,
    shape: tuple[int, int, int],
    crop: tuple[int, int, int],
) -> tuple[int, ...] | None:
    """
    Args:
        labels (blosc2.NDArray): Stored uint8 label map.
        shape (tuple[int, int, int]): Stored spatial extents.
        crop (tuple[int, int, int]): Requested patch extents.

    Returns:
        tuple[int, ...] | None: Uniform background crop origin, or None when all eligible centers are foreground.
    """
    counts = tuple(max(0, actual - size) + 1 for actual, size in zip(shape, crop))
    lower = tuple(
        size // 2 - max(0, size - actual) // 2 for actual, size in zip(shape, crop)
    )
    for _ in range(512):
        start = tuple(random.randrange(count) for count in counts)
        center = tuple(offset + low for offset, low in zip(start, lower))
        # Centered padding can put the center outside a singleton source axis for an even crop.
        if (
            any(point >= extent for point, extent in zip(center, shape))
            or np.asarray(labels[center]).item() == 0
        ):
            return start

    # After a rejected draw the whole center box lies inside the source. Sample its background uniformly, one plane at a time.
    y = slice(lower[1], lower[1] + counts[1])
    z = slice(lower[2], lower[2] + counts[2])
    selected = None
    seen = 0
    for x in range(counts[0]):
        plane = np.asarray(labels[lower[0] + x, y, z]) == 0
        count = int(plane.sum())
        if count:
            if random.randrange(seen + count) < count:
                local = int(np.flatnonzero(plane)[random.randrange(count)])
                selected = (x, *divmod(local, counts[2]))
            seen += count
    return selected


class CaseReader:
    """Reuse up to 32 compressed-array handles and 32 foreground mappings per worker."""

    def __init__(self) -> None:
        """Start with empty caches owned by this process."""
        self._pid = os.getpid()
        self._arrays: OrderedDict[Path, blosc2.NDArray] = OrderedDict()
        self._indices: OrderedDict[Path, np.memmap] = OrderedDict()

    def close(self) -> None:
        """Release the worker's B2ND handles and foreground-index mappings."""
        self._arrays.clear()
        self._indices.clear()

    def __reduce__(self) -> tuple[type[CaseReader], tuple[()]]:
        """
        Returns:
            tuple[type[CaseReader], tuple[()]]: Constructor and empty arguments for a fresh reader in a spawned worker.
        """
        return type(self), ()

    def _stores(self, case: CaseFiles) -> tuple[blosc2.NDArray, blosc2.NDArray]:
        """
        Args:
            case (CaseFiles): Validated image and label files.

        Returns:
            tuple[blosc2.NDArray, blosc2.NDArray]: Read-only image and label handles in this process.
        """
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._pid = pid
        for path in (case.volume, case.label):
            if path in self._arrays:
                self._arrays.move_to_end(path)
            else:
                self._arrays[path] = _open_array(path)
                if len(self._arrays) > 32:
                    self._arrays.popitem(last=False)
        return self._arrays[case.volume], self._arrays[case.label]

    def read_volume(self, case: CaseFiles) -> tuple[np.ndarray, np.ndarray]:
        """
        Args:
            case (CaseFiles): Validated labeled evaluation case.

        Returns:
            tuple[np.ndarray, np.ndarray]: Native-shape float32 image (X, Y, Z, C) and uint8 label map (X, Y, Z).
        """
        volume, labels = self._stores(case)
        return np.asarray(volume[:, :, :, :]), np.asarray(labels[:, :, :])

    def read_patch(
        self,
        case: CaseFiles,
        crop: tuple[int, int, int],
        *,
        margin: tuple[int, int, int] = (0, 0, 0),
        label_padding: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Args:
            case (CaseFiles): Validated training case and foreground sidecar.
            crop (tuple[int, int, int]): Requested spatial extents, in stored order.
            margin (tuple[int, int, int]): Extra voxels on both sides of the sampled patch for affine resampling.
            label_padding (int): Label for voxels outside the scan.

        Returns:
            tuple[np.ndarray, np.ndarray]: Aligned channel-last image and label patches, including any requested context.
        """
        volume, labels = self._stores(case)
        path = case.foreground
        if path in self._indices:
            self._indices.move_to_end(path)
        else:
            self._indices[path] = open_memmap(path, mode="r")
            if len(self._indices) > 32:
                self._indices.popitem(last=False)
        indices = self._indices[path]
        if random.random() < 0.5 and indices.size:
            start = _foreground_start(indices, labels, case.shape, crop)
        else:
            start = _background_start(labels, case.shape, crop)
            if start is None:
                if not indices.size:
                    raise ValueError(
                        f"Empty foreground index disagrees with the labels: {path}"
                    )
                start = _foreground_start(indices, labels, case.shape, crop)
        # Extend only after sampling. Small scans keep the same centered padding as the final crop.
        region = []
        padding = []
        for origin, size, actual, extra in zip(start, crop, case.shape, margin):
            low = origin - max(0, size - actual) // 2 - extra
            high = low + size + 2 * extra
            region.append(slice(max(0, low), min(actual, high)))
            padding.append((max(0, -low), max(0, high - actual)))
        patch = np.asarray(volume[(*region, slice(None))])
        target = np.asarray(labels[tuple(region)])
        if any(before or after for before, after in padding):
            patch = np.pad(patch, (*padding, (0, 0)))
            target = np.pad(target, padding, constant_values=label_padding)
        return patch, target
