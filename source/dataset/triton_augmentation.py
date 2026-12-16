from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch
import triton
import triton.language as tl

from source.dataset import DEFAULT_AUGMENTATION
from source.dataset.augmentation import MAX_ANGLE, ROTATION_PLANES
from source.dataset.dataset import ExtensiveCrop, TrainingCrop
from source.dataset.extensive_augmentation import augment_extensive

if TYPE_CHECKING:
    # Triton treats these annotations and loop bounds as compile-time constants.
    from builtins import range as static_range

    constexpr = int
else:
    from triton.language import constexpr, static_range


def _rotation_tables(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute the inverse rotation once for every plane and integer angle.

    Args:
        shape (tuple[int, int, int]): Spatial crop dimensions in XYZ order.

    Returns:
        tuple[np.ndarray, np.ndarray]: Cell and label offsets within a slice, and four bilinear weights per pixel.
    """
    if min(shape) < 2:
        raise ValueError("Bilinear interpolation requires at least two voxels per axis")
    strides = (shape[1] * shape[2], shape[2], 1)
    area = max(shape[a] * shape[b] for a, b in ROTATION_PLANES)
    angles = range(-MAX_ANGLE, MAX_ANGLE + 1)
    offsets = np.zeros((len(ROTATION_PLANES), len(angles), 2, area), dtype=np.int32)
    weights = np.zeros((len(ROTATION_PLANES), len(angles), 4, area), dtype=np.float32)

    for plane, (a, b) in enumerate(ROTATION_PLANES):
        height, width = shape[a], shape[b]
        rows, cols = np.indices((height, width), dtype=np.float64)
        center = np.array([height - 1, width - 1]) / 2
        pixels = height * width
        for index, angle in enumerate(angles):
            radians = np.deg2rad(angle)
            cosine, sine = np.cos(radians), np.sin(radians)
            shift = center - np.array([[cosine, sine], [-sine, cosine]]) @ center
            y = cosine * rows + sine * cols + shift[0]
            x = -sine * rows + cosine * cols + shift[1]
            # Use the previous cell with weight one at the last row or column.
            top = np.clip(np.floor(y), 0, height - 2)
            left = np.clip(np.floor(x), 0, width - 2)
            dy, dx = y - top, x - left
            offsets[plane, index, 0, :pixels] = (
                top * strides[a] + left * strides[b]
            ).ravel()
            # Reject outside coordinates before rounding to the nearest label.
            inside = (y >= 0) & (y <= height - 1) & (x >= 0) & (x <= width - 1)
            nearest = np.floor(y + 0.5) * strides[a] + np.floor(x + 0.5) * strides[b]
            offsets[plane, index, 1, :pixels] = np.where(inside, nearest, -1).ravel()
            weights[plane, index, :, :pixels] = np.stack(
                ((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx)
            ).reshape(4, pixels)
    return offsets, weights


@triton.jit
def _augment(
    images,
    labels,
    spatial,
    intensity,
    offsets,
    weights,
    output,
    targets,
    class_map,
    X: constexpr,
    Y: constexpr,
    Z: constexpr,
    CHANNELS: constexpr,
    CLASSES: constexpr,
    AREA: constexpr,
    DEGREES: constexpr,
    BLOCK: constexpr,
):
    voxels: constexpr = X * Y * Z
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    sample = tl.program_id(1)
    valid = position < voxels
    plane = tl.load(spatial + sample * 3)
    angle = tl.load(spatial + sample * 3 + 1)
    flips = tl.load(spatial + sample * 3 + 2)

    # Undo the flips, then locate the pixel and the origin of its rotation slice.
    x = position // (Y * Z)
    y = position // Z % Y
    z = position % Z
    x = tl.where((flips & 1) != 0, X - 1 - x, x)
    y = tl.where((flips & 2) != 0, Y - 1 - y, y)
    z = tl.where((flips & 4) != 0, Z - 1 - z, z)
    if plane == 0:  # XY
        pixel, origin = x * Y + y, z
        row_stride, col_stride = Y * Z, Z
    elif plane == 1:  # YZ
        pixel, origin = y * Z + z, x * Y * Z
        row_stride, col_stride = Z, 1
    else:  # XZ
        pixel, origin = x * Z + z, y * Z
        row_stride, col_stride = Y * Z, 1

    rotation = plane * (2 * DEGREES + 1) + angle + DEGREES
    cell = offsets + rotation * 2 * AREA + pixel
    nearest = tl.load(cell + AREA, valid, -1)
    inside = valid & (nearest >= 0)
    label = tl.load(labels + sample * voxels + origin + nearest, inside, 0)
    tl.store(class_map + sample * voxels + position, label, valid)
    for cls in static_range(CLASSES):
        dest = targets + (sample * CLASSES + cls) * voxels + position
        tl.store(dest, (label == cls).to(tl.float32), valid)

    base = sample * voxels + origin + tl.load(cell, valid, 0)
    weight = weights + rotation * 4 * AREA + pixel
    w00 = tl.load(weight, valid, 0.0)
    w01 = tl.load(weight + AREA, valid, 0.0)
    w10 = tl.load(weight + 2 * AREA, valid, 0.0)
    w11 = tl.load(weight + 3 * AREA, valid, 0.0)
    values = ()
    foreground = tl.full((BLOCK,), False, tl.int1)
    for channel in static_range(CHANNELS):
        src = images + base * CHANNELS + channel
        value = (
            tl.load(src, inside, 0.0) * w00
            + tl.load(src + col_stride * CHANNELS, inside, 0.0) * w01
            + tl.load(src + row_stride * CHANNELS, inside, 0.0) * w10
            + tl.load(src + (row_stride + col_stride) * CHANNELS, inside, 0.0) * w11
        )
        values = values + (value,)
        foreground = foreground | (value != 0.0)

    # A voxel receives intensity shifts if any rotated image channel is nonzero.
    for channel in static_range(CHANNELS):
        factor = intensity + sample * 2 * CHANNELS + channel
        shift = tl.load(factor)
        scale = tl.load(factor + CHANNELS)
        value = tl.where(foreground, values[channel] * scale + shift, 0.0)
        tl.store(
            output + (sample * CHANNELS + channel) * voxels + position, value, valid
        )


Crops = TrainingCrop | list[ExtensiveCrop]
Batch = tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[str, ...]]


class AugmentationPrefetcher:
    """Transfer and augment one batch ahead on a CUDA stream shared across epochs."""

    def __init__(
        self,
        device: torch.device,
        crop_size: tuple[int, int, int],
        num_classes: int,
        augmentation: str = DEFAULT_AUGMENTATION,
    ) -> None:
        """
        Args:
            device (torch.device): Training CUDA device.
            crop_size (tuple[int, int, int]): Spatial patch dimensions in XYZ order.
            num_classes (int): Number of output classes including background.
            augmentation (str): GPU augmentation sequence selected for this run.
        """
        if device.type != "cuda":
            raise ValueError("Training augmentation requires CUDA")
        if augmentation not in ("basic", "extensive"):
            raise ValueError("augmentation must be basic or extensive")
        self.augmentation = augmentation
        self.device = device
        self.crop_size = crop_size
        self.num_classes = num_classes
        self.stream = torch.cuda.Stream(device=device)
        if augmentation == "basic":
            offsets, weights = _rotation_tables(crop_size)
            with torch.cuda.stream(self.stream):
                self.offsets = torch.as_tensor(offsets, device=device)
                self.weights = torch.as_tensor(weights, device=device)

    def _enqueue(self, crops: Iterator[Crops]) -> Batch | None:
        """Queue one batch on the transfer stream and return both label encodings."""
        batch = next(crops, None)
        if batch is None:
            return None
        with torch.cuda.stream(self.stream):
            if self.augmentation == "extensive":
                if not isinstance(batch, list):
                    raise TypeError(
                        "Extensive augmentation needs a list of individual crops"
                    )
                return augment_extensive(
                    batch, self.device, self.crop_size, self.num_classes
                )
            if not isinstance(batch, TrainingCrop):
                raise TypeError("Basic augmentation needs a stacked TrainingCrop")
            return self._basic(batch)

    def _basic(self, batch: TrainingCrop) -> Batch:
        """Fuse the original rotation, flips, intensity transform and target encoding."""
        images, labels, spatial, intensity = (
            tensor.to(self.device, non_blocking=True)
            for tensor in (batch.image, batch.label, batch.spatial, batch.intensity)
        )
        batch_size, x, y, z, channels = images.shape
        if (x, y, z) != self.crop_size or labels.shape != (batch_size, x, y, z):
            raise ValueError("Training crops must match the rotation tables")
        output = images.new_empty((batch_size, channels, x, y, z))
        one_hot = images.new_empty((batch_size, self.num_classes, x, y, z))
        class_map = torch.empty_like(labels, dtype=torch.long)
        block = 256
        grid = (triton.cdiv(x * y * z, block), batch_size)
        _augment[grid](
            images,
            labels,
            spatial,
            intensity,
            self.offsets,
            self.weights,
            output,
            one_hot,
            class_map,
            X=x,
            Y=y,
            Z=z,
            CHANNELS=channels,
            CLASSES=self.num_classes,
            AREA=self.offsets.shape[-1],
            DEGREES=MAX_ANGLE,
            BLOCK=block,
            enable_fp_fusion=True,  # pyright: ignore[reportCallIssue]  Triton compiler option.
        )
        return output, (one_hot, class_map), tuple(batch.name)

    def batches(self, crops: Iterator[Crops]) -> Iterator[Batch]:
        """
        Args:
            crops (Iterator[Crops]): Collated crops for exactly one training epoch.

        Yields:
            Batch: CUDA images, paired one-hot and integer targets, and the original case identifiers.
        """
        consumer = torch.cuda.current_stream(self.device)
        pending = self._enqueue(crops)
        while pending is not None:
            # Wait only for this batch so the next one can overlap model execution.
            consumer.wait_stream(self.stream)
            images, targets, names = pending
            for tensor in (images, *targets):
                tensor.record_stream(consumer)
            pending = self._enqueue(crops)
            yield images, targets, names
