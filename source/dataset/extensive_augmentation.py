"""GPU implementation of the nnU-Net v2 training transforms for Flumina.

Adapted from https://github.com/MIC-DKFZ/nnUNet and https://github.com/MIC-DKFZ/batchgeneratorsv2.
GPU execution and prefetching reference https://github.com/Xiangyu-Research/nnunet-gpu-aug.
See THIRD_PARTY.md for revisions, attribution and the Apache-2.0 license.
"""

import random

import numpy as np
import torch
import torch.nn.functional as F

from source.dataset.augmentation import PADDING_LABEL, use_dummy_2d
from source.dataset.dataset import ExtensiveCrop


def _resample_labels(
    label: torch.Tensor, grid: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """
    Interpolate class indicators, resolving tied maxima with the nearest neighbor.

    Args:
        label (torch.Tensor): Float label map with batch and channel axes. Padding is -1.
        grid (torch.Tensor): Shared image and segmentation grid in grid_sample order.
        num_classes (int): Number of segmentation classes including background.

    Returns:
        torch.Tensor: Integer labels with padding mapped to background.
    """
    nearest = F.grid_sample(label + 1, grid, mode="nearest", align_corners=False) - 1
    # Match batchgeneratorsv2's float16 scores. The padding indicator is one outside the input.
    valid = (label >= 0).float().mul_(1000)
    best = (1000 - F.grid_sample(valid, grid, align_corners=False)).half()
    winner = torch.full_like(best, -1, dtype=torch.long)
    for cls in range(num_classes):
        indicator = (label == cls).float().mul_(1000)
        score = F.grid_sample(indicator, grid, align_corners=False).half()
        better = (score > best) | ((score == best) & (nearest == cls))
        winner = torch.where(better, cls, winner)
        best = torch.maximum(best, score)
    return winner.clamp_min_(0)


def _spatial(
    image: torch.Tensor,
    label: torch.Tensor,
    affine: np.ndarray,
    crop: tuple[int, int, int],
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        image (torch.Tensor): CUDA image in CXYZ order with context around the sampled center.
        label (torch.Tensor): Aligned XYZ map with -1 outside the original volume.
        affine (np.ndarray): Centered output-to-input transform in voxel units.
        crop (tuple[int, int, int]): Final patch size.
        num_classes (int): Number of classes including background.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Resampled CXYZ image and XYZ integer map.
    """
    # In dummy 2D mode every slice is a channel, so no interpolation crosses slices.
    dim = len(affine)
    source = label.shape[-dim:]
    target = crop[-dim:]
    image = image.reshape(1, -1, *source)
    label = label.reshape(1, -1, *source)

    # Keep voxel coordinates in float32. A TF32 matrix product can move a label boundary.
    axes = [
        torch.arange(n, device=image.device, dtype=torch.float32) - (n - 1) / 2
        for n in target
    ]
    coordinates = torch.meshgrid(*axes, indexing="ij")
    transformed = []
    for row in affine:
        position = coordinates[0] * float(row[0])
        for axis in range(1, dim):
            position.add_(coordinates[axis], alpha=float(row[axis]))
        transformed.append(position)
    # Divide by a tensor to avoid rounding a scalar reciprocal at class boundaries.
    # grid_sample expects the last spatial axis first.
    grid = torch.stack(transformed[::-1], dim=-1).unsqueeze(0)
    half_size = torch.from_numpy(np.array(source[::-1], dtype=np.float32) / 2)
    grid.div_(half_size.to(image.device, non_blocking=True))
    image = F.grid_sample(image, grid, align_corners=False)
    classes = _resample_labels(label, grid, num_classes)
    return image.reshape(-1, *crop), classes.reshape(crop)


def _blur(channel: torch.Tensor, rng: random.Random) -> None:
    """Apply separable Gaussian blur with an independent sigma per axis to one XYZ channel."""
    data = channel[None, None]
    for axis in range(3):
        sigma = rng.uniform(0.5, 1.0)
        # Nearest odd kernel length to 6 * sigma + 0.5, matching batchgeneratorsv2.
        radius = int((6 * sigma + 0.5) / 2)
        coords = torch.arange(-radius, radius + 1, device=channel.device)
        kernel = torch.exp(-0.5 * (coords / sigma).square())
        shape = [1, 1, 1]
        shape[axis] = -1
        padding = [0] * 6
        offset = 2 * (2 - axis)
        padding[offset] = padding[offset + 1] = radius
        data = F.conv3d(
            F.pad(data, padding, mode="reflect"),
            (kernel / kernel.sum()).view(1, 1, *shape),
        )
    channel.copy_(data[0, 0])


def _gamma(image: torch.Tensor, rng: random.Random, *, invert: bool) -> None:
    """Apply per-channel gamma, retaining each channel's mean and sample standard deviation."""
    if invert:
        image.neg_()
    for channel in image:
        gamma = rng.uniform(0.7, 1.0) if rng.random() < 0.5 else rng.uniform(1.0, 1.5)
        std, mean = torch.std_mean(channel)
        low, high = torch.aminmax(channel)
        span = high - low
        channel.sub_(low).div_(span.clamp_min(1e-7)).pow_(gamma).mul_(span).add_(low)
        new_std, new_mean = torch.std_mean(channel)
        channel.sub_(new_mean).mul_(std / new_std.clamp_min(1e-7)).add_(mean)
    if invert:
        image.neg_()


def _intensity(image: torch.Tensor, rng: random.Random, *, dummy_2d: bool) -> None:
    """Apply nnU-Net's ordered intensity and low-resolution transforms in place on one CXYZ crop."""
    if rng.random() < 0.1:
        # Share the noise scale across modalities without consuming the model's CUDA RNG.
        generator = torch.Generator(device=image.device).manual_seed(
            rng.getrandbits(63)
        )
        noise = torch.empty_like(image).normal_(
            std=rng.uniform(0, 0.1), generator=generator
        )
        image.add_(noise)
    if rng.random() < 0.2:
        for channel in image:
            if rng.random() < 0.5:
                _blur(channel, rng)
    if rng.random() < 0.15:
        for channel in image:
            channel.mul_(rng.uniform(0.75, 1.25))
    if rng.random() < 0.15:
        for channel in image:
            low, high = torch.aminmax(channel)
            mean = channel.mean()
            channel.sub_(mean).mul_(rng.uniform(0.75, 1.25)).add_(mean).clamp_(
                low, high
            )
    if rng.random() < 0.25:
        for channel in image:
            if rng.random() < 0.5:
                scale = rng.uniform(0.5, 1.0)
                size = [max(1, round(n * scale)) for n in channel.shape]
                if dummy_2d:
                    size[0] = channel.shape[0]
                small = F.interpolate(channel[None, None], size, mode="nearest-exact")
                restored = F.interpolate(
                    small, channel.shape, mode="trilinear", align_corners=False
                )
                channel.copy_(restored[0, 0])
    if rng.random() < 0.1:
        _gamma(image, rng, invert=True)
    if rng.random() < 0.3:
        _gamma(image, rng, invert=False)


def augment_extensive(
    batch: list[ExtensiveCrop],
    device: torch.device,
    crop: tuple[int, int, int],
    num_classes: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[str, ...]]:
    """
    Args:
        batch (list[ExtensiveCrop]): Independently sampled patches with variable amounts of context.
        device (torch.device): CUDA device of the active prefetch stream.
        crop (tuple[int, int, int]): Model input shape in XYZ order.
        num_classes (int): Number of classes including background.

    Returns:
        tuple: BCXYZ images, both Dice and cross-entropy targets, and case identifiers in sampling order.
    """
    if device.type != "cuda":
        raise ValueError("Extensive augmentation requires CUDA")
    channels = batch[0].image.shape[-1]
    images = torch.empty(
        (len(batch), channels, *crop), device=device, dtype=torch.float32
    )
    labels = torch.empty((len(batch), *crop), device=device, dtype=torch.long)
    for index, sample in enumerate(batch):
        image = sample.image.to(device, non_blocking=True).movedim(-1, 0)
        label = sample.label.to(device, non_blocking=True)
        if sample.affine is not None:
            label = label.float().masked_fill_(label == PADDING_LABEL, -1)
            image, label = _spatial(image, label, sample.affine, crop, num_classes)

        rng = random.Random(sample.seed)
        _intensity(image, rng, dummy_2d=use_dummy_2d(crop))
        axes = [axis for axis in range(3) if rng.random() < 0.5]
        if axes:
            image = image.flip([axis + 1 for axis in axes])
            label = label.flip(axes)
        images[index] = image
        labels[index] = label

    one_hot = images.new_zeros((len(batch), num_classes, *crop))
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    return images, (one_hot, labels), tuple(sample.name for sample in batch)
