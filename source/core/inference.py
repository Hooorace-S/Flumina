from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
from itertools import product

import torch
import torch.nn.functional as F
from torch import nn


@lru_cache(maxsize=32)
def _cpu_gaussian_importance(crop: tuple[int, int, int]) -> torch.Tensor:
    """
    Build cached Gaussian weights for overlapping windows.

    Args:
        crop (tuple[int, int, int]): Window dimensions in (D, H, W) order.

    Returns:
        torch.Tensor: Positive float32 CPU weights shaped (1, 1, D, H, W), normalized to a maximum of one.
    """
    axes = []
    for size in crop:
        coordinates = torch.arange(size, dtype=torch.float32)
        center = (size - 1) / 2.0
        sigma = size * 0.125
        axes.append(torch.exp(-0.5 * ((coordinates - center) / sigma) ** 2))
    importance = (
        axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    )
    return (importance / importance.max()).clamp_min(1e-7)[None, None]


def sliding_window_inference(
    model: nn.Module,
    inputs: torch.Tensor,
    num_classes: int,
    crop_size: tuple[int, int, int],
    overlap: float = 0.5,
    *,
    return_logits: bool = False,
) -> torch.Tensor:
    """
    Blend overlapping 3D windows in float32 and restore the model mode.

    Args:
        model (nn.Module): Maps (B, C, d, h, w) windows to (B, K, d, h, w) logits.
        inputs (torch.Tensor): Floating volume batch shaped (B, C, D, H, W).
        num_classes (int): Number of output classes K, including background.
        crop_size (tuple[int, int, int]): Validated window sizes (d, h, w).
        overlap (float): Adjacent window overlap fraction in [0, 1).
        return_logits (bool): Return blended logits instead of class indices.

    Returns:
        torch.Tensor: Float32 logits (B, K, D, H, W) when return_logits is True; otherwise int64 labels (B, D, H, W), on the
            input device.

    Raises:
        ValueError: If the model output shape differs from the requested class and window dimensions.
        FloatingPointError: If the model returns non-finite logits.
    """

    original = inputs.shape[2:]
    padding = tuple(
        max(window - actual, 0) for window, actual in zip(crop_size, original)
    )
    # F.pad uses W, H, D order; pad only the high ends for later cropping.
    if any(padding):
        inputs = F.pad(inputs, (0, padding[2], 0, padding[1], 0, padding[0]))
    spatial = inputs.shape[2:]
    starts = []
    for size, window in zip(spatial, crop_size):
        stride = max(1, int(window * (1.0 - overlap)))
        final = size - window
        # Padding guarantees a start at zero. Include the far edge when the stride misses it.
        axis_starts = list(range(0, final + 1, stride))
        if axis_starts[-1] != final:
            axis_starts.append(final)
        starts.append(axis_starts)

    batch = inputs.shape[0]
    prediction = torch.zeros(
        (batch, num_classes, *spatial), device=inputs.device, dtype=torch.float32
    )
    normalization = torch.zeros(
        (1, 1, *spatial), device=inputs.device, dtype=torch.float32
    )
    weight = _cpu_gaussian_importance(crop_size).to(inputs.device)

    was_training = model.training
    use_cuda_bf16 = inputs.device.type == "cuda" and torch.cuda.is_bf16_supported()
    crop_d, crop_h, crop_w = crop_size
    expected = (batch, num_classes, *crop_size)
    model.eval()
    try:
        with torch.inference_mode():
            for d, h, w in product(*starts):
                window_index = (
                    slice(None),
                    slice(None),
                    slice(d, d + crop_d),
                    slice(h, h + crop_h),
                    slice(w, w + crop_w),
                )
                window = inputs[window_index]
                with (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_cuda_bf16
                    else nullcontext()
                ):
                    logits = model(window)
                if tuple(logits.shape) != expected:
                    raise ValueError(
                        f"Model must return main logits shaped {expected}, got {tuple(logits.shape)}"
                    )
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(
                        "Model returned non-finite inference logits"
                    )
                prediction[window_index] += logits.float() * weight
                normalization[window_index] += weight
                del logits, window
        # Normalize in place to avoid a second full-volume logit allocation.
        prediction.div_(normalization)
        del normalization, weight
        depth, height, width = original
        prediction = prediction[:, :, :depth, :height, :width]
        return prediction if return_logits else prediction.argmax(dim=1)
    finally:
        model.train(was_training)


__all__ = ["sliding_window_inference"]
