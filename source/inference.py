from collections.abc import Callable

import torch

_FLIP_AXES = ((2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4))
_SLAB_BYTES = 64 * 1024 * 1024


def inference_with_augmentation(
    inputs: torch.Tensor,
    predictor: Callable[[torch.Tensor], torch.Tensor],
    inference_augument: bool = True,
) -> torch.Tensor:
    """
    Average aligned logits over all eight spatial flip combinations.

    Args:
        inputs (torch.Tensor): Volume batch shaped (B, C, D, H, W).
        predictor (Callable[[torch.Tensor], torch.Tensor]): Returns same-grid floating logits shaped (B, K, D, H, W).
        inference_augument (bool): Enable flip averaging; False calls the predictor once and returns its output unchanged.

    Returns:
        torch.Tensor: Logits shaped (B, K, D, H, W). Flip averaging promotes float16/bfloat16 logits to float32 and preserves
            other floating dtypes.
    """
    total = predictor(inputs)
    if not inference_augument:
        return total
    dtype = (
        torch.float32 if total.dtype in (torch.float16, torch.bfloat16) else total.dtype
    )
    total = total.to(dtype=dtype, copy=True)
    for axes in _FLIP_AXES:
        total.add_(predictor(inputs.flip(axes)).flip(axes))
    return total.div_(8)


@torch.inference_mode()
def predict_tta_labels_in_slabs(
    inputs: torch.Tensor,
    predictor: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """
    Average eight views in float32 on the CPU, keeping one full logit volume on the GPU.

    Args:
        inputs (torch.Tensor): Volume batch shaped (B, C, D, H, W).
        predictor (Callable[[torch.Tensor], torch.Tensor]): Returns same-grid logits shaped (B, K, D, H, W).

    Returns:
        torch.Tensor: Int64 CPU labels shaped (B, D, H, W).
    """
    total = predictor(inputs).to(device="cpu", dtype=torch.float32, copy=True)
    batch, _, depth, height, width = total.shape
    step = max(1, _SLAB_BYTES // total[:, :, 0].nbytes)
    slabs = [slice(i, min(i + step, depth)) for i in range(0, depth, step)]

    for axes in _FLIP_AXES:
        logits = predictor(inputs.flip(axes))
        for slab in slabs:
            # A depth flip reverses both the slab positions and the slices within each slab.
            source = slice(depth - slab.stop, depth - slab.start) if 2 in axes else slab
            total[:, :, slab].add_(logits[:, :, source].flip(axes).cpu())
        del logits

    labels = torch.empty((batch, depth, height, width), dtype=torch.int64, device="cpu")
    for slab in slabs:
        torch.argmax(total[:, :, slab].div_(8), dim=1, out=labels[:, slab])
    return labels


__all__ = ["inference_with_augmentation", "predict_tta_labels_in_slabs"]
