from __future__ import annotations

from typing import Any

import torch


def validate_inputs(q: torch.Tensor, dropout_p: float) -> None:
    """
    Validate the shared projection's BF16 inference contract.

    Args:
        q (torch.Tensor): Queries of shape (B, H, N, D), sharing shape, dtype, and device with keys and values.
        dropout_p (float): Dropout probability, which must be zero for inference.

    Raises:
        TypeError: If the projection does not produce BF16 tensors.
        ValueError: If dropout is enabled or the head dimension is outside the supported range.
        RuntimeError: If the projected tensors require gradients in grad mode.
    """
    if dropout_p != 0.0:
        raise ValueError("These inference adapters require dropout_p=0")
    if q.dtype != torch.bfloat16:
        raise TypeError(
            "Attention Q/K/V must be BF16; run the FP32 model under BF16 autocast"
        )
    if not 1 <= q.shape[-1] <= 128:
        raise ValueError(
            "The Flumina comparison supports attention head dimensions 1 through 128"
        )
    if torch.is_grad_enabled() and q.requires_grad:
        raise RuntimeError(
            "The isolated attention adapters require no_grad or inference_mode"
        )


def cuda_environment(device: str | torch.device) -> dict[str, Any]:
    """
    Inspect the CUDA environment and require native BF16 hardware support.

    Args:
        device (str | torch.device): CUDA device used to inspect hardware support.

    Returns:
        dict[str, Any]: Device identifier, GPU name, compute capability, and PyTorch/CUDA versions.
    """
    requested = torch.device(device)
    if requested.type != "cuda":
        raise RuntimeError("The attention benchmark requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the active environment")
    index = torch.cuda.current_device() if requested.index is None else requested.index
    properties = torch.cuda.get_device_properties(index)
    if properties.major < 8:
        raise RuntimeError(
            "The attention benchmark requires native BF16 CUDA support (SM80+)"
        )
    return {
        "device": f"cuda:{index}",
        "gpu_name": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
    }
