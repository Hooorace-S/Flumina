from __future__ import annotations

from importlib import metadata as package_metadata
from typing import Any

import torch


def package_version(name: str) -> str | None:
    """
    Read the installed version of an optional distribution.

    Args:
        name (str): Distribution name recognized by importlib.metadata.

    Returns:
        str | None: Installed version, or None when the distribution is absent.
    """
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return None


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


def validate_output(output: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """
    Verify that an attention kernel preserves the required output contract.

    Args:
        output (torch.Tensor): Kernel output to validate.
        query (torch.Tensor): Reference query defining the output shape and device.

    Returns:
        torch.Tensor: The original output tensor after validation.
    """
    if not isinstance(output, torch.Tensor):
        raise TypeError("Attention kernel did not return a Tensor")
    if output.shape != query.shape or output.device != query.device:
        raise RuntimeError(
            "Attention kernel changed the requested output shape or device"
        )
    if output.dtype != torch.bfloat16:
        raise RuntimeError(
            "Attention kernel must return BF16 without a precision conversion"
        )
    return output


def cuda_environment(device: str | torch.device) -> dict[str, Any]:
    """
    Inspect the CUDA environment for the requested device.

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
    return {
        "device": f"cuda:{index}",
        "gpu_name": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
    }
