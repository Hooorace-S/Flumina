from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


__all__ = ["build_model"]


def build_model(
    *,
    variant: str,
    in_channels: int,
    num_classes: int,
    crop_size: int | Sequence[int],
    use_checkpoint: bool = False,
    attention_post_norm: bool = True,
    decoder: str = "default",
) -> nn.Module:
    """
    Construct a Flumina segmentation model for the selected size.

    Args:
        variant (str): size letter, descriptive size name, or Flumina-prefixed name
        in_channels (int): number of input image channels
        num_classes (int): number of output segmentation channels
        crop_size (int | Sequence[int]): crop extent or spatial shape (D, H, W)
        use_checkpoint (bool): recompute tokenizer downsampling stages during backward
        attention_post_norm (bool): apply RMS normalization before the attention output projection
        decoder (str): segmentation decoder, either "default" or "original"

    Returns:
        nn.Module: model mapping (B, in_channels, D, H, W) images to (B, num_classes, D, H, W) logits
    """
    name = (
        variant.strip()
        .lower()
        .replace("-", "")
        .replace("_", "")
        .removeprefix("flumina")
    )
    if name not in ("s", "small", "b", "base", "m", "medium", "l", "large"):
        raise ValueError(f"Unknown Flumina variant {variant!r}; expected S, B, M, or L")

    package = import_module(f".Flumina.Flumina-{name[0].upper()}", __name__)
    return package.build_model(
        in_channels=in_channels,
        num_classes=num_classes,
        crop_size=crop_size,
        use_checkpoint=use_checkpoint,
        attention_post_norm=attention_post_norm,
        decoder=decoder,
    )
