from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .config import Config
from .decoder import Decoder, Restorer
from .encoder import Encoder


class Flumina(nn.Module):
    """3D segmentation model with four persistent residual streams."""

    def __init__(self, config: Config) -> None:
        """
        Args:
            config (Config): model architecture, crop, and segmentation settings
        """
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        channels = (32, 64, 128, 256)
        self.decoder = nn.Sequential()
        self.decoder.restorer = Restorer(config.embed_dim, channels)
        self.decoder.decoder = Decoder(
            config.num_segmentation_classes, channels, decoder=config.decoder
        )
        for module in self.decoder.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating image tensor with shape (B, C_in, D, H, W), matching the configured channels and crop

        Returns:
            torch.Tensor: raw segmentation logits with shape (B, num_classes, D, H, W)
        """
        return self.decoder(self.encoder(x))


def build_model(
    in_channels: int,
    num_classes: int,
    *,
    crop_size: int | Sequence[int] = (96, 96, 96),
    use_checkpoint: bool = False,
    attention_post_norm: bool = True,
    decoder: str = "default",
) -> Flumina:
    """
    Construct Flumina-B for the input channels and crop.

    Args:
        in_channels (int): number of input image channels
        num_classes (int): number of output segmentation channels
        crop_size (int | Sequence[int]): crop extent or spatial shape (D, H, W)
        use_checkpoint (bool): recompute tokenizer downsampling stages during backward
        attention_post_norm (bool): apply RMS normalization before the attention output projection
        decoder (str): segmentation decoder, either "default" or "original"

    Returns:
        Flumina: model mapping images of shape (B, C_in, D, H, W) to raw logits of shape (B, num_classes, D, H, W)
    """
    if any(
        type(channels) is not int or channels < 1
        for channels in (in_channels, num_classes)
    ):
        raise ValueError("in_channels and num_classes must be positive integers")
    shape = (crop_size,) * 3 if isinstance(crop_size, int) else tuple(crop_size)
    if len(shape) != 3 or any(
        type(size) is not int or size < 16 or size % 8 for size in shape
    ):
        raise ValueError(
            f"crop_size must have three integer dimensions of at least 16, each divisible by 8, got {shape}"
        )
    config = Config(
        in_channels=in_channels,
        num_segmentation_classes=num_classes,
        crop_shape=shape,
        use_checkpoint=use_checkpoint,
        attention_post_norm=attention_post_norm,
        decoder=decoder,
    )
    return Flumina(config)
