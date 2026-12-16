from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import cast

import torch
from torch import nn

from .config import Config
from .decoder import Decoder, DecoderStage, Restorer
from .encoder import Encoder


class Flumina(nn.Module):
    """3D segmentation model with four persistent residual streams."""

    def __init__(self, config: Config, *, decoder_backend: str = "triton") -> None:
        """
        Args:
            config (Config): model architecture, crop, and segmentation settings
            decoder_backend (str): interpolation implementation for the original decoder, either "triton" or "torch"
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
        self.set_decoder_backend(decoder_backend)

    def set_decoder_backend(self, backend: str) -> Flumina:
        """
        Select the original decoder's interpolation implementation before torch.compile.

        Use a fresh compiled model after changing the selection.

        Args:
            backend (str): "triton" enables the guarded resize, and "torch" uses PyTorch interpolation

        Returns:
            Flumina: this model with the selected interpolation backend
        """
        if backend not in ("torch", "triton"):
            raise ValueError("decoder_backend must be 'torch' or 'triton'")
        for stage in cast(Iterable[DecoderStage], self.decoder[-1].stages):
            stage.use_triton_resize = backend == "triton"
        self.decoder_backend = backend
        return self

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
    decoder_backend: str = "triton",
) -> Flumina:
    """
    Construct Flumina-S for the input channels and crop.

    Args:
        in_channels (int): number of input image channels
        num_classes (int): number of output segmentation channels
        crop_size (int | Sequence[int]): crop extent or spatial shape (D, H, W)
        use_checkpoint (bool): recomputation setting recorded for training
        attention_post_norm (bool): apply RMS normalization before the attention output projection
        decoder (str): segmentation decoder, either "default" or "original"
        decoder_backend (str): interpolation implementation for the original decoder, either "triton" or "torch"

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
    return Flumina(config, decoder_backend=decoder_backend)
