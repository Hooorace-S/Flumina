from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from .config import SpatialShape
from .tokenizer import ConvBlock, LayerNorm
from .triton_resize import resize2x_for_bf16_conv


FeaturePyramid = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class ScaleRestorer(nn.Module):
    """Learned spatial upsampling for one residual stream."""

    def __init__(
        self, in_channels: int, out_channels: int, upsample_factor: int
    ) -> None:
        """
        Args:
            in_channels (int): channel dimension of the input residual stream
            out_channels (int): number of restored feature channels
            upsample_factor (int): transposed-convolution kernel size and stride along each spatial axis
        """
        super().__init__()
        self.projection = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=upsample_factor,
            stride=upsample_factor,
        )
        nn.init.trunc_normal_(self.projection.weight, std=0.02)
        nn.init.zeros_(cast(torch.Tensor, self.projection.bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): residual stream with shape (B, C_in, d, h, w)

        Returns:
            torch.Tensor: restored features with shape (B, C_out, f*d, f*h, f*w), where f is upsample_factor
        """
        return self.projection(x)


class Restorer(nn.Module):
    """Independent restoration of four residual streams to CNN pyramid grids."""

    def __init__(self, embed_dim: int, channels: Sequence[int]) -> None:
        """
        Args:
            embed_dim (int): channel dimension of each input residual stream
            channels (Sequence[int]): four restored channel widths from finest to coarsest scale
        """
        super().__init__()
        self.restorers = nn.ModuleList(
            ScaleRestorer(embed_dim, width, factor)
            for width, factor in zip(channels, (8, 4, 2, 1))
        )

    def forward(self, processed_streams: torch.Tensor) -> FeaturePyramid:
        """
        Args:
            processed_streams (torch.Tensor): final residual streams with shape (B, 4, embed_dim, d, h, w)

        Returns:
            FeaturePyramid: tuple of four restored tensors with shapes (B, C_i, f_i*d, f_i*h, f_i*w),
                channel counts (32, 64, 128, 256), and factors (8, 4, 2, 1)
        """
        return tuple(
            restorer(processed_streams[:, index])
            for index, restorer in enumerate(self.restorers)
        )


class DecoderStage(nn.Module):
    """Upsample coarse features and fuse them with the finer skip."""

    def __init__(
        self, in_channels: int, out_channels: int, *, original: bool = True
    ) -> None:
        """
        Args:
            in_channels (int): number of channels in the coarse input
            out_channels (int): number of channels in the skip and output
            original (bool): use trilinear upsampling and post-fusion refinement
        """
        super().__init__()
        self.use_triton_resize = True
        if original:
            self.channel_reduction = ConvBlock(
                in_channels, out_channels, kernel_size=1, padding=0
            )
            self.refinement = ConvBlock(out_channels, out_channels)
        else:
            # With tuned hyperparameters, this decoder design matched or improved performance
            # with fewer parameters, so we use it as the default decoder.
            projection = nn.ConvTranspose3d(
                in_channels, out_channels, kernel_size=2, stride=2
            )
            nn.init.trunc_normal_(projection.weight, std=0.02)
            nn.init.zeros_(cast(torch.Tensor, projection.bias))
            self.channel_reduction = nn.Sequential(
                projection, LayerNorm(out_channels), nn.GELU()
            )
            self.refinement = None

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): coarse features with shape (B, C_in, d, h, w)
            skip (torch.Tensor): finer restored features, with doubled spatial dimensions for the default decoder

        Returns:
            torch.Tensor: fused features with the same shape as the skip
        """
        if self.refinement is None:
            return self.channel_reduction(x) + skip
        size = cast(SpatialShape, tuple(skip.shape[2:]))
        if self.use_triton_resize:
            x = resize2x_for_bf16_conv(x, size=size)
        else:
            x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
        return self.refinement(self.channel_reduction(x) + skip)


class Decoder(nn.Module):
    """Three additive decoder stages and a full-resolution segmentation head."""

    def __init__(
        self,
        num_classes: int,
        channels: Sequence[int] = (32, 64, 128, 256),
        *,
        decoder: str = "default",
    ) -> None:
        """
        Args:
            num_classes (int): number of output segmentation channels
            channels (Sequence[int]): four restored channel widths from finest to coarsest scale
            decoder (str): segmentation decoder, either "default" or "original"
        """
        super().__init__()
        self.stages = nn.ModuleList(
            DecoderStage(in_channels, out_channels, original=decoder == "original")
            for in_channels, out_channels in pairwise(reversed(channels))
        )
        self.segmentation_head = nn.Conv3d(
            channels[0], num_classes, kernel_size=1, bias=True
        )

    def forward(self, features: FeaturePyramid) -> torch.Tensor:
        """
        Args:
            features (FeaturePyramid): tuple of four restored tensors with shapes (B, C_i, D/2**i, H/2**i, W/2**i),
                where C_i is 32, 64, 128, or 256

        Returns:
            torch.Tensor: raw segmentation logits with shape (B, num_classes, D, H, W)
        """
        finest, fine, coarse, coarsest = features
        decoded = self.stages[0](coarsest, coarse)
        decoded = self.stages[1](decoded, fine)
        decoded = self.stages[2](decoded, finest)
        return self.segmentation_head(decoded)
