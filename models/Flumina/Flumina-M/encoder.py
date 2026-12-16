from __future__ import annotations

import torch
from torch import nn

from .config import Config
from .projector import Projector
from .tokenizer import Tokenizer
from .transformer import Transformer


class Encoder(nn.Module):
    """CNN pyramid encoder followed by a shared multi-stream Transformer."""

    def __init__(self, config: Config) -> None:
        """
        Args:
            config (Config): model architecture, input channels, and crop dimensions
        """
        super().__init__()
        self.tokenizer = Tokenizer(
            config.in_channels, config.patch_embed_channels, config.use_checkpoint
        )
        self.projectors = Projector(config.embed_dim, config.patch_embed_channels)
        self.vit = Transformer(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating image tensor with shape (B, C_in, D, H, W), matching the configured channels and crop

        Returns:
            torch.Tensor: final residual streams with shape (B, 4, embed_dim, D/8, H/8, W/8)
        """
        pyramid = self.tokenizer(x)
        projected = self.projectors(pyramid)
        return self.vit(projected)
