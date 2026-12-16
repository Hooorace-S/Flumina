from __future__ import annotations

from dataclasses import dataclass


SpatialShape = tuple[int, int, int]
ChannelShape = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class Config:
    """
    Immutable model and crop settings for Flumina-L.

    Args:
        in_channels (int): number of input image channels
        num_segmentation_classes (int): number of output segmentation channels
        crop_shape (SpatialShape): crop dimensions (D, H, W), each divisible by 8 and at least 16
        patch_embed_channels (ChannelShape): four CNN channel dimensions from finest to coarsest scale
        use_learned_pos_embed (bool): add learned spatial position embeddings
        use_rotary_pos_embed (bool): apply axial rotary embeddings to spatial queries and keys
        rope_base (float): geometric frequency base for rotary embeddings
        drop_path_rate (float): maximum stochastic depth probability across the Transformer blocks
        mlp_dropout (float): dropout probability in the feed-forward branch
        attn_dropout (float): dropout probability for attention weights
        proj_dropout (float): dropout probability after the attention output projection
        layer_scale_init_value (float | None): initial value for both branch scales; None disables layer scaling
        hc_lowrank (int): bottleneck dimension of the dynamic read gates
        hc_rms_norm_eps (float): stability constant for grouped read-gate normalization
        attention_post_norm (bool): apply RMS normalization before the attention output projection
        use_checkpoint (bool): recompute tokenizer downsampling stages during backward
        embed_dim (int): channel dimension of each residual stream
        depth (int): number of Transformer blocks
        num_heads (int): number of attention heads
        num_residual_streams (int): number of persistent residual streams
        decoder (str): segmentation decoder, either "default" or "original"
    """

    in_channels: int = 4
    num_segmentation_classes: int = 4
    crop_shape: SpatialShape = (96, 96, 96)
    patch_embed_channels: ChannelShape = (32, 64, 128, 256)
    use_learned_pos_embed: bool = True
    use_rotary_pos_embed: bool = True
    rope_base: float = 10000.0
    drop_path_rate: float = 0.2
    mlp_dropout: float = 0.0
    attn_dropout: float = 0.0
    proj_dropout: float = 0.0
    layer_scale_init_value: float | None = 0.1
    hc_lowrank: int = 108
    hc_rms_norm_eps: float = 1e-6
    attention_post_norm: bool = True
    use_checkpoint: bool = False
    embed_dim: int = 864
    depth: int = 16
    num_heads: int = 12
    num_residual_streams: int = 4
    decoder: str = "default"

    @property
    def tokens_spatial_shape(self) -> SpatialShape:
        """
        Returns:
            SpatialShape: shared token grid dimensions (D/8, H/8, W/8) for this crop
        """
        depth, height, width = self.crop_shape
        return depth // 8, height // 8, width // 8
