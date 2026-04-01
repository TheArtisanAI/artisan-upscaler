"""Artisan Upscaler model configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DATConfig:
    """DAT model architecture config."""
    img_size: int = 64
    in_chans: int = 3
    embed_dim: int = 512
    split_size: list[int] = field(default_factory=lambda: [8, 32])
    depth: list[int] = field(default_factory=lambda: [3, 3, 3, 3, 3, 3, 3, 3])
    num_heads: list[int] = field(default_factory=lambda: [8, 8, 8, 8, 8, 8, 8, 8])
    expansion_factor: float = 4.0
    qkv_bias: bool = True
    drop_path_rate: float = 0.1
    upscale: int = 4
    img_range: float = 1.0
    upsampler: str = "pixelshuffle"
    resi_connection: str = "1conv"

    attn_type: str = "swin"
    natten_kernel: int = 15
    natten_dilation: list[int] = field(default_factory=lambda: [1, 3])

    use_chk: bool = False

    multiscale: bool = False
    ms_enc_groups: int = 3
    ms_dec_groups: int = 3
    hr_refine_blocks: int = 0
