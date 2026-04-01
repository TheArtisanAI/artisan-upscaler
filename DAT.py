from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from torch.nn import functional as F

from timm.layers import trunc_normal_


class DropPath(nn.Module):
    """Drop-path (stochastic depth) safe for torch.compile.

    Timm's DropPath stores drop_prob as a plain float. torch.compile guards
    on the exact value, so every per-step change triggers a recompile —
    hitting recompile_limit → eager fallback → loss of compiled performance.

    This version stores drop_prob as a scalar tensor buffer. Dynamo guards on
    tensor metadata (shape/dtype/device), not values. Updating via
    `module.drop_prob.fill_(new_val)` never triggers recompilation.

    When drop_prob is 0, bernoulli_(1.0) produces all-ones — mathematically
    identical to the identity fast path, no branch needed.
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        # Non-persistent: drop_prob is a hyperparameter recomputed from step
        # count at runtime (annealing), not learned state. Keeping it out of
        # state_dict() maintains backward-compat with old timm-based checkpoints.
        self.register_buffer("drop_prob", torch.tensor(drop_prob), persistent=False)
        self.scale_by_keep = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if self.scale_by_keep:
            # In-place div preserves random_tensor's dtype (bfloat16 under AMP).
            # Out-of-place / would promote to float32 (keep_prob is float32).
            random_tensor.div_(keep_prob.clamp(min=1e-6))
        return x * random_tensor

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob.item():.4f}"


class _FlattenHW(nn.Module):
    """b c h w -> b (h w) c — replaces einops.Rearrange in nn.Sequential."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(2).transpose(1, 2)

# Native NATTEN: fused CUDA neighborhood attention kernels (preferred).
# Install prebuilt wheels matching your torch+CUDA from https://github.com/SHI-Labs/NATTEN
#   pip install natten==0.21.5+torch2100cu130 -f https://whl.natten.org
# Pick the wheel tag for your torch version and CUDA toolkit. Wheel index: https://whl.natten.org
try:
    # Import the registered torch.ops.natten.* custom ops directly.
    # NATTEN registers these via torch.library.custom_op with register_fake
    # meta implementations (torch_wrappers.py:944-1113), making them fully
    # transparent to Dynamo/Inductor — no graph breaks, proper FakeTensor
    # support, and Inductor can schedule fusion groups around them.
    #
    # We do NOT import CutlassFNAAutogradFns (the torch.autograd.Function
    # wrapper) because it creates an opaque autograd boundary that prevents
    # Inductor from fusing operations across the FNA call. Instead we call
    # the registered ops directly and register autograd via torch.library.
    import natten._libnatten.torch_wrappers  # noqa: F401 — triggers op registration
    _na2d_fwd = torch.ops.natten.na2d_forward
    _na2d_bwd = torch.ops.natten.na2d_backward
    HAS_NATTEN = True
except (ImportError, AttributeError):
    HAS_NATTEN = False

if HAS_NATTEN:
    # Register autograd formula for na2d_forward so Dynamo traces through
    # the entire FNA fwd+bwd as native ops — no opaque autograd.Function.
    # This is the missing piece in upstream NATTEN: they register the ops
    # via torch.library but never call register_autograd, so they fall back
    # to the old autograd.Function wrapper that blocks cross-boundary fusion.
    def _na2d_setup_context(ctx, inputs, output):
        query, key, value, ks, stride, dl, is_causal, scale, q_tile, kv_tile = inputs
        out, lse = output
        ctx.save_for_backward(query, key, value, out, lse)
        ctx.ks = ks
        ctx.stride = stride
        ctx.dl = dl
        ctx.is_causal = is_causal
        ctx.scale = scale
        ctx.q_tile = q_tile
        ctx.kv_tile = kv_tile

    def _na2d_backward(ctx, grad_out, grad_lse):
        query, key, value, out, lse = ctx.saved_tensors
        d_query, d_key, d_value = _na2d_bwd(
            query, key, value, out, grad_out.contiguous(), lse,
            list(ctx.ks), list(ctx.stride), list(ctx.dl), list(ctx.is_causal),
            ctx.scale, list(ctx.q_tile), list(ctx.kv_tile),
            [2, 2],   # KV parallelism: 4 threadblocks per backward tile (non-deterministic)
            False,    # compute_delta_with_pt
        )
        return d_query, d_key, d_value, None, None, None, None, None, None, None

    torch.library.register_autograd(
        "natten::na2d_forward", _na2d_backward, setup_context=_na2d_setup_context,
    )


def _na2d_direct(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int | tuple[int, int],
    dilation: int | tuple[int, int] = 1,
    scale: float = 1.0,
) -> torch.Tensor:
    """Fully Inductor-transparent NATTEN 2D neighborhood attention.

    Calls torch.ops.natten.na2d_forward directly — a proper torch.library
    custom op with register_fake and register_autograd. This gives Dynamo
    a native op node (not an opaque autograd.Function), enabling:
    - Zero graph breaks from NATTEN's Python dispatch
    - Inductor can fuse pre-FNA ops (norm, scale) and post-FNA ops (reshape,
      cat) into their own optimized kernels without autograd boundary overhead
    - Full-graph compilation of the entire region (no graph breaks)

    Preconditions (caller must guarantee):
    - Tensors are 5D: (B, H, W, heads, head_dim), contiguous, CUDA, BF16/FP16
    - head_dim % 8 == 0
    - kernel_size * dilation <= min(H, W)
    """
    ks = list(kernel_size) if not isinstance(kernel_size, int) else [kernel_size, kernel_size]
    dl = list(dilation) if not isinstance(dilation, int) else [dilation, dilation]
    # 64×64 GEMM tile configs — the max for SM120 (99KB shmem).
    # SM90+ (228KB) could use 128×128 backward, but we target RTX 6000 Pro.
    q_tile = [8, 8]
    kv_tile = [8, 8]
    output, _lse = _na2d_fwd(
        query, key, value,
        ks, [1, 1], dl, [False, False], scale,
        q_tile, kv_tile,
    )
    return output

# Fallback: PyTorch flex_attention (slower without torch.compile, supports RPB via score_mod).
try:
    from torch.nn.attention.flex_attention import (
        flex_attention as _flex_attention,
        create_block_mask,
    )
    HAS_FLEX_ATTENTION = True
except ImportError:
    HAS_FLEX_ATTENTION = False

# Import vectorized operations
from vectorized_ops import (  # noqa: E402
    calculate_mask_vectorized,
    generate_position_bias,
    img2windows,
    windows2img,
)

logger = logging.getLogger(__name__)

# EDM2 magnitude-preserving constant: 1 / sqrt(E[GELU(x)^2]) for x ~ N(0,1)
_MP_GELU_SCALE = 1.0 / 0.652

# Temperature clamp ceiling: log(100) ≈ 4.6052. Precomputed to avoid
# repeated Python-level math.log() in every forward call. Dynamo would
# specialize on the float value anyway, but a named constant is clearer.
_LOG100 = math.log(100.0)

# Arctan gate constants: x -> (12/pi) * atan(x * pi/12)
# Monotonic, odd, bounded to [-6, 6], matching NVFP4 E2M1 max exactly.
# Near-linear for |x| < 3. Tighter bounds = scale ≈ 1.0 = better FP4 precision.
# Precomputed to avoid repeated Python division in every forward call.
_ATAN_OUTER = 12.0 / math.pi  # ≈ 3.820
_ATAN_INNER = math.pi / 12.0  # ≈ 0.2618


class MPGeLU(nn.Module):
    """Magnitude-preserving GELU (EDM2) with learnable per-channel gain.

    Standard GELU shrinks RMS by factor 0.652. Per-channel gain is initialized
    to 1/0.652 ≈ 1.534 to preserve unit variance, then adapts during training.
    Learnable gain lets the model modulate per-channel dynamic range, improving
    post-training quantization to NVFP4/FP8 (block scales align better when
    channels have uniform magnitude).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.gain = nn.Parameter(torch.full((dim,), _MP_GELU_SCALE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x) * self.gain


class SpatialGate(nn.Module):
    """Spatial-Gate with normalized bilinear interaction.

    Splits input into value (x1) and gate (x2) branches.  The gate branch
    goes through LayerNorm → DWConv → LayerNorm, producing a unit-variance
    signal that can both amplify (|gate|>1) and suppress (|gate|<1) the value
    branch spatially.  Post-conv LayerNorm keeps the gate distribution tight
    for NVFP4 block-scale quantization without sacrificing the bilinear
    expressivity that sigmoid would kill.

    Args:
        dim (int): Half of input channels.
    """

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim,
            padding_mode="reflect",
        )  # DW Conv
        self.gate_norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        x1, x2 = x.chunk(2, dim=-1)
        B, _N, C = x.shape
        x2 = (
            self.conv(self.norm(x2).transpose(1, 2).reshape(B, C // 2, H, W))
            .flatten(2)
            .transpose(-1, -2)
        )
        gate = self.gate_norm(x2)
        return x1 * (_ATAN_OUTER * torch.atan(gate * _ATAN_INNER))


class SGFN(nn.Module):
    """Spatial-Gate Feed-Forward Network.
    Args:
        in_features (int): Number of input channels.
        hidden_features (int | None): Number of hidden channels. Default: None
        out_features (int | None): Number of output channels. Default: None
        act_layer (nn.Module): Activation layer. Default: MPGeLU
        drop (float): Dropout rate. Default: 0.0
    """

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=MPGeLU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer(hidden_features)
        self.sg = SpatialGate(hidden_features // 2)
        # RMSNorm after gate: the bilinear gate creates structured sparsity
        # (some channels consistently near-zero). Without normalization, fc2
        # develops extreme per-block dynamic range (measured 3.3B on a trained
        # checkpoint) that destroys NVFP4 quantization. RMSNorm preserves the
        # gate's directional info while bounding magnitudes for fc2.
        self.pre_fc2_norm = nn.RMSNorm(hidden_features // 2)
        self.fc2 = nn.Linear(hidden_features // 2, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        """
        Input: x: (B, H*W, C), H, W
        Output: x: (B, H*W, C)
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)

        x = self.sg(x, H, W)
        x = self.pre_fc2_norm(x)
        x = self.drop(x)

        x = self.fc2(x)
        x = self.drop(x)
        return x


class DynamicPosBias(nn.Module):
    # The implementation builds on Crossformer code https://github.com/cheerss/CrossFormer/blob/main/models/crossformer.py
    """Dynamic Relative Position Bias.
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        residual (bool):  If True, use residual strage to connect conv.
    """

    def __init__(self, dim, num_heads, residual):
        super().__init__()
        self.residual = residual
        self.num_heads = num_heads
        self.pos_dim = dim // 4
        self.pos_proj = nn.Linear(2, self.pos_dim)
        self.pos1 = nn.Sequential(
            nn.LayerNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.pos_dim),
        )
        self.pos2 = nn.Sequential(
            nn.LayerNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.pos_dim),
        )
        self.pos3 = nn.Sequential(
            nn.LayerNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.num_heads),
        )

    def forward(self, biases):
        if self.residual:
            pos = self.pos_proj(biases)  # 2Gh-1 * 2Gw-1, heads
            pos = pos + self.pos1(pos)
            pos = pos + self.pos2(pos)
            pos = self.pos3(pos)
        else:
            pos = self.pos3(self.pos2(self.pos1(self.pos_proj(biases))))
        return pos


class Spatial_Attention(nn.Module):
    """Spatial Window Self-Attention.
    It supports rectangle window (containing square window).
    Args:
        dim (int): Number of input channels.
        idx (int): The indentix of window. (0/1)
        split_size (tuple(int)): Height and Width of spatial window.
        dim_out (int | None): The dimension of the attention output. Default: None
        num_heads (int): Number of attention heads. Default: 6
        attn_drop (float): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float): Dropout ratio of output. Default: 0.0
        position_bias (bool): The dynamic relative position bias. Default: True
    """

    def __init__(
        self,
        dim,
        idx,
        split_size=[8, 8],
        dim_out=None,
        num_heads=6,
        attn_drop=0.0,
        proj_drop=0.0,
        position_bias=True,
    ):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out or dim
        self.split_size = split_size
        self.num_heads = num_heads
        self.idx = idx
        self.position_bias = position_bias

        # Cosine attention: log-parameterized temperature (SwinV2 style).
        # exp(log(10)) = 10 initial; much sharper attention than raw temp=1.
        # QK-norm bounds attention logits regardless of weight spectrum drift.
        self.temperature = nn.Parameter(torch.full((num_heads, 1, 1), math.log(10.0)))

        if idx == 0:
            H_sp, W_sp = self.split_size[0], self.split_size[1]
        elif idx == 1:
            W_sp, H_sp = self.split_size[0], self.split_size[1]
        else:
            raise ValueError(f"ERROR MODE: {idx}")
        self.H_sp = H_sp
        self.W_sp = W_sp

        if self.position_bias:
            self.pos = DynamicPosBias(self.dim // 4, self.num_heads, residual=False)
            # Generate on CPU — register_buffer moves with model.to(device)
            rpe_biases, relative_position_index = generate_position_bias(
                self.H_sp, self.W_sp, torch.device("cpu")
            )
            self.register_buffer("rpe_biases", rpe_biases)
            self.register_buffer("relative_position_index", relative_position_index)

        self.attn_drop = nn.Dropout(attn_drop)

    def im2win(self, x, H, W, h_sp=None, w_sp=None):
        h_sp = h_sp if h_sp is not None else self.H_sp
        w_sp = w_sp if w_sp is not None else self.W_sp
        B, _N, C = x.shape
        x = x.transpose(-2, -1).reshape(B, C, H, W)
        x = img2windows(x, h_sp, w_sp)
        x = (
            x.reshape(-1, h_sp * w_sp, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        return x

    def forward(self, qkv, H, W, mask=None, h_sp=None, w_sp=None):
        """
        Input: qkv: (B, 3*L, C), H, W, mask: (B, N, N), N is the window size
        Output: x (B, H, W, C)
        """
        h_sp = h_sp if h_sp is not None else self.H_sp
        w_sp = w_sp if w_sp is not None else self.W_sp

        q, k, v = qkv[0], qkv[1], qkv[2]
        _B, _L, C = q.shape

        q = self.im2win(q, H, W, h_sp, w_sp)
        k = self.im2win(k, H, W, h_sp, w_sp)
        v = self.im2win(v, H, W, h_sp, w_sp)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        q = q * self.temperature.clamp(max=_LOG100).exp().to(q.dtype)

        N = h_sp * w_sp

        # Build additive attention bias for SDPA
        attn_bias = None
        if self.position_bias:
            if h_sp == self.H_sp and w_sp == self.W_sp:
                # Fast path: use precomputed buffers
                pos = self.pos(self.rpe_biases)
                rpi = self.relative_position_index
            else:
                # Adaptive path: regenerate for different window size
                biases, rpi = generate_position_bias(h_sp, w_sp, q.device)
                pos = self.pos(biases)
            relative_position_bias = pos[rpi.view(-1)].view(N, N, -1)
            relative_position_bias = relative_position_bias.permute(
                2, 0, 1
            )
            attn_bias = relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            BnW = q.shape[0]
            mask_expanded = mask.unsqueeze(1).repeat(BnW // nW, 1, 1, 1)
            if attn_bias is not None:
                attn_bias = attn_bias + mask_expanded
            else:
                attn_bias = mask_expanded

        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            scale=1.0,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )
        x = x.transpose(1, 2).reshape(-1, N, C)

        x = windows2img(x, h_sp, w_sp, H, W)
        return x


class Adaptive_Spatial_Attention(nn.Module):
    # The implementation builds on CAT code https://github.com/Zhengchen1999/CAT
    """Adaptive Spatial Self-Attention
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads. Default: 6
        split_size (tuple(int)): Height and Width of spatial window.
        shift_size (tuple(int)): Shift size for spatial window.
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        drop (float): Dropout rate. Default: 0.0
        attn_drop (float): Attention dropout rate. Default: 0.0
        rg_idx (int): The indentix of Residual Group (RG)
        b_idx (int): The indentix of Block in each RG
    """

    def __init__(
        self,
        dim,
        num_heads,
        reso=64,
        split_size=[8, 8],
        shift_size=[1, 2],
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        rg_idx=0,
        b_idx=0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.split_size = split_size
        self.shift_size = shift_size
        self.b_idx = b_idx
        self.rg_idx = rg_idx
        self.patches_resolution = reso
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

        assert 0 <= self.shift_size[0] < self.split_size[0], (
            "shift_size must in 0-split_size0"
        )
        assert 0 <= self.shift_size[1] < self.split_size[1], (
            "shift_size must in 0-split_size1"
        )

        self.branch_num = 2

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)

        self.attns = nn.ModuleList(
            [
                Spatial_Attention(
                    dim // 2,
                    idx=i,
                    split_size=split_size,
                    num_heads=num_heads // 2,
                    dim_out=dim // 2,
                    attn_drop=attn_drop,
                    proj_drop=drop,
                    position_bias=True,
                )
                for i in range(self.branch_num)
            ]
        )

        # Determine if we actually need the mask based on block indices
        # shift in block: (0, 4, 8, ...), (2, 6, 10, ...), (0, 4, 8, ...), (2, 6, 10, ...), ...
        use_real_mask = (
            (self.rg_idx % 2 == 0 and self.b_idx > 0 and (self.b_idx - 2) % 4 == 0) or
            (self.rg_idx % 2 != 0 and self.b_idx % 4 == 0)
        )

        # Pre-compute shift values as Python tuples in __init__
        # Since these are static values, we can compute them once here
        # This avoids ANY runtime operations in the forward pass
        if use_real_mask:
            # Actual shift values
            self.shift_0 = (-self.shift_size[0], -self.shift_size[1])
            self.shift_1 = (-self.shift_size[1], -self.shift_size[0])
            self.unshift_0 = (self.shift_size[0], self.shift_size[1])
            self.unshift_1 = (self.shift_size[1], self.shift_size[0])
        else:
            # Zero shifts (no-op)
            self.shift_0 = (0, 0)
            self.shift_1 = (0, 0)
            self.unshift_0 = (0, 0)
            self.unshift_1 = (0, 0)

        # Note: torch._dynamo.mark_static doesn't work for non-tensor attributes
        # The shift values being constants in __init__ should be enough for torch.compile

        # Don't pre-compute masks - always calculate dynamically to avoid recompilations
        # This ensures consistent behavior across all input sizes
        self.use_real_mask = use_real_mask
        # Mask cache: keyed by (H, W, eff_split) to avoid recomputing every forward.
        # Progressive training has ~3 resolutions, so this stays tiny (3-6 entries).
        self._mask_cache: dict[tuple, list[torch.Tensor]] = {}

        # Depthwise conv branch: captures local texture complementary to attention
        self.dwconv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim,
                      padding_mode="reflect"),
            nn.GELU(),
        )

    def calculate_mask(self, H, W, device, eff_split=None):
        sp = eff_split if eff_split is not None else self.split_size
        cache_key = (H, W, sp[0], sp[1])
        cached = self._mask_cache.get(cache_key)
        if cached is not None:
            return cached
        if self.use_real_mask:
            result = calculate_mask_vectorized(H, W, sp, self.shift_size, device)
        else:
            # Non-shifted blocks: None masks skip SDPA bias addition entirely,
            # saving allocation + dtype-cast kernels vs zero tensors.
            result = [None, None]
        # Limit cache to 8 entries (progressive training has ~3 resolutions)
        if len(self._mask_cache) >= 8:
            oldest = next(iter(self._mask_cache))
            del self._mask_cache[oldest]
        self._mask_cache[cache_key] = result
        return result

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Handle backward compatibility - ignore attn_mask buffers from old checkpoints."""
        # Remove attn_mask keys from state_dict if present (we don't use them anymore)
        attn_mask_0_key = prefix + 'attn_mask_0'
        attn_mask_1_key = prefix + 'attn_mask_1'

        # Pop the keys if they exist in the checkpoint (we calculate masks dynamically now)
        if attn_mask_0_key in state_dict:
            state_dict.pop(attn_mask_0_key)
        if attn_mask_1_key in state_dict:
            state_dict.pop(attn_mask_1_key)

        # Initialize shift values if not already set (for backward compatibility)
        if not hasattr(self, 'shift_0'):
            use_real_mask = (
                (self.rg_idx % 2 == 0 and self.b_idx > 0 and (self.b_idx - 2) % 4 == 0) or
                (self.rg_idx % 2 != 0 and self.b_idx % 4 == 0)
            )
            if use_real_mask:
                self.shift_0 = (-self.shift_size[0], -self.shift_size[1])
                self.shift_1 = (-self.shift_size[1], -self.shift_size[0])
                self.unshift_0 = (self.shift_size[0], self.shift_size[1])
                self.unshift_1 = (self.shift_size[1], self.shift_size[0])
            else:
                self.shift_0 = (0, 0)
                self.shift_1 = (0, 0)
                self.unshift_0 = (0, 0)
                self.unshift_1 = (0, 0)


        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, x, H, W):
        """
        Input: x: (B, H*W, C), H, W
        Output: x: (B, H*W, C)
        """
        B, L, C = x.shape

        qkv = self.qkv(x).reshape(B, -1, 3, C).permute(2, 0, 1, 3)  # 3, B, HW, C
        # V without partition
        v = qkv[2].transpose(-2, -1).reshape(B, C, H, W)

        # Adaptive padding: clamp split sizes to input dims to avoid over-padding.
        # For 16×16 bottleneck with split=[8,32], this reduces padding from 32×32 to 16×16.
        sp0, sp1 = self.split_size
        eff0, eff1 = min(sp0, H, W), min(sp1, H, W)
        lcm = (eff0 * eff1) // math.gcd(eff0, eff1)
        orig_max = max(sp0, sp1)
        if lcm > orig_max:
            # Fallback: non-aligned dims would need MORE padding, use original
            eff0, eff1, lcm = sp0, sp1, orig_max
        eff_split = (eff0, eff1)

        pad_r = (lcm - W % lcm) % lcm
        pad_b = (lcm - H % lcm) % lcm

        qkv = qkv.reshape(3 * B, H, W, C).permute(0, 3, 1, 2)  # 3B C H W
        qkv = (
            F.pad(qkv, (0, pad_r, 0, pad_b), mode="reflect")
            .reshape(3, B, C, -1)
            .transpose(-2, -1)
        )
        _H = pad_b + H
        _W = pad_r + W
        _L = _H * _W

        # Per-branch effective window sizes (branch 0 = (sp0, sp1), branch 1 = (sp1, sp0))
        eff_h0, eff_w0 = min(eff0, _H), min(eff1, _W)
        eff_h1, eff_w1 = min(eff1, _H), min(eff0, _W)

        qkv = qkv.view(3, B, _H, _W, C)

        # Apply shifts using pre-computed tuples (wrap-around is correct even with clamped windows).
        # Skip torch.roll entirely when shifts are (0, 0) — avoids a copy kernel per branch.
        # Most blocks in the network have zero shifts; only shifted-window blocks roll.
        qkv_half0 = qkv[:, :, :, :, : C // 2]
        qkv_half1 = qkv[:, :, :, :, C // 2 :]
        if self.shift_0 != (0, 0):
            qkv_half0 = torch.roll(qkv_half0, shifts=self.shift_0, dims=(2, 3))
        if self.shift_1 != (0, 0):
            qkv_half1 = torch.roll(qkv_half1, shifts=self.shift_1, dims=(2, 3))
        qkv_0 = qkv_half0.reshape(3, B, _L, C // 2)
        qkv_1 = qkv_half1.reshape(3, B, _L, C // 2)

        mask_tmp = self.calculate_mask(_H, _W, x.device, eff_split=eff_split)
        m0 = mask_tmp[0].to(dtype=x.dtype) if mask_tmp[0] is not None else None
        m1 = mask_tmp[1].to(dtype=x.dtype) if mask_tmp[1] is not None else None
        x1_shift = self.attns[0](
            qkv_0, _H, _W, mask=m0,
            h_sp=eff_h0, w_sp=eff_w0,
        )
        x2_shift = self.attns[1](
            qkv_1, _H, _W, mask=m1,
            h_sp=eff_h1, w_sp=eff_w1,
        )

        # Apply unshifts — skip when zero to avoid unnecessary copy kernels.
        x1 = torch.roll(x1_shift, shifts=self.unshift_0, dims=(1, 2)) if self.unshift_0 != (0, 0) else x1_shift
        x2 = torch.roll(x2_shift, shifts=self.unshift_1, dims=(1, 2)) if self.unshift_1 != (0, 0) else x2_shift

        x1 = x1[:, :H, :W, :].reshape(B, L, C // 2)
        x2 = x2[:, :H, :W, :].reshape(B, L, C // 2)

        # attention output
        attened_x = torch.cat([x1, x2], dim=2)

        # convolution output
        conv_x = self.dwconv(v)

        conv_x = conv_x.permute(0, 2, 3, 1).reshape(B, L, C)
        x = attened_x + conv_x
        x = _ATAN_OUTER * torch.atan(x * _ATAN_INNER)

        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class NA_Spatial_Attention(nn.Module):
    """Neighborhood Attention with dual-dilation branches.

    Primary backend: **native NATTEN** (fused CUDA kernels, FlashAttention-style).
    Fallback: flex_attention (PyTorch >= 2.5, supports RPB via score_mod).

    Install NATTEN prebuilt wheels from https://github.com/SHI-Labs/NATTEN:
        pip install natten==0.21.5+torch2100cu130 -f https://whl.natten.org
    Pick the +torch{VER}cu{CUDA} tag matching your environment.
    Wheel index: https://whl.natten.org

    Each branch uses a different dilation for multi-scale receptive fields:
    - Branch 0: local attention (dilation=1) -> k×k neighborhood
    - Branch 1: dilated attention (dilation>1) -> (k*d-d+1)² effective RF

    Args:
        dim: Number of input channels.
        num_heads: Number of attention heads (split evenly between branches).
        kernel_size: Neighborhood size per axis. Default: 13
        dilation: Dilation for (branch_0, branch_1). Default: (1, 3)
        qkv_bias: If True, add learnable bias to QKV. Default: False
        drop: Dropout rate. Default: 0.0
        attn_drop: Attention dropout rate. Default: 0.0
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kernel_size: int = 11,
        dilation: tuple[int, int] = (1, 3),
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        assert HAS_NATTEN or HAS_FLEX_ATTENTION, (
            "attn_type='natten' requires either natten (pip install natten ... "
            "-f https://whl.natten.org) or PyTorch >= 2.5 (flex_attention fallback)"
        )
        # NATTEN CUTLASS FNA requires head_dim ≥ 8 and divisible by 8.
        # Proxy configs with small embed_dim (e.g. D32, 8 heads → head_dim=4)
        # must fall back to flex_attention.
        head_dim = (dim // num_heads)
        self.use_natten = HAS_NATTEN and (head_dim >= 8 and head_dim % 8 == 0)
        self.dim = dim
        self.num_heads = num_heads
        self.kernel_size = kernel_size
        self.half_k = kernel_size // 2
        self.dilation = dilation

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)

        # Per-branch log-parameterized temperature (cosine attention, SwinV2 style)
        # exp(log(10)) = 10 initial; compensates for absence of RPB in NATTEN path
        half_heads = num_heads // 2
        self.temperature_0 = nn.Parameter(torch.full((half_heads, 1, 1), math.log(10.0)))
        self.temperature_1 = nn.Parameter(torch.full((half_heads, 1, 1), math.log(10.0)))

        # RPB tables — only used in flex_attention fallback.
        # NATTEN's fused kernel doesn't support score_mod, but QK-norm +
        # temperature + implicit locality of NA makes RPB non-essential.
        if not self.use_natten:
            self.rpb_0 = nn.Parameter(torch.zeros(half_heads, kernel_size, kernel_size))
            self.rpb_1 = nn.Parameter(torch.zeros(half_heads, kernel_size, kernel_size))
            trunc_normal_(self.rpb_0, std=0.02)
            trunc_normal_(self.rpb_1, std=0.02)
            self._mask_cache: dict[tuple[int, int, int], object] = {}

        self.dwconv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim,
                      padding_mode="reflect"),
            nn.GELU(),
        )

        # CUTLASS 2.x FNA backend — handles tiling inside the kernel via custom
        # iterators (no external token permute), giving 3 kernel launches per
        # FNA fwd+bwd vs Blackwell's 17+ (14 token permutes + 3 FNA kernels).
        # At spatial sizes ≤128x128 with head_dim=64, the 31ms/step permute
        # overhead of Blackwell FNA dwarfs its SM100 UMMA/TMA advantage.
        # _na2d_direct calls CUTLASS autograd fn directly, bypassing NATTEN's
        # triple-redundant Python validation (~48 graph breaks per forward).

        if self.use_natten:
            logger.info("NA_Spatial_Attention: CUTLASS 2.x FNA (direct, no graph breaks)")
        else:
            logger.info("NA_Spatial_Attention: flex_attention fallback (install natten for speed)")

    @staticmethod
    def _clamp_na_params(kernel_size: int, dilation: int, spatial: int) -> tuple[int, int]:
        """Clamp kernel_size and dilation so ks*d <= spatial_dim.

        NATTEN requires kernel_size * dilation <= min(H, W). During progressive
        training with small feature maps, we reduce dilation first, then EXPAND
        kernel size to preserve as much of the original receptive field as the
        spatial extent allows. This keeps the dual-dilation branches distinct
        at low resolution (e.g. 16×16 bottleneck: branch 0 stays 9×9 local,
        branch 1 expands to 15×15 near-global instead of collapsing to 9×9).
        """
        ks, d = kernel_size, dilation
        if ks * d <= spatial:
            return ks, d
        # Reduce dilation first
        while ks * d > spatial and d > 1:
            d -= 1
        # Expand kernel to recover lost receptive field (keep odd)
        if d < dilation:
            max_ks = spatial if spatial % 2 == 1 else spatial - 1
            ks = min(kernel_size * dilation, max_ks)
            if ks % 2 == 0:
                ks -= 1
            ks = max(ks, kernel_size)
        # Final safety: ensure ks*d fits
        while ks * d > spatial and ks > 3:
            ks -= 2
        if ks * d > spatial:
            ks = spatial if spatial % 2 == 1 else max(spatial - 1, 1)
            d = 1
        return ks, d

    # ── flex_attention helpers (only used when NATTEN not available) ──

    # Limit cache to prevent unbounded memory growth during progressive training
    _MASK_CACHE_MAX_SIZE: int = 8

    def _get_block_mask(self, H: int, W: int, dilation: int, device: torch.device):
        """Get or create BlockMask for the given spatial dims and dilation."""
        key = (H, W, dilation)
        if key in self._mask_cache:
            return self._mask_cache[key]

        half_k = self.half_k

        def mask_mod(b, h, q_idx, kv_idx):
            qy, qx = q_idx // W, q_idx % W
            ky, kx = kv_idx // W, kv_idx % W
            dy, dx = qy - ky, qx - kx
            r = half_k * dilation
            in_range = (dy >= -r) & (dy <= r) & (dx >= -r) & (dx <= r)
            on_grid = (dy % dilation == 0) & (dx % dilation == 0)
            return in_range & on_grid

        seq_len = H * W
        mask = create_block_mask(
            mask_mod, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len,
            device=device,
        )
        # Evict oldest entry when cache is full (LRU-style FIFO)
        if len(self._mask_cache) >= self._MASK_CACHE_MAX_SIZE:
            oldest_key = next(iter(self._mask_cache))
            del self._mask_cache[oldest_key]
        self._mask_cache[key] = mask
        return mask

    def _forward_flex(self, x: torch.Tensor, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
        """flex_attention fallback path (with RPB via score_mod)."""
        B, L, C = x.shape
        nh = self.num_heads // 2
        hd = (C // 2) // nh

        qkv = self.qkv(x).reshape(B, L, 3, C).permute(2, 0, 1, 3)
        v_conv = qkv[2].transpose(-2, -1).reshape(B, C, H, W)

        q0 = qkv[0, :, :, : C // 2].view(B, L, nh, hd).transpose(1, 2)
        k0 = qkv[1, :, :, : C // 2].view(B, L, nh, hd).transpose(1, 2)
        v0 = qkv[2, :, :, : C // 2].view(B, L, nh, hd).transpose(1, 2)
        q1 = qkv[0, :, :, C // 2 :].view(B, L, nh, hd).transpose(1, 2)
        k1 = qkv[1, :, :, C // 2 :].view(B, L, nh, hd).transpose(1, 2)
        v1 = qkv[2, :, :, C // 2 :].view(B, L, nh, hd).transpose(1, 2)

        # Fused QK-norm + temperature: single expression per tensor so the compiler
        # fuses division-by-norm and temperature mul into one kernel after reduction.
        # Cast temperature to input dtype first to avoid float32 promotion.
        _eps = 1e-12
        _dtype = q0.dtype
        q0 = q0 * (self.temperature_0.clamp(max=_LOG100).exp().to(_dtype) / q0.norm(dim=-1, keepdim=True).clamp(min=_eps))
        k0 = k0 / k0.norm(dim=-1, keepdim=True).clamp(min=_eps)
        q1 = q1 * (self.temperature_1.clamp(max=_LOG100).exp().to(_dtype) / q1.norm(dim=-1, keepdim=True).clamp(min=_eps))
        k1 = k1 / k1.norm(dim=-1, keepdim=True).clamp(min=_eps)

        mask0 = self._get_block_mask(H, W, self.dilation[0], x.device)
        mask1 = self._get_block_mask(H, W, self.dilation[1], x.device)

        rpb_0, rpb_1 = self.rpb_0, self.rpb_1
        d0, d1 = self.dilation
        half_k = self.half_k
        ks_m1 = self.kernel_size - 1
        _W = W

        def score_mod_0(score, b, h, q_idx, kv_idx):
            qy, qx = q_idx // _W, q_idx % _W
            ky, kx = kv_idx // _W, kv_idx % _W
            ry = torch.clamp((qy - ky) // d0 + half_k, 0, ks_m1)
            rx = torch.clamp((qx - kx) // d0 + half_k, 0, ks_m1)
            return score + rpb_0[h, ry, rx]

        def score_mod_1(score, b, h, q_idx, kv_idx):
            qy, qx = q_idx // _W, q_idx % _W
            ky, kx = kv_idx // _W, kv_idx % _W
            ry = torch.clamp((qy - ky) // d1 + half_k, 0, ks_m1)
            rx = torch.clamp((qx - kx) // d1 + half_k, 0, ks_m1)
            return score + rpb_1[h, ry, rx]

        # Temperature cast to input dtype keeps q/k in bf16 — no v cast needed.
        x1 = _flex_attention(q0, k0, v0, block_mask=mask0, score_mod=score_mod_0, scale=1.0)
        x2 = _flex_attention(q1, k1, v1, block_mask=mask1, score_mod=score_mod_1, scale=1.0)

        x1 = x1.transpose(1, 2).reshape(B, L, C // 2)
        x2 = x2.transpose(1, 2).reshape(B, L, C // 2)
        return torch.cat([x1, x2], dim=2), v_conv

    def _forward_natten(self, x: torch.Tensor, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Native NATTEN path (fused FNA kernel, no RPB)."""
        B, L, C = x.shape
        nh = self.num_heads // 2
        hd = C // self.num_heads

        qkv = self.qkv(x).reshape(B, H, W, 3, self.num_heads, hd)
        q, k, v = qkv.unbind(3)  # each (B, H, W, num_heads, hd)
        v_conv = v.permute(0, 3, 4, 1, 2).reshape(B, C, H, W)

        # Split heads into two dilation branches.
        # No .contiguous() here — the CUTLASS autograd fn (fna.py:107-109)
        # already calls .contiguous() on q/k/v internally. Omitting it lets
        # Inductor fuse the slice + norm + temperature chain preceding FNA
        # into fewer kernels (slice is a view, pointwise ops fuse with it).
        q0, q1 = q[..., :nh, :], q[..., nh:, :]
        k0, k1 = k[..., :nh, :], k[..., nh:, :]
        v0, v1 = v[..., :nh, :], v[..., nh:, :]

        # QK-norm + temperature.  .norm() promotes to float32 under autocast
        # (reduction op), so we must cast back to activation dtype before FNA.
        _eps = 1e-12
        _dtype = q0.dtype
        t0 = self.temperature_0.clamp(max=_LOG100).exp().to(_dtype).view(1, 1, 1, nh, 1)
        t1 = self.temperature_1.clamp(max=_LOG100).exp().to(_dtype).view(1, 1, 1, nh, 1)
        q0 = (q0 * (t0 / q0.norm(dim=-1, keepdim=True).clamp(min=_eps))).to(_dtype)
        k0 = (k0 / k0.norm(dim=-1, keepdim=True).clamp(min=_eps)).to(_dtype)
        q1 = (q1 * (t1 / q1.norm(dim=-1, keepdim=True).clamp(min=_eps))).to(_dtype)
        k1 = (k1 / k1.norm(dim=-1, keepdim=True).clamp(min=_eps)).to(_dtype)

        # Clamp kernel/dilation to fit spatial dims
        min_dim = min(H, W)
        ks0, d0 = self._clamp_na_params(self.kernel_size, self.dilation[0], min_dim)
        ks1, d1 = self._clamp_na_params(self.kernel_size, self.dilation[1], min_dim)

        # Fused neighborhood attention (FlashAttention-style, never materializes N×N)
        # _na2d_direct bypasses NATTEN's triple-redundant Python validation,
        # eliminating ~48 graph breaks per forward pass from assert/raise.
        x1 = _na2d_direct(q0, k0, v0, kernel_size=ks0, dilation=d0, scale=1.0)
        x2 = _na2d_direct(q1, k1, v1, kernel_size=ks1, dilation=d1, scale=1.0)

        # (B, H, W, nh, hd) → (B, L, C//2)
        x1 = x1.reshape(B, L, C // 2)
        x2 = x2.reshape(B, L, C // 2)
        return torch.cat([x1, x2], dim=2), v_conv

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Input: x: (B, H*W, C), H, W
        Output: x: (B, H*W, C)
        """
        B, L, C = x.shape

        if self.use_natten:
            attened_x, v_conv = self._forward_natten(x, H, W)
        else:
            attened_x, v_conv = self._forward_flex(x, H, W)

        conv_x = self.dwconv(v_conv)
        conv_x = conv_x.permute(0, 2, 3, 1).reshape(B, L, C)
        x = attened_x + conv_x
        x = _ATAN_OUTER * torch.atan(x * _ATAN_INNER)

        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class Adaptive_Channel_Attention(nn.Module):
    # The implementation builds on XCiT code https://github.com/facebookresearch/xcit
    """Adaptive Channel Self-Attention
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads. Default: 6
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float): Attention dropout rate. Default: 0.0
        proj_drop (float): Dropout rate. Default: 0.0
    """

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.full((num_heads, 1, 1), math.log(10.0)))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # Depthwise conv branch: captures local texture complementary to attention
        self.dwconv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim,
                      padding_mode="reflect"),
            nn.GELU(),
        )

    def forward(self, x, H, W):
        """
        Input: x: (B, H*W, C), H, W
        Output: x: (B, H*W, C)
        """
        B, N, C = x.shape
        # QKV → (3, B, nh, hd, N): single permute replaces permute + 3 transposes
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 4, 1).unbind(0)

        v_ = v.reshape(B, C, H, W)

        # Fused QK-norm + temperature: single expression per tensor.
        # Absorbs per-head temperature into Q for SDPA: softmax((q*t) @ k^T) @ v
        # Cast temperature to input dtype to avoid float32 promotion.
        _eps = 1e-12
        q = q * (self.temperature.clamp(max=_LOG100).exp().to(q.dtype) / q.norm(dim=-1, keepdim=True).clamp(min=_eps))
        k = k / k.norm(dim=-1, keepdim=True).clamp(min=_eps)

        # Channel attention: q/k/v are (B, nh, head_dim, N) — "sequence" is head_dim
        attened_x = F.scaled_dot_product_attention(
            q, k, v,
            scale=1.0,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        ).permute(0, 3, 1, 2).reshape(B, N, C)

        # convolution output
        conv_x = self.dwconv(v_)

        conv_x = conv_x.permute(0, 2, 3, 1).reshape(B, N, C)
        x = attened_x + conv_x
        x = _ATAN_OUTER * torch.atan(x * _ATAN_INNER)

        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class DATB(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        reso=64,
        split_size=[2, 4],
        shift_size=[1, 2],
        expansion_factor=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        rg_idx=0,
        b_idx=0,
        attn_type="swin",
        natten_kernel=11,
        natten_dilation=(1, 3),
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)

        if b_idx % 2 == 0:
            # DSTB — spatial attention (Swin shifted-window or NATTEN neighborhood)
            if attn_type == "natten":
                self.attn = NA_Spatial_Attention(
                    dim,
                    num_heads=num_heads,
                    kernel_size=natten_kernel,
                    dilation=natten_dilation,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                )
            else:
                self.attn = Adaptive_Spatial_Attention(
                    dim,
                    num_heads=num_heads,
                    reso=reso,
                    split_size=split_size,
                    shift_size=shift_size,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    rg_idx=rg_idx,
                    b_idx=b_idx,
                )
        else:
            # DCTB — channel attention (unchanged)
            self.attn = Adaptive_Channel_Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=drop,
            )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        ffn_hidden_dim = int(dim * expansion_factor)
        self.ffn = SGFN(
            in_features=dim,
            hidden_features=ffn_hidden_dim,
            out_features=dim,
            act_layer=MPGeLU,
        )
        self.norm2 = norm_layer(dim)

        # Sandwich norm (NormFormer): unweighted RMSNorm on sub-layer outputs
        # ensures unit RMS before layer_scale. No learned weight — layer_scale
        # alone controls per-channel magnitude, avoiding the degenerate
        # layer_scale × norm_weight parameterization that collapses channels
        # to zero (measured 10^33 block DR on a trained checkpoint).
        self.norm_attn_out = nn.RMSNorm(dim, elementwise_affine=False)
        self.norm_ffn_out = nn.RMSNorm(dim, elementwise_affine=False)

        # Layer Scale (CaiT-style): per-channel gain initialized near zero.
        # Blocks start as near-identity, gradually growing their contribution.
        # Must be nonzero so block-internal params get gradient from step 1 —
        # exact zero kills all gradients inside the block (only layer_scale
        # itself would learn, while weight decay degrades the frozen random init).
        # With sandwich RMSNorm the sub-layer output is unit-RMS, so 1e-4 gives
        # a safe ~1e-4 magnitude residual increment per block at init.
        self.layer_scale_attn = nn.Parameter(torch.full((dim,), 1e-4))
        self.layer_scale_ffn = nn.Parameter(torch.full((dim,), 1e-4))

    def forward(self, x, x_size):
        """
        Input: x: (B, H*W, C), x_size: (H, W)
        Output: x: (B, H*W, C)
        """
        H, W = x_size
        x = x + self.drop_path(self.layer_scale_attn * self.norm_attn_out(self.attn(self.norm1(x), H, W)))
        x = x + self.drop_path(self.layer_scale_ffn * self.norm_ffn_out(self.ffn(self.norm2(x), H, W)))

        return x


class ResidualGroup(nn.Module):
    """ResidualGroup
    Args:
        dim (int): Number of input channels.
        reso (int): Input resolution.
        num_heads (int): Number of attention heads.
        split_size (tuple(int)): Height and Width of spatial window.
        expansion_factor (float): Ratio of ffn hidden dim to embedding dim.
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        drop (float): Dropout rate. Default: 0
        attn_drop(float): Attention dropout rate. Default: 0
        drop_paths (float | None): Stochastic depth rate.
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm
        depth (int): Number of dual aggregation Transformer blocks in residual group.
        use_chk (bool): Whether to use checkpointing to save memory.
        resi_connection: The convolutional block before residual connection. '1conv'/'3conv'
    """

    def __init__(
        self,
        dim,
        reso,
        num_heads,
        split_size=[2, 4],
        expansion_factor=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_paths=None,
        norm_layer=nn.LayerNorm,
        depth=2,
        use_chk=False,
        resi_connection="1conv",
        rg_idx=0,
        regional_compile=False,
        attn_type="swin",
        natten_kernel=11,
        natten_dilation=(1, 3),
    ):
        super().__init__()
        self.use_chk = use_chk
        self.reso = reso
        self.regional_compile = regional_compile

        self.blocks = nn.ModuleList()
        for i in range(depth):
            datb = DATB(
                dim=dim,
                num_heads=num_heads,
                reso=reso,
                split_size=split_size,
                shift_size=[split_size[0] // 2, split_size[1] // 2],
                expansion_factor=expansion_factor,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_paths[i],  # type: ignore
                norm_layer=norm_layer,
                rg_idx=rg_idx,
                b_idx=i,
                attn_type=attn_type,
                natten_kernel=natten_kernel,
                natten_dilation=natten_dilation,
            )

            # Don't apply torch.compile here - it will be done after state dict loading

            self.blocks.append(datb)

        if resi_connection == "1conv":
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1, padding_mode="reflect")
        elif resi_connection == "3conv":
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1, padding_mode="reflect"),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1, padding_mode="reflect"),
            )

        # Post-residual RMSNorm: bounds residual stream magnitude without hard
        # clipping. Unweighted — next block's norm1/norm2 (LayerNorm) renormalize
        # before any quantized linear layer, and learned weight here would create
        # the same dead-channel degeneracy (measured 3.4×10^13 block DR).
        self.post_norm = nn.RMSNorm(dim, elementwise_affine=False)

    def forward(self, x, x_size):
        """
        Input: x: (B, H*W, C), x_size: (H, W)
        Output: x: (B, H*W, C)
        """
        H, W = x_size
        res = x
        for blk in self.blocks:
            if self.use_chk:
                x = checkpoint.checkpoint(
                    blk, x, x_size, use_reentrant=False,
                )
            else:
                x = blk(x, x_size)
        x = x.view(x.shape[0], H, W, -1).permute(0, 3, 1, 2)
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.post_norm(res + x)

        return x


# ── Multi-scale + HR refinement modules ──────────────────────


class SeqDownsample(nn.Module):
    """Spatial 2× downsample in sequence space: (B, H*W, C) → (B, H/2*W/2, C).

    PixelUnshuffle is lossless (each 2×2 block → 4 channels), then Linear
    compresses 4C → C to keep embed_dim constant across resolution levels.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.norm(x)
        x = x.view(x.shape[0], H, W, -1).permute(0, 3, 1, 2)
        x = F.pixel_unshuffle(x, 2)  # (B, 4C, H/2, W/2)
        x = x.flatten(2).transpose(1, 2)
        return self.proj(x)  # (B, H/2*W/2, C)


class SeqUpsample(nn.Module):
    """Spatial 2× upsample in sequence space: (B, H*W, C) → (B, 4*H*W, C).

    Linear expands C → 4C, then PixelShuffle rearranges channels → spatial.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, 4 * dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.norm(x)
        x = self.proj(x)  # (B, H*W, 4C)
        x = x.view(x.shape[0], H, W, -1).permute(0, 3, 1, 2)
        x = F.pixel_shuffle(x, 2)  # (B, C, 2H, 2W)
        return x.flatten(2).transpose(1, 2)


class HRRefine(nn.Module):
    """Lightweight residual refinement in HR space after PixelShuffle upsampling.

    Each block: Conv3×3 → LeakyReLU → Conv3×3 with residual skip.
    Operates on (B, num_feat, H_hr, W_hr) at the upsampled resolution.
    """

    def __init__(self, num_feat: int, n_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(num_feat, num_feat, 3, 1, 1, padding_mode="reflect"),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(num_feat, num_feat, 3, 1, 1, padding_mode="reflect"),
            ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = x + blk(x)
        return x


class Upsample(nn.Sequential):
    """Upsample module.
    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1,
                                   padding_mode="reflect"))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1,
                               padding_mode="reflect"))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(
                f"scale {scale} is not supported. Supported scales: 2^n and 3."
            )
        super().__init__(*m)


class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """

    def __init__(self, scale, num_feat, num_out_ch, input_resolution):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale**2) * num_out_ch, 3, 1, 1,
                           padding_mode="reflect"))
        m.append(nn.PixelShuffle(scale))
        super().__init__(*m)

    def flops(self):
        h, w = self.input_resolution
        flops = h * w * self.num_feat * 3 * 9
        return flops


class DAT(nn.Module):
    """Dual Aggregation Transformer
    Args:
        img_size (int): Input image size. Default: 64
        in_chans (int): Number of input image channels. Default: 3
        embed_dim (int): Patch embedding dimension. Default: 180
        depths (tuple(int)): Depth of each residual group (number of DATB in each RG).
        split_size (tuple(int)): Height and Width of spatial window.
        num_heads (tuple(int)): Number of attention heads in different residual groups.
        expansion_factor (float): Ratio of ffn hidden dim to embedding dim. Default: 4
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        drop_rate (float): Dropout rate. Default: 0
        attn_drop_rate (float): Attention dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm
        use_chk (bool): Whether to use checkpointing to save memory.
        upscale: Upscale factor. 2/3/4 for image SR
        img_range: Image range. 1. or 255.
        resi_connection: The convolutional block before residual connection. '1conv'/'3conv'
    """

    def __init__(
        self,
        *,
        img_size=64,
        in_chans=3,
        embed_dim=180,
        split_size=[2, 4],
        depth=[2, 2, 2, 2],
        num_heads=[2, 2, 2, 2],
        expansion_factor=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        use_chk=False,
        upscale=2,
        img_range=1.0,
        resi_connection="1conv",
        upsampler="pixelshuffle",
        regional_compile=False,
        # Multi-scale body
        multiscale=False,
        ms_enc_groups=2,
        ms_dec_groups=2,
        # HR-space refinement
        hr_refine_blocks=0,
        # Attention type: "swin" (shifted window) or "natten" (neighborhood via flex_attention)
        attn_type="swin",
        natten_kernel=11,
        natten_dilation=None,
    ):
        super().__init__()

        if natten_dilation is None:
            natten_dilation = (1, 3)
        else:
            natten_dilation = tuple(natten_dilation)

        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            mean = torch.zeros(1, 1, 1, 1)
        self.register_buffer('mean', mean)
        self.upscale = upscale
        self.upsampler = upsampler

        # ------------------------- 1, Shallow Feature Extraction ------------------------- #
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1,
                                     padding_mode="reflect")

        # ------------------------- 2, Deep Feature Extraction ------------------------- #
        self.num_layers = len(depth)
        self.use_chk = use_chk
        self.regional_compile = regional_compile
        self.num_features = self.embed_dim = (
            embed_dim  # num_features for consistency with other models
        )
        heads = num_heads

        self.before_RG = nn.Sequential(
            _FlattenHW(), nn.LayerNorm(embed_dim),
        )

        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depth))
        ]  # stochastic depth decay rule

        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            layer = ResidualGroup(
                dim=embed_dim,
                num_heads=heads[i],
                reso=img_size,
                split_size=split_size,
                expansion_factor=expansion_factor,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_paths=dpr[sum(depth[:i]) : sum(depth[: i + 1])],
                norm_layer=norm_layer,
                depth=depth[i],
                use_chk=use_chk,
                resi_connection=resi_connection,
                rg_idx=i,
                regional_compile=regional_compile,
                attn_type=attn_type,
                natten_kernel=natten_kernel,
                natten_dilation=natten_dilation,
            )
            self.layers.append(layer)

        # Multi-scale body: 2-level U-shape (enc@1× → bottleneck@0.5× → dec@1×)
        self.multiscale = multiscale
        if multiscale:
            self.n_enc = ms_enc_groups
            self.n_bot = self.num_layers - ms_enc_groups - ms_dec_groups
            self.n_dec = ms_dec_groups
            assert self.n_bot > 0, (
                f"Not enough groups for bottleneck: {self.num_layers} total, "
                f"{ms_enc_groups} enc + {ms_dec_groups} dec = "
                f"{ms_enc_groups + ms_dec_groups} ≥ {self.num_layers}"
            )
            self.downsample_body = SeqDownsample(embed_dim)
            self.upsample_body = SeqUpsample(embed_dim)

        # Feature aggregation (SwinIR-style): fuse all group outputs via 1×1 conv.
        # Gives the model direct access to every group's features — early groups
        # capture texture/edges, late groups capture semantics. The linear learns
        # the optimal blend. Also provides a gradient highway from loss → each group.
        self.feature_fusion = nn.Linear(self.num_layers * embed_dim, embed_dim)

        self.norm = norm_layer(embed_dim)
        # build the last conv layer in deep feature extraction
        if resi_connection == "1conv":
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1,
                                             padding_mode="reflect")
        elif resi_connection == "3conv":
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1,
                          padding_mode="reflect"),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1,
                          padding_mode="reflect"),
            )

        # ------------------------- 3, Reconstruction ------------------------- #
        if self.upsampler == "pixelshuffle":
            # for classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1,
                          padding_mode="reflect"),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
            )
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1,
                                       padding_mode="reflect")
            # HR-space refinement after PixelShuffle
            self.hr_refine = (
                HRRefine(num_feat, hr_refine_blocks)
                if hr_refine_blocks > 0 else None
            )
        elif self.upsampler == "pixelshuffledirect":
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(
                upscale, embed_dim, num_out_ch, (img_size, img_size)
            )

        self.apply(self._init_weights)
        # No GPT-2 scaled init on proj/fc2: sandwich RMSNorm normalizes each
        # sub-layer output to unit RMS, so weight magnitude doesn't affect the
        # residual stream. Layer_scale=1e-4 directly controls increment size.

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # Kaiming uniform (PyTorch default): variance-preserving per fan_in.
            # Data is [0,1] RGB; before_RG LayerNorm normalizes to unit variance
            # before transformer blocks, so input scale is irrelevant here.
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(
            m, (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d)
        ):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward_features(self, x):
        _, _, H_orig, W_orig = x.shape

        # Multiscale path uses pixel_unshuffle(2) which requires even spatial dims.
        # Pad if needed and crop after processing.
        pad_ms_h = (H_orig % 2) if self.multiscale else 0
        pad_ms_w = (W_orig % 2) if self.multiscale else 0
        if pad_ms_h or pad_ms_w:
            x = F.pad(x, (0, pad_ms_w, 0, pad_ms_h), mode="reflect")
        H = H_orig + pad_ms_h
        W = W_orig + pad_ms_w

        x = self.before_RG(x)  # (B, H*W, C)
        group_outputs: list[torch.Tensor] = []

        if self.multiscale:
            # ── Encoder: full resolution ──
            for layer in self.layers[: self.n_enc]:
                x = layer(x, (H, W))
                group_outputs.append(x)
            skip = x

            # ── Downsample → bottleneck at half resolution ──
            x = self.downsample_body(x, H, W)
            H2, W2 = H // 2, W // 2
            for layer in self.layers[self.n_enc : self.n_enc + self.n_bot]:
                x = layer(x, (H2, W2))
                group_outputs.append(x)

            # ── Upsample + skip → decoder at full resolution ──
            x = self.upsample_body(x, H2, W2)
            x = x + skip
            for layer in self.layers[self.n_enc + self.n_bot :]:
                x = layer(x, (H, W))
                group_outputs.append(x)

            # Upsample bottleneck outputs for feature fusion (bilinear)
            fused: list[torch.Tensor] = []
            for i, out in enumerate(group_outputs):
                if self.n_enc <= i < self.n_enc + self.n_bot:
                    out = out.view(out.shape[0], H2, W2, -1).permute(0, 3, 1, 2)
                    out = F.interpolate(
                        out, size=(H, W), mode="bilinear", align_corners=False,
                    )
                    out = out.flatten(2).transpose(1, 2)
                fused.append(out)
            x = self.feature_fusion(torch.cat(fused, dim=-1))
        else:
            # ── Original flat path (backward compatible) ──
            for layer in self.layers:
                x = layer(x, (H, W))
                group_outputs.append(x)
            x = self.feature_fusion(torch.cat(group_outputs, dim=-1))

        x = self.norm(x)
        x = x.view(x.shape[0], H, W, -1).permute(0, 3, 1, 2)
        # Crop multiscale padding to return original spatial dims
        if pad_ms_h or pad_ms_w:
            x = x[:, :, :H_orig, :W_orig]
        return x

    # Key prefixes for new modules that may be absent in old checkpoints
    _NEW_MODULE_PREFIXES = ("downsample_body.", "upsample_body.", "hr_refine.", "feature_fusion.")
    # Substrings for new parameters added to existing modules
    _NEW_PARAM_SUBSTRINGS = (
        ".gate_norm.", ".act.gain", ".pre_fc2_norm.",
        ".layer_scale_attn", ".layer_scale_ffn",
        ".norm_attn_out.", ".norm_ffn_out.", ".post_norm.",
    )

    @classmethod
    def _is_new_key(cls, k: str) -> bool:
        """Check if a state_dict key belongs to a module added after the base architecture."""
        return (
            k.startswith(cls._NEW_MODULE_PREFIXES)
            or any(s in k for s in cls._NEW_PARAM_SUBSTRINGS)
        )

    def load_state_dict(self, state_dict, strict=True):
        """Backward-compatible load: tolerates missing attn_mask buffers,
        mean buffer, and new modules/params from old checkpoints."""
        # Inject missing mean buffer from current model
        if 'mean' not in state_dict and hasattr(self, 'mean'):
            state_dict = dict(state_dict)
            state_dict['mean'] = self.mean

        # Detect which expected keys are absent
        model_keys = set(self.state_dict().keys())
        missing_attn_masks = any(
            'attn_mask_' in k and k not in state_dict for k in model_keys
        )
        missing_new_modules = any(
            self._is_new_key(k) and k not in state_dict
            for k in model_keys
        )

        if (missing_attn_masks or missing_new_modules) and strict:
            missing_keys, unexpected_keys = super().load_state_dict(
                state_dict, strict=False,
            )
            # Warn about unexpected keys (checkpoint has keys not in model)
            if unexpected_keys:
                logger.warning(
                    "Checkpoint has %d unexpected keys (ignored): %s",
                    len(unexpected_keys), unexpected_keys[:10],
                )
            # Partition missing keys into tolerable vs fatal
            tolerable = {
                k for k in missing_keys
                if 'attn_mask_' in k or self._is_new_key(k)
            }
            fatal = [k for k in missing_keys if k not in tolerable]
            if fatal:
                raise RuntimeError(f"Missing required keys in state_dict: {fatal}")
            if missing_new_modules:
                logger.warning(
                    "Old checkpoint — new modules use random init "
                    "(fine-tune recommended): %s",
                    [k for k in missing_keys if self._is_new_key(k)],
                )
            return missing_keys, unexpected_keys

        return super().load_state_dict(state_dict, strict=strict)

    def forward(self, x):
        """
        Input: x: (B, C, H, W)
        """
        # Ensure mean is same dtype as input for numerical equivalence
        # Using .to(x.dtype) instead of type_as for torch.compile compatibility
        mean = self.mean.to(x.dtype)
        x = (x - mean) * self.img_range

        if self.upsampler == "pixelshuffle":
            # for image SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.conv_before_upsample(x)
            x = self.upsample(x)
            if self.hr_refine is not None:
                x = self.hr_refine(x)
            x = self.conv_last(x)
        elif self.upsampler == "pixelshuffledirect":
            # for lightweight SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.upsample(x)

        x = x / self.img_range + mean
        # Training: raw output — losses see actual error magnitude, full gradient
        # flow even for out-of-range predictions. Pixel/perceptual losses naturally
        # push toward [0, 1] targets.
        # Inference: clamp guarantees valid [0, 1] RGB for downstream consumers.
        if not self.training:
            x = x.clamp(0.0, 1.0)
        return x

    def apply_regional_compilation(self):
        """Apply regional compilation to attention and FFN modules after state dict is loaded."""
        if not self.regional_compile:
            return

        # Ensure model is in eval mode before compilation
        self.eval()

        logger.info("Applying regional compilation to DAT modules...")

        compile_options = {
            "mode": "max-autotune-no-cudagraphs",
            "fullgraph": False,
            "dynamic": True,  # Enable dynamic shapes for H, W dimensions
        }

        for layer in self.layers:
            for i, blk in enumerate(layer.blocks):
                # Compile attention modules
                blk.attn = torch.compile(blk.attn, **compile_options)
                # Compile FFN modules
                blk.ffn = torch.compile(blk.ffn, **compile_options)

        logger.info("Regional compilation applied successfully.")
