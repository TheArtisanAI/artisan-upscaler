#!/usr/bin/env python3
"""Artisan Upscaler — 4× super-resolution inference.

Handles images of any size via tiled inference with Hann window blending.

Usage:
    # Single image
    python inference.py weights/artisan_upscaler_bf16.safetensors input.png -o output.png

    # Directory of images
    python inference.py weights/artisan_upscaler_bf16.safetensors input_dir/ -o output_dir/

    # Custom tile size (for VRAM-constrained GPUs)
    python inference.py weights/artisan_upscaler_bf16.safetensors input.png --tile 96 --overlap 24

    # FP32 precision (slightly higher quality, slower)
    python inference.py weights/artisan_upscaler_bf16.safetensors input.png --precision fp32
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.io import read_image, write_png

from config import DATConfig
from DAT import DAT

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def load_model(
    weights_path: Path,
    device: torch.device,
    precision: str = "bf16",
) -> torch.nn.Module:
    """Load DAT model from safetensors weights."""
    from safetensors.torch import load_file

    cfg = DATConfig(
        attn_type="natten",
        multiscale=True,
        hr_refine_blocks=2,
        use_chk=False,
    )
    model = DAT(
        img_size=cfg.img_size,
        in_chans=cfg.in_chans,
        embed_dim=cfg.embed_dim,
        split_size=cfg.split_size,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        expansion_factor=cfg.expansion_factor,
        qkv_bias=cfg.qkv_bias,
        drop_path_rate=cfg.drop_path_rate,
        upscale=cfg.upscale,
        img_range=cfg.img_range,
        upsampler=cfg.upsampler,
        resi_connection=cfg.resi_connection,
        attn_type=cfg.attn_type,
        natten_kernel=cfg.natten_kernel,
        natten_dilation=cfg.natten_dilation,
        use_chk=cfg.use_chk,
        multiscale=cfg.multiscale,
        ms_enc_groups=cfg.ms_enc_groups,
        ms_dec_groups=cfg.ms_dec_groups,
        hr_refine_blocks=cfg.hr_refine_blocks,
    )

    sd = load_file(str(weights_path), device="cpu")
    model.load_state_dict(sd, strict=False)
    log.info("Loaded %d tensors from %s", len(sd), weights_path.name)

    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    model = model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
    model.eval()
    return model


@torch.no_grad()
def tile_forward(
    model: torch.nn.Module,
    lr: torch.Tensor,
    tile_size: int = 128,
    overlap: int = 32,
) -> torch.Tensor:
    """4x super-resolution with Hann-window tiled inference.

    Handles images of any size. Small images (<=tile_size) run in a single pass.
    Larger images are split into overlapping tiles, each upscaled independently,
    then blended with a Hann window for seamless output.
    """
    scale: int = model.upscale  # type: ignore[attr-defined]
    _, _, h, w = lr.shape

    if h <= tile_size and w <= tile_size:
        return model(lr).clamp(0, 1)

    lr_padded = F.pad(lr, [overlap] * 4, mode="replicate")
    ph, pw = lr_padded.shape[2], lr_padded.shape[3]

    if ph <= tile_size and pw <= tile_size:
        sr = model(lr_padded)
        c = overlap * scale
        return sr[:, :, c:c + h * scale, c:c + w * scale].clamp(0, 1)

    stride = max(tile_size - overlap, 1)
    sr_tile = tile_size * scale
    out_h, out_w = ph * scale, pw * scale

    output = lr.new_zeros(1, 3, out_h, out_w)
    weight = lr.new_zeros(1, 1, out_h, out_w)

    hann_1d = torch.hann_window(sr_tile, device=lr.device, dtype=lr.dtype)
    hann_2d = (hann_1d[None, :] * hann_1d[:, None]).unsqueeze(0).unsqueeze(0)

    h_starts = list(range(0, max(1, ph - tile_size + 1), stride))
    if h_starts[-1] + tile_size < ph:
        h_starts.append(ph - tile_size)
    w_starts = list(range(0, max(1, pw - tile_size + 1), stride))
    if w_starts[-1] + tile_size < pw:
        w_starts.append(pw - tile_size)

    n_tiles = len(h_starts) * len(w_starts)
    log.info("Tiling: %d*%d LR -> %d tiles (%d*%d, overlap=%d)",
             h, w, n_tiles, tile_size, tile_size, overlap)

    for top in h_starts:
        for left in w_starts:
            tile = lr_padded[:, :, top:top + tile_size, left:left + tile_size]
            sr = model(tile)
            ot, ol = top * scale, left * scale
            output[:, :, ot:ot + sr_tile, ol:ol + sr_tile] += sr * hann_2d
            weight[:, :, ot:ot + sr_tile, ol:ol + sr_tile] += hann_2d

    output = output / weight.clamp(min=1e-8)
    c = overlap * scale
    return output[:, :, c:c + h * scale, c:c + w * scale].clamp(0, 1)


def load_image(path: Path, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Load image as (1, 3, H, W) tensor in [0, 1], channels_last."""
    img = read_image(str(path)).to(device=device, dtype=dtype) / 255.0
    if img.shape[0] == 1:
        img = img.expand(3, -1, -1)
    elif img.shape[0] == 4:
        img = img[:3]
    return img.unsqueeze(0).to(memory_format=torch.channels_last)


def save_image(tensor: torch.Tensor, path: Path) -> None:
    """Save (1, 3, H, W) tensor in [0, 1] as PNG."""
    img = (tensor[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    write_png(img, str(path))


def process_image(
    model: torch.nn.Module,
    input_path: Path,
    output_path: Path,
    tile_size: int,
    overlap: int,
    dtype: torch.dtype,
    device: torch.device,
) -> float:
    """Upscale a single image. Returns processing time in seconds."""
    lr = load_image(input_path, device, dtype)
    _, _, h, w = lr.shape

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.amp.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
        sr = tile_forward(model, lr, tile_size, overlap)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    save_image(sr, output_path)
    log.info(
        "%s: %d*%d -> %d*%d (%.2fs)",
        input_path.name, w, h, w * 4, h * 4, elapsed,
    )
    return elapsed


def main():
    parser = argparse.ArgumentParser(
        description="Artisan Upscaler -- 4x super-resolution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("weights", type=Path, help="Model weights (.safetensors)")
    parser.add_argument("input", type=Path, help="Input image or directory")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output path (default: input_4x.png or output_dir/)")
    parser.add_argument("--tile", type=int, default=128,
                        help="LR tile size (default: 128, produces 512px HR tiles)")
    parser.add_argument("--overlap", type=int, default=32,
                        help="Tile overlap (default: 32)")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16",
                        help="Inference precision (default: bf16)")
    parser.add_argument("--device", default="cuda", help="Device (default: cuda)")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the model (slower startup, faster per-image)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.weights.exists():
        log.error("Weights not found: %s", args.weights)
        sys.exit(1)

    device = torch.device(args.device)
    dtype = torch.float32 if args.precision == "fp32" else torch.bfloat16

    model = load_model(args.weights, device, args.precision)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("Model: %.1fM params, %s, %s", n_params, args.precision, device)

    if args.compile:
        log.info("Compiling model (this takes a few minutes)...")
        model = torch.compile(model, mode="max-autotune-no-cudagraphs")

    if args.input.is_dir():
        files = sorted(
            f for f in args.input.iterdir()
            if f.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            log.error("No images found in %s", args.input)
            sys.exit(1)

        out_dir = args.output or args.input.parent / f"{args.input.name}_4x"
        out_dir.mkdir(parents=True, exist_ok=True)

        total_time = 0.0
        for f in files:
            out_path = out_dir / f"{f.stem}_4x.png"
            total_time += process_image(model, f, out_path, args.tile, args.overlap, dtype, device)

        log.info("Processed %d images in %.1fs (%.2fs avg)",
                 len(files), total_time, total_time / len(files))
    else:
        if not args.input.exists():
            log.error("Input not found: %s", args.input)
            sys.exit(1)

        if args.output is None:
            out_path = args.input.parent / f"{args.input.stem}_4x.png"
        else:
            out_path = args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)

        process_image(model, args.input, out_path, args.tile, args.overlap, dtype, device)


if __name__ == "__main__":
    main()
