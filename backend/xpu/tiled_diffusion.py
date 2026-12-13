"""
Arc-Forge Native Tiled Diffusion (Big Images)
=============================================
Mixture-of-Diffusers latent-space tiled denoising helper for 2K-4K+ image
generation on 8GB-12GB Intel Arc GPUs.
"""

import math
from typing import Callable, List, Tuple
import torch


def compute_tile_grid(
    latent_h: int,
    latent_w: int,
    tile_h: int,
    tile_w: int,
    overlap: int,
) -> List[Tuple[int, int, int, int]]:
    """
    Compute overlapping (y0, y1, x0, x1) tile slices covering (latent_h, latent_w).
    """
    tile_h = min(tile_h, latent_h)
    tile_w = min(tile_w, latent_w)
    stride_h = max(1, tile_h - overlap)
    stride_w = max(1, tile_w - overlap)

    ys = list(range(0, max(1, latent_h - tile_h + 1), stride_h))
    if not ys or ys[-1] + tile_h < latent_h:
        ys.append(max(0, latent_h - tile_h))

    xs = list(range(0, max(1, latent_w - tile_w + 1), stride_w))
    if not xs or xs[-1] + tile_w < latent_w:
        xs.append(max(0, latent_w - tile_w))

    tiles = []
    for y0 in ys:
        for x0 in xs:
            tiles.append((y0, y0 + tile_h, x0, x0 + tile_w))
    return tiles


def make_cosine_weight(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """2D smooth raised-cosine blending mask to eliminate tile seams."""
    wy = 0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, h, device=device, dtype=torch.float32)))
    # Clamp minimum edge weight away from 0 so corners never divide by zero
    wy = wy.clamp(min=0.05)
    wx = 0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, w, device=device, dtype=torch.float32)))
    wx = wx.clamp(min=0.05)
    mask = torch.outer(wy, wx).unsqueeze(0).unsqueeze(0)
    return mask.to(dtype=dtype)


def tiled_denoise_step(
    latent: torch.Tensor,
    denoise_tile_fn: Callable[[torch.Tensor, Tuple[int, int, int, int]], torch.Tensor],
    tile_latent_size: int = 128,
    overlap: int = 16,
) -> torch.Tensor:
    """
    Run `denoise_tile_fn(tile_latent, (y0, y1, x0, x1))` over overlapping latent
    tiles and blend outputs smoothly.
    """
    _, _, lh, lw = latent.shape
    if lh <= tile_latent_size and lw <= tile_latent_size:
        return denoise_tile_fn(latent, (0, lh, 0, lw))

    tiles = compute_tile_grid(lh, lw, tile_latent_size, tile_latent_size, overlap)
    accum = torch.zeros_like(latent, dtype=torch.float32)
    weights = torch.zeros((1, 1, lh, lw), device=latent.device, dtype=torch.float32)

    for y0, y1, x0, x1 in tiles:
        tile_in = latent[:, :, y0:y1, x0:x1]
        tile_out = denoise_tile_fn(tile_in, (y0, y1, x0, x1)).float()
        w_mask = make_cosine_weight(y1 - y0, x1 - x0, latent.device, torch.float32)
        accum[:, :, y0:y1, x0:x1] += tile_out * w_mask
        weights[:, :, y0:y1, x0:x1] += w_mask

    return (accum / weights.clamp(min=1e-6)).to(dtype=latent.dtype)
