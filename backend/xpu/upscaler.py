"""
Arc-Forge Tiled Neural Upscaler (Spandrel + XPU)
================================================
Upscales images (e.g. 1024 -> 2048/4096) in overlapping feathered tiles so
even 4x ESRGAN/SwinIR models fit comfortably within 8GB-12GB Arc VRAM.
Falls back cleanly to high-quality Lanczos if no neural model is selected.
"""

import math
import os
from typing import Dict, List, Optional, Tuple
from PIL import Image


def compute_image_tile_grid(
    height: int,
    width: int,
    tile_size: int = 384,
    overlap: int = 32,
) -> List[Tuple[int, int, int, int]]:
    """Compute overlapping (y0, y1, x0, x1) pixel tiles covering (height, width)."""
    th = min(tile_size, height)
    tw = min(tile_size, width)
    sh = max(1, th - overlap)
    sw = max(1, tw - overlap)

    ys = list(range(0, max(1, height - th + 1), sh))
    if not ys or ys[-1] + th < height:
        ys.append(max(0, height - th))

    xs = list(range(0, max(1, width - tw + 1), sw))
    if not xs or xs[-1] + tw < width:
        xs.append(max(0, width - tw))

    return [(y0, y0 + th, x0, x0 + tw) for y0 in ys for x0 in xs]


def scan_upscalers(models_dir: str) -> List[Dict[str, str]]:
    """Discover neural upscaler checkpoints under models/{Upscale,ESRGAN,SwinIR}."""
    results: List[Dict[str, str]] = []
    for sub in ("Upscale", "ESRGAN", "SwinIR"):
        d = os.path.join(models_dir, sub)
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for fn in sorted(files):
                if fn.lower().endswith((".pth", ".pt", ".safetensors")):
                    full = os.path.join(root, fn)
                    results.append(
                        {
                            "name": os.path.splitext(fn)[0],
                            "filename": fn,
                            "path": full,
                            "size_mb": round(os.path.getsize(full) / (1024 * 1024), 1),
                        }
                    )
    return results


def upscale_image_tiled(
    pil_img: Image.Image,
    model_path: Optional[str] = None,
    scale: float = 2.0,
    tile_size: int = 384,
    overlap: int = 32,
) -> Image.Image:
    """
    Upscale `pil_img` by `scale` using a Spandrel neural model in XPU tiles,
    or Lanczos when `model_path` is omitted.
    """
    rgb = pil_img.convert("RGB")
    target_w = max(1, int(round(rgb.size[0] * float(scale))))
    target_h = max(1, int(round(rgb.size[1] * float(scale))))
    if not model_path:
        return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

    import numpy as np
    import spandrel
    import torch
    from backend import memory_management
    from backend.utils import load_torch_file
    from backend.xpu.vram_planner import StageIsolator

    device = memory_management.get_torch_device()
    dtype = torch.float16 if device.type == "xpu" else torch.float32

    try:
        sd = load_torch_file(model_path, safe_load=True)
    except Exception:
        sd = load_torch_file(model_path, safe_load=False)
    descriptor = spandrel.ModelLoader().load_from_state_dict(sd)
    model = descriptor.model.eval().to(device=device, dtype=dtype)
    if device.type == "xpu":
        model = model.to(memory_format=torch.channels_last)
    model_scale = int(getattr(descriptor, "scale", 2))

    arr = np.array(rgb).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W] on CPU
    _, _, h, w = tensor.shape
    out_h, out_w = h * model_scale, w * model_scale

    accum = torch.zeros((1, 3, out_h, out_w), dtype=torch.float32)
    weights = torch.zeros((1, 1, out_h, out_w), dtype=torch.float32)

    tiles = compute_image_tile_grid(h, w, tile_size=tile_size, overlap=overlap)
    mask_cache = {}
    try:
        with torch.inference_mode():
            for y0, y1, x0, x1 in tiles:
                t_in = tensor[:, :, y0:y1, x0:x1].to(device=device, dtype=dtype)
                if device.type == "xpu":
                    t_in = t_in.to(memory_format=torch.channels_last)
                t_out = model(t_in).float().cpu()
                oy0, oy1 = y0 * model_scale, y1 * model_scale
                ox0, ox1 = x0 * model_scale, x1 * model_scale

                th, tw = oy1 - oy0, ox1 - ox0
                w_mask = mask_cache.get((th, tw))
                if w_mask is None:
                    wy = (0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, th)))).clamp(min=0.05)
                    wx = (0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, tw)))).clamp(min=0.05)
                    w_mask = torch.outer(wy, wx).unsqueeze(0).unsqueeze(0)
                    mask_cache[(th, tw)] = w_mask

                accum[:, :, oy0:oy1, ox0:ox1] += t_out * w_mask
                weights[:, :, oy0:oy1, ox0:ox1] += w_mask
    finally:
        StageIsolator.evict_module(model)

    out_np = (accum / weights.clamp(min=1e-6)).squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy()
    out_img = Image.fromarray((out_np * 255.0).round().astype(np.uint8))
    if abs(float(scale) - float(model_scale)) > 1e-3:
        out_img = out_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return out_img
