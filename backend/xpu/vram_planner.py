"""
Arc-Forge VRAM Planner & Stage Isolator
=======================================
Deterministic execution planner for low-VRAM Intel Arc GPUs and big-image
generation (2K-4K+). Computes whether to enforce strict stage isolation,
block offload, tiled VAE, tiled denoising, and quantization tier before a
generation begins.
"""

from dataclasses import dataclass, field, asdict
import gc
from typing import Any, List, Optional


_STAGE_ISOLATED_ARCHS = {"flux", "chroma", "z_image", "moss_image", "sd35"}


@dataclass
class GenerationPlan:
    arch: str
    width: int
    height: int
    profile: str
    free_vram_mb: float
    total_vram_mb: float
    stage_isolation: bool
    block_offload: bool
    tiled_vae: str  # "off" | "single_pass" | "three_pass"
    vae_tile_size: int
    tiled_diffusion: bool
    diffusion_tile_size: int
    recommended_quant: str  # "q4" | "fp8" | "fp16"
    risk_level: str  # "safe" | "tight" | "high"
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _estimate_activations_mb(arch: str, width: int, height: int, tiled_diffusion: bool) -> float:
    eff_w = min(width, 1024) if tiled_diffusion else width
    eff_h = min(height, 1024) if tiled_diffusion else height
    megapixels = (eff_w * eff_h) / (1024.0 * 1024.0)
    base = 1200.0 if arch in _STAGE_ISOLATED_ARCHS or arch == "sdxl" else 650.0
    return base * max(0.35, megapixels)


def plan_generation(
    free_vram_mb: float,
    total_vram_mb: float,
    arch: str,
    model_size_mb: float,
    width: int,
    height: int,
    profile: str = "auto",
) -> GenerationPlan:
    """
    Compute a deterministic memory/tiling plan for an upcoming generation.
    """
    arch_norm = (arch or "unknown").lower()
    profile_norm = (profile or "auto").lower()
    reasons: List[str] = []

    is_big_image = max(width, height) >= 1536 or (width * height) >= (1536 * 1536)
    tiled_diffusion = is_big_image or profile_norm == "big_image"
    diffusion_tile_size = 768 if arch_norm == "sd15" else 1024
    if tiled_diffusion:
        reasons.append(f"Tiled diffusion enabled ({diffusion_tile_size}px tiles) for {width}x{height}")

    # Strict stage isolation: never co-locate Text Encoder + Denoiser + VAE
    stage_isolation = (
        arch_norm in _STAGE_ISOLATED_ARCHS
        or total_vram_mb < 10500
        or free_vram_mb < 9000
        or profile_norm in ("low_vram", "big_image")
    )
    if profile_norm == "speed" and arch_norm in ("sd15", "sdxl") and free_vram_mb >= 10000 and not is_big_image:
        stage_isolation = False

    if stage_isolation:
        reasons.append("Stage isolation active: Text Encoder -> Denoiser -> VAE run sequentially")

    # Quantization recommendation
    if arch_norm in _STAGE_ISOLATED_ARCHS:
        if total_vram_mb <= 13000 or profile_norm == "low_vram":
            recommended_quant = "q4"
        else:
            recommended_quant = "fp8"
    elif model_size_mb > 4500 and total_vram_mb <= 10500:
        recommended_quant = "fp8"
    else:
        recommended_quant = "fp16"

    # Block offload decision
    est_activations = _estimate_activations_mb(arch_norm, width, height, tiled_diffusion)
    effective_budget = free_vram_mb * 0.85
    block_offload = (
        profile_norm in ("low_vram", "big_image")
        or (model_size_mb + est_activations) > effective_budget
    )
    if block_offload:
        reasons.append(
            f"Block offload enabled (model {model_size_mb:.0f}MB + act {est_activations:.0f}MB > {effective_budget:.0f}MB budget)"
        )

    # Tiled VAE decision
    if is_big_image or free_vram_mb < 9500 or profile_norm in ("low_vram", "big_image") or max(width, height) > 1024:
        tiled_vae = "single_pass"
        if free_vram_mb < 3500:
            vae_tile_size = 32
        elif free_vram_mb < 6500:
            vae_tile_size = 48
        else:
            vae_tile_size = 64
        reasons.append(f"Single-pass tiled VAE ({vae_tile_size} latent tile)")
    else:
        tiled_vae = "off"
        vae_tile_size = 64

    # Risk assessment
    if free_vram_mb < 4096 or (model_size_mb > total_vram_mb * 1.5 and not block_offload):
        risk_level = "high"
    elif (model_size_mb + est_activations) > free_vram_mb or is_big_image:
        risk_level = "tight"
    else:
        risk_level = "safe"

    return GenerationPlan(
        arch=arch_norm,
        width=width,
        height=height,
        profile=profile_norm,
        free_vram_mb=round(free_vram_mb, 1),
        total_vram_mb=round(total_vram_mb, 1),
        stage_isolation=stage_isolation,
        block_offload=block_offload,
        tiled_vae=tiled_vae,
        vae_tile_size=vae_tile_size,
        tiled_diffusion=tiled_diffusion,
        diffusion_tile_size=diffusion_tile_size,
        recommended_quant=recommended_quant,
        risk_level=risk_level,
        reasons=reasons,
    )


class StageIsolator:
    """
    Helper to evict one inference stage completely from XPU VRAM before
    loading the next stage (Text Encoder -> Denoiser -> VAE).
    """

    @staticmethod
    def evict_module(module: Optional[Any]) -> None:
        if module is None:
            return
        try:
            if hasattr(module, "_xpu_block_manager"):
                module._xpu_block_manager.offload_all()
        except Exception:
            pass
        try:
            if hasattr(module, "to"):
                module.to("cpu")
        except Exception:
            pass
        StageIsolator.flush_vram()

    @staticmethod
    def flush_vram() -> None:
        try:
            from backend import memory_management

            memory_management.soft_empty_cache(True)
        except Exception:
            pass
        gc.collect()
