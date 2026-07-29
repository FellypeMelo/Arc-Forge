"""
Arc-Forge GPU Configurations
============================
Optimal settings for Intel Arc GPU models
"""

from typing import Optional


# Arc GPU configurations with optimal defaults
# Format: model -> {vram_gb, vram_mode, vae_tiled, inference_memory_mb}
ARC_GPU_CONFIGS = {
    # =========================================
    # B-series (Battlemage) - 2024+
    # =========================================
    "B580": {
        "vram_gb": 12,
        "vram_mode": "normal",
        "vae_tiled": True,  # FORCE TRUE: 12GB insufficient for High-Res VAE Encode
        "inference_memory_mb": 1280,
        "description": "Intel Arc B580 - Great for SDXL",
    },
    "B570": {
        "vram_gb": 10,
        "vram_mode": "normal",
        "vae_tiled": True,  # Enable for safety with 10GB
        "inference_memory_mb": 1024,
        "description": "Intel Arc B570",
    },
    
    # =========================================
    # A-series (Alchemist) - 2022-2023
    # =========================================
    "A770": {
        "vram_gb": 16,
        "vram_mode": "normal",
        "vae_tiled": False,  # 16GB handles everything
        "inference_memory_mb": 1536,
        "description": "Intel Arc A770 - Best Arc GPU for SD",
    },
    "A750": {
        "vram_gb": 8,
        "vram_mode": "low",  # 8GB needs careful management
        "vae_tiled": True,
        "inference_memory_mb": 1024,
        "description": "Intel Arc A750",
    },
    "A580": {
        "vram_gb": 8,
        "vram_mode": "low",
        "vae_tiled": True,
        "inference_memory_mb": 1024,
        "description": "Intel Arc A580",
    },
    "A380": {
        "vram_gb": 6,
        "vram_mode": "low",
        "vae_tiled": True,
        "inference_memory_mb": 768,
        "description": "Intel Arc A380 - Entry level, SD 1.5 recommended",
    },
    "A310": {
        "vram_gb": 4,
        "vram_mode": "no_vram",  # Very limited VRAM
        "vae_tiled": True,
        "inference_memory_mb": 512,
        "description": "Intel Arc A310 - Very limited, SD 1.5 only",
    },
}

# Default configuration for unknown Arc GPUs
DEFAULT_ARC_CONFIG = {
    "vram_gb": 8,
    "vram_mode": "low",
    "vae_tiled": True,
    "inference_memory_mb": 1024,
    "description": "Unknown Intel Arc GPU - Using safe defaults",
}


# =========================================================================
# XPU Memory Management Configuration
# =========================================================================
# These constants control memory behavior for Intel Arc GPUs.
# Tuned for stability and performance based on Arc architecture.
#
# KISS Principle: Simple, explicit values with clear rationale.
# =========================================================================

XPU_MEMORY_CONFIG = {
    # ─────────────────────────────────────────────────────────────────────
    # Safety Margin: Keep this percentage of VRAM free as buffer
    # Rationale: XPU driver needs headroom for internal allocations
    # ─────────────────────────────────────────────────────────────────────
    "safety_margin_percent": 0.15,
    
    # ─────────────────────────────────────────────────────────────────────
    # Minimum Free Memory Before Cleanup (MB)
    # Rationale: Avoid aggressive cleanup for small operations
    # ─────────────────────────────────────────────────────────────────────
    "min_free_before_cleanup_mb": 512,
    
    # ─────────────────────────────────────────────────────────────────────
    # Skip Unload Threshold
    # If free memory >= required * this factor, skip unload entirely
    # Rationale: Prevent unnecessary model unload/reload cycles
    # ─────────────────────────────────────────────────────────────────────
    "skip_unload_threshold": 1.3,
    
    # ─────────────────────────────────────────────────────────────────────
    # Maximum Retry Attempts
    # How many times to retry a failed memory operation
    # ─────────────────────────────────────────────────────────────────────
    "max_retry_attempts": 3,
    
    # ─────────────────────────────────────────────────────────────────────
    # Inference Memory Reserve (MB)
    # Memory reserved specifically for inference operations
    # ─────────────────────────────────────────────────────────────────────
    "inference_reserve_mb": 1024,
    
    # ─────────────────────────────────────────────────────────────────────
    # VAE Tile Sizes for Fallback (smallest to largest)
    # Used during progressive retry on VAE memory failures
    # ─────────────────────────────────────────────────────────────────────
    "vae_fallback_tile_sizes": [(32, 32), (48, 48), (64, 64)],
}


def get_optimal_settings(model: Optional[str] = None) -> dict:
    """
    Get optimal settings for an Intel Arc GPU model.
    
    Args:
        model: Arc model string (e.g., "B580", "A770")
               If None, attempts auto-detection
               
    Returns:
        Dictionary with optimal settings for the GPU
    """
    if model is None:
        # Try auto-detection
        from .device import get_arc_model
        model = get_arc_model()
    
    if model and model in ARC_GPU_CONFIGS:
        config = ARC_GPU_CONFIGS[model].copy()
        config["model"] = model
        config["auto_detected"] = True
        return config
    
    # Return safe defaults for unknown models
    config = DEFAULT_ARC_CONFIG.copy()
    config["model"] = model or "Unknown"
    config["auto_detected"] = model is not None
    return config


def should_use_tiled_vae(vram_gb: float) -> bool:
    """
    Determine if tiled VAE should be enabled based on VRAM.
    
    Args:
        vram_gb: Available VRAM in gigabytes
        
    Returns:
        True if tiled VAE should be enabled
    """
    # Enable tiled VAE for GPUs with less than 12GB
    return vram_gb < 12


def get_vram_mode_for_gpu(vram_gb: float) -> str:
    """
    Determine optimal VRAM mode based on available VRAM.
    
    Args:
        vram_gb: Available VRAM in gigabytes
        
    Returns:
        VRAM mode string: "normal", "low", or "no_vram"
    """
    if vram_gb >= 12:
        return "normal"
    elif vram_gb >= 6:
        return "low"
    else:
        return "no_vram"


# Global state to avoid circular imports
_PRECISION_MODE = "Auto (FP16)"

def set_precision_mode(mode: str):
    """
    Set the precision mode from the UI layer.
    """
    global _PRECISION_MODE
    _PRECISION_MODE = mode


# Whether Arc's chunked native-attention workaround (backend/xpu/attention.py) is
# used on XPU. Defaults on since it's required to avoid the 4GB single-allocation
# driver limit; exposed as a UI toggle purely as a debugging escape hatch.
_NATIVE_ATTENTION_ENABLED = True

def set_native_attention_enabled(enabled: bool):
    """Set from the UI layer (scripts/arc_settings.py)."""
    global _NATIVE_ATTENTION_ENABLED
    _NATIVE_ATTENTION_ENABLED = enabled

def is_native_attention_enabled() -> bool:
    return _NATIVE_ATTENTION_ENABLED


# channels_last (NHWC) memory format for the UNet. Validated end-to-end on
# real Arc B580 hardware (SD1.5, 2 clean generations): 1.73x faster warm
# generation (6.84s -> 3.95s @ 512x512/20 steps), correct output both times.
# Default ON; contradicts an earlier in-code comment claiming a B580
# regression that this measurement didn't reproduce. Not yet validated on
# SDXL/Flux -- users on those architectures can disable if it regresses.
_CHANNELS_LAST_ENABLED = True

def set_channels_last_enabled(enabled: bool):
    """Set from the UI layer (scripts/arc_settings.py)."""
    global _CHANNELS_LAST_ENABLED
    _CHANNELS_LAST_ENABLED = enabled

def is_channels_last_enabled() -> bool:
    return _CHANNELS_LAST_ENABLED


# Opt-in override: apply channels_last to the main diffusion model regardless
# of architecture, including SDXL/SD3/Flux/Chroma/unknown guesses that have
# NOT been hardware-validated (only SD1.x/SD2.x have, see comment above).
# Off by default -- users who want to gamble on a speedup for those
# architectures (or who have validated it themselves) can flip this on.
_CHANNELS_LAST_FORCE_ALL_ARCHITECTURES = False

def set_channels_last_force_all_architectures(enabled: bool):
    """Set from the UI layer (scripts/arc_settings.py)."""
    global _CHANNELS_LAST_FORCE_ALL_ARCHITECTURES
    _CHANNELS_LAST_FORCE_ALL_ARCHITECTURES = enabled

def is_channels_last_force_all_architectures() -> bool:
    return _CHANNELS_LAST_FORCE_ALL_ARCHITECTURES


# Class names (from huggingface_guess.model_list, as stashed onto KModel.config /
# UnetPatcher's underlying module at diffusion-engine construction time) whose
# UNet architecture channels_last has actually been benchmarked on real Arc
# hardware. SD15 and SD20 cover the classic convolutional UNet2DConditionModel
# family -- SD21UnclipL/H, SD_X4Upscaler, SD15_instructpix2pix all subclass one
# of these two, so an MRO-based check picks them up too. SDXL, SD3, Flux,
# Chroma, Z-Image (and anything else, including future/unrecognized guesses)
# use a different UNet or a DiT/transformer architecture entirely and are
# deliberately NOT in this allowlist -- see is_validated_channels_last_guess().
_CHANNELS_LAST_VALIDATED_GUESS_NAMES = {"SD15", "SD20"}


def is_validated_channels_last_guess(model_config) -> bool:
    """
    Decide whether `model_config` -- the huggingface_guess "estimated_config"
    instance (or equivalent) describing a loaded diffusion model's
    architecture -- belongs to a family that channels_last has been
    empirically validated on (SD1.x / SD2.x).

    Pure and side-effect-free: it only inspects `type(model_config).__mro__`,
    so it can be unit tested with any plain object/class -- no torch, no XPU
    device, no real model graph required. Unknown or missing config (e.g.
    `None`) is treated as "not validated" -- the safe default is to skip, not
    to assume.
    """
    if model_config is None:
        return False

    mro_names = {cls.__name__ for cls in type(model_config).__mro__}
    return not mro_names.isdisjoint(_CHANNELS_LAST_VALIDATED_GUESS_NAMES)


def should_apply_channels_last(model_config, *, force_all_architectures: bool = False) -> bool:
    """
    Decide whether the main diffusion model's weights should be reformatted
    to channels_last, given its architecture guess and the user's
    force-all-architectures override.

    Does NOT consult the global `is_channels_last_enabled()` master switch --
    callers are expected to check that separately (it gates the feature
    entirely; this function only gates it by architecture). Kept as a pure
    function of its arguments so the decision logic is unit-testable without
    touching global state.
    """
    if force_all_architectures:
        return True
    return is_validated_channels_last_guess(model_config)


def get_optimal_dtype() -> "torch.dtype":
    """
    Get the optimal data type for Intel Arc GPUs.
    
    Returns:
        torch.dtype: FP16 (Safe) or FP8 (Turbo) based on Settings.
    """
    import torch
    
    # 1. Check Global Preference (Pushed from UI)
    precision_mode = _PRECISION_MODE

    # 2. FP8 Turbo Mode (B580+ Only)
    if precision_mode == "FP8 (Turbo)":
        # Check for PyTorch 2.1+ FP8 support
        if hasattr(torch, 'float8_e4m3fn'):
            return torch.float8_e4m3fn
        else:
            print("[Arc-Forge] Warning: FP8 requested but torch.float8_e4m3fn missing. Fallback to FP16.")
            return torch.float16

    # 3. Default / Auto / FP16
    return torch.float16


def get_optimal_memory_format() -> "torch.memory_format":
    """
    Get the optimal memory format for Intel Arc GPUs.
    
    Returns:
        torch.channels_last: Arc performs best with NHWC layout (channels_last).
    """
    import torch
    return torch.channels_last
