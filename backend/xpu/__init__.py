"""
Arc-Forge XPU Module
====================
Intel Arc GPU Optimizations for Arc-Forge.
"""

from .device import (
    is_xpu_available,
    is_arc_gpu,
    get_arc_model,
    get_device_info,
    get_device_name,
)

from .config import (
    ARC_GPU_CONFIGS,
    XPU_MEMORY_CONFIG,
    get_optimal_settings,
    get_optimal_dtype,
    get_optimal_memory_format,
)

from .safety import (
    XPUCaptureContext,
    GracefulError,
)

from .memory import (
    get_free_memory,
    get_memory_stats,
    empty_cache,
)

from .vram_planner import (
    GenerationPlan,
    StageIsolator,
    plan_generation,
)

from .prompt_cache import (
    PromptEmbeddingCache,
    get_prompt_cache,
)

__version__ = "2.0.0"
__all__ = [
    "is_xpu_available",
    "is_arc_gpu",
    "get_arc_model",
    "get_device_info",
    "get_device_name",
    "ARC_GPU_CONFIGS",
    "XPU_MEMORY_CONFIG",
    "get_optimal_settings",
    "get_optimal_dtype",
    "get_optimal_memory_format",
    "XPUCaptureContext",
    "GracefulError",
    "get_free_memory",
    "get_memory_stats",
    "empty_cache",
    "GenerationPlan",
    "StageIsolator",
    "plan_generation",
    "PromptEmbeddingCache",
    "get_prompt_cache",
]
