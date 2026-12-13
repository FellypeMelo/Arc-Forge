from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LoraSpec(BaseModel):
    name: str
    weight: float = 1.0


class MossLayoutBox(BaseModel):
    label: str = "object"
    text: Optional[str] = None
    bbox: List[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])


class PlanRequest(BaseModel):
    model: Optional[str] = None
    arch: Optional[str] = None
    model_size_mb: Optional[float] = None
    width: int = 1024
    height: int = 1024
    profile: str = "auto"


class ModelLoadRequest(BaseModel):
    model: str
    compile_unet: bool = False


class DependencyDownloadRequest(BaseModel):
    dependency_id: str
    variant: str = "q4"  # "q4" | "fp16"


class UpscaleRequest(BaseModel):
    image_b64: str
    model: Optional[str] = None
    scale: float = 2.0
    tile_size: int = 384
    overlap: int = 32


class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    model: Optional[str] = None
    loras: List[LoraSpec] = Field(default_factory=list)
    width: int = 1024
    height: int = 1024
    steps: int = 20
    cfg_scale: float = 6.5
    seed: int = -1
    sampler: str = "auto"  # "auto" | "FlowMatch Euler" | "Euler a" | "Euler" | "DPM++ 2M"
    batch_size: int = 1
    batch_count: int = 1
    vram_profile: str = "auto"  # "auto" | "speed" | "low_vram" | "big_image"
    compile_unet: bool = False
    tiled_vae: Optional[bool] = None
    tiled_diffusion: Optional[bool] = None
    init_image_b64: Optional[str] = None
    mask_image_b64: Optional[str] = None
    denoising_strength: float = 0.75
    upscale_factor: float = 1.0
    hires_upscaler: Optional[str] = None
    hires_steps: int = 0
    hires_denoise: float = 0.42
    moss_layout: List[MossLayoutBox] = Field(default_factory=list)


class OpenAIImageRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    n: int = 1
    size: str = "1024x1024"
    response_format: str = "b64_json"  # "b64_json" | "url"
    quality: Optional[str] = None
    style: Optional[str] = None
