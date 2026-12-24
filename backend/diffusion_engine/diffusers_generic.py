"""
Arc-Forge Generic Diffusers Engine ("Other")
============================================
Fallback adapter for any HuggingFace Diffusers directory (model_index.json) or
repo ID not covered by a dedicated Forge engine (e.g. Qwen-Image, Lumina,
HunyuanDiT, SD3 variants, custom DiT pipelines). Automatically configures XPU
device placement, sequential offload/block offload, VAE tiling, and LoRA
loading.
"""

import base64
import inspect
from io import BytesIO
from typing import Any, Callable, Dict, List, Optional
from PIL import Image, ImageFilter
import torch

from backend import memory_management
from backend.xpu.block_manager import patch_model_for_block_offload
from backend.xpu.vram_planner import GenerationPlan, StageIsolator


def _decode_b64_pil(b64_str: str) -> Image.Image:
    raw = b64_str.split(",", 1)[-1]
    return Image.open(BytesIO(base64.b64decode(raw))).convert("RGB")


def _resolve_variant_pipe(pipe: Any, mode: str) -> Any:
    """Resolve an Img2Img or Inpaint pipeline sharing weights with `pipe` via `from_pipe`."""
    try:
        import diffusers

        cls_name = type(pipe).__name__
        suffix = "InpaintPipeline" if mode == "inpaint" else "Img2ImgPipeline"
        if cls_name.endswith("Pipeline") and not cls_name.endswith(suffix):
            stem = cls_name[: -len("Pipeline")]
            for trim in ("TextToImage", "Txt2Img", ""):
                base = stem[: -len(trim)] if (trim and stem.endswith(trim)) else stem
                candidate_cls = getattr(diffusers, f"{base}{suffix}", None)
                if candidate_cls is not None and hasattr(candidate_cls, "from_pipe"):
                    return candidate_cls.from_pipe(pipe)

        auto_name = "AutoPipelineForInpainting" if mode == "inpaint" else "AutoPipelineForImage2Image"
        auto_cls = getattr(diffusers, auto_name, None)
        if auto_cls is not None and hasattr(auto_cls, "from_pipe"):
            return auto_cls.from_pipe(pipe)
    except Exception:
        pass
    return pipe


class GenericDiffusersEngine:
    """Generic XPU-aware Diffusers pipeline wrapper."""

    def __init__(
        self,
        model_path_or_id: str,
        dtype: Optional[torch.dtype] = None,
    ):
        self.model_path_or_id = model_path_or_id
        self.dtype = dtype or (torch.bfloat16 if memory_management.is_intel_xpu() else torch.float32)
        self.pipe = None
        self.loaded_loras: List[str] = []

    def load(self, plan: Optional[GenerationPlan] = None):
        from diffusers import DiffusionPipeline

        self.pipe = DiffusionPipeline.from_pretrained(
            self.model_path_or_id,
            torch_dtype=self.dtype,
        )
        self._apply_xpu_optimizations(plan)
        return self.pipe

    def _apply_xpu_optimizations(self, plan: Optional[GenerationPlan] = None):
        if self.pipe is None:
            return

        if hasattr(self.pipe, "enable_vae_tiling"):
            if plan is None or plan.tiled_vae != "off":
                self.pipe.enable_vae_tiling()

        if hasattr(self.pipe, "enable_vae_slicing"):
            self.pipe.enable_vae_slicing()

        target = memory_management.get_torch_device()
        if target.type == "xpu":
            use_offload = plan is None or plan.block_offload or plan.stage_isolation
            if use_offload and hasattr(self.pipe, "enable_sequential_cpu_offload"):
                try:
                    self.pipe.enable_sequential_cpu_offload(device=target)
                    return
                except Exception:
                    pass

            denoiser = getattr(self.pipe, "transformer", None) or getattr(self.pipe, "unet", None)
            if denoiser is not None and (plan is None or plan.block_offload):
                patch_model_for_block_offload(denoiser)
            else:
                self.pipe.to(target)

    def apply_loras(self, loras: List[Dict[str, Any]]):
        if self.pipe is None or not hasattr(self.pipe, "load_lora_weights"):
            return
        if hasattr(self.pipe, "unload_lora_weights"):
            try:
                self.pipe.unload_lora_weights()
            except Exception:
                pass
        adapter_names = []
        adapter_weights = []
        for idx, item in enumerate(loras):
            path = item.get("path") or item.get("name")
            weight = float(item.get("weight", 1.0))
            if not path:
                continue
            adapter_name = f"lora_{idx}"
            self.pipe.load_lora_weights(path, adapter_name=adapter_name)
            adapter_names.append(adapter_name)
            adapter_weights.append(weight)
        if adapter_names and hasattr(self.pipe, "set_adapters"):
            self.pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        self.loaded_loras = adapter_names

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        steps: int = 25,
        cfg_scale: float = 5.0,
        seed: int = -1,
        init_image_b64: Optional[str] = None,
        mask_image_b64: Optional[str] = None,
        denoising_strength: float = 0.75,
        callback_on_step_end: Optional[Callable] = None,
    ):
        if self.pipe is None:
            self.load()

        if max(width, height) > 1024 and hasattr(self.pipe, "enable_vae_tiling"):
            self.pipe.enable_vae_tiling()

        generator = None
        if seed is not None and seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(int(seed))

        init_pil: Optional[Image.Image] = None
        mask_pil: Optional[Image.Image] = None
        run_pipe = self.pipe

        if init_image_b64:
            init_pil = _decode_b64_pil(init_image_b64).resize((int(width), int(height)), Image.Resampling.LANCZOS)
            if mask_image_b64:
                mask_pil = _decode_b64_pil(mask_image_b64).convert("L").resize((int(width), int(height)), Image.Resampling.BILINEAR)
                run_pipe = _resolve_variant_pipe(self.pipe, "inpaint")
            else:
                run_pipe = _resolve_variant_pipe(self.pipe, "img2img")

        candidates: Dict[str, Any] = {
            "prompt": prompt,
            "width": int(width),
            "height": int(height),
            "num_inference_steps": int(steps),
            "guidance_scale": float(cfg_scale),
            "generator": generator,
        }
        if negative_prompt:
            candidates["negative_prompt"] = negative_prompt
        if init_pil is not None:
            candidates["image"] = init_pil
            candidates["strength"] = max(0.05, min(1.0, float(denoising_strength)))
        if mask_pil is not None:
            candidates["mask_image"] = mask_pil
        if callback_on_step_end is not None:
            candidates["callback_on_step_end"] = callback_on_step_end

        try:
            call_params = inspect.signature(run_pipe.__call__).parameters
            accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in call_params.values())
            kwargs = candidates if accepts_varkw else {k: v for k, v in candidates.items() if k in call_params}
        except Exception:
            kwargs = candidates

        result = run_pipe(**kwargs)
        images = list(result.images if hasattr(result, "images") else result)
        if init_pil is not None and mask_pil is not None and images:
            feathered = mask_pil.filter(ImageFilter.GaussianBlur(radius=4))
            images = [Image.composite(img.convert("RGB").resize((int(width), int(height)), Image.Resampling.LANCZOS), init_pil, feathered) for img in images]
        return images

    def unload(self):
        if self.pipe is not None:
            for attr in ("text_encoder", "text_encoder_2", "transformer", "unet", "vae"):
                StageIsolator.evict_module(getattr(self.pipe, attr, None))
            self.pipe = None
            StageIsolator.flush_vram()
