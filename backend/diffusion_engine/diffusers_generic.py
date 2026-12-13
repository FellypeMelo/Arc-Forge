"""
Arc-Forge Generic Diffusers Engine ("Other")
============================================
Fallback adapter for any HuggingFace Diffusers directory (model_index.json) or
repo ID not covered by a dedicated Forge engine (e.g. Qwen-Image, Lumina,
HunyuanDiT, SD3 variants, custom DiT pipelines). Automatically configures XPU
device placement, sequential offload/block offload, VAE tiling, and LoRA
loading.
"""

from typing import Any, Callable, Dict, List, Optional
import torch

from backend import memory_management
from backend.xpu.block_manager import patch_model_for_block_offload
from backend.xpu.vram_planner import GenerationPlan, StageIsolator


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
        callback_on_step_end: Optional[Callable] = None,
    ):
        if self.pipe is None:
            self.load()

        generator = None
        if seed is not None and seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(int(seed))

        kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": cfg_scale,
            "generator": generator,
        }
        if negative_prompt:
            kwargs["negative_prompt"] = negative_prompt
        if callback_on_step_end is not None:
            kwargs["callback_on_step_end"] = callback_on_step_end

        result = self.pipe(**kwargs)
        return result.images

    def unload(self):
        if self.pipe is not None:
            for attr in ("text_encoder", "text_encoder_2", "transformer", "unet", "vae"):
                StageIsolator.evict_module(getattr(self.pipe, attr, None))
            self.pipe = None
            StageIsolator.flush_vram()
