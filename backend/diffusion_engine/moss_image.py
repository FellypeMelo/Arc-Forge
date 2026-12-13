"""
Arc-Forge MOSS-Image Engine
===========================
Supports OpenMOSS MOSS-Image (5B single-stream DiT + Qwen3.5-9B text encoder +
FLUX.2 VAE), including structured JSON bounding-box layout prompts and strict
stage isolation for 8GB-12GB Intel Arc GPUs.
"""

import json
from typing import Any, Dict, List, Optional
import torch

from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.clip import CLIP
from backend.patcher.vae import VAE
from backend.patcher.unet import UnetPatcher
from backend.text_processing.qwen_engine import QwenTextProcessingEngine
from backend import memory_management
from backend.xpu.vram_planner import StageIsolator


def format_moss_layout_prompt(
    prompt: str,
    layout_boxes: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Append structured JSON bounding-box layout instructions expected by
    MOSS-Image when layout boxes are supplied from the Canvas editor.
    """
    if not layout_boxes:
        return prompt
    normalized = []
    for box in layout_boxes:
        entry = {
            "label": str(box.get("label", "object")),
            "bbox": [round(float(v), 4) for v in box.get("bbox", [0.0, 0.0, 1.0, 1.0])],
        }
        if box.get("text"):
            entry["text"] = str(box["text"])
        normalized.append(entry)
    layout_json = json.dumps(normalized, ensure_ascii=False)
    return f"{prompt}\n<layout>{layout_json}</layout>"


class GuessMOSSImage:
    huggingface_repo = "OpenMOSS-Team/MOSS-Image"
    unet_target = "transformer"
    vae_target = "vae"
    unet_key_prefix = ["transformer."]
    vae_key_prefix = ["vae."]
    unet_config = {}
    supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    ztsnr = False

    class ModelType:
        name = "MOSS_IMAGE"

    def model_type(self, sd=None):
        return self.ModelType()

    def inpaint_model(self):
        return False

    def clip_target(self, sd=None):
        return {"text_encoder": "text_encoder"}

    def process_vae_state_dict(self, sd):
        return sd

    def process_clip_state_dict(self, sd):
        return sd


class MOSSImage(ForgeDiffusionEngine):
    matched_guesses = [GuessMOSSImage]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(
            model_dict={"qwen35": huggingface_components["text_encoder"]},
            tokenizer_dict={"qwen35": huggingface_components["tokenizer"]},
        )
        vae = VAE(model=huggingface_components["vae"])
        unet = UnetPatcher.from_model(
            model=huggingface_components["transformer"],
            diffusers_scheduler=huggingface_components.get("scheduler"),
            config=estimated_config,
        )

        repo_name = getattr(estimated_config, "huggingface_repo", "OpenMOSS-Team/MOSS-Image")
        self.text_processing_engine = QwenTextProcessingEngine(
            text_encoder=clip.cond_stage_model.qwen35,
            tokenizer=clip.tokenizer.qwen35,
            min_length=256,
            max_length=4096,
            model_id=repo_name,
            arch="moss_image",
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

    def set_clip_skip(self, clip_skip):
        pass

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str], layout_boxes: Optional[List[Dict[str, Any]]] = None):
        formatted = [format_moss_layout_prompt(p, layout_boxes) for p in prompt]
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        try:
            cond = self.text_processing_engine(formatted)
        finally:
            # Strict stage isolation: Qwen3.5-9B must leave VRAM before 5B DiT runs
            StageIsolator.evict_module(self.forge_objects.clip.cond_stage_model)
        return dict(crossattn=cond)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt):
        token_count = len(self.text_processing_engine.tokenize([prompt])[0])
        return token_count, max(4096, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x):
        sample = self.forge_objects.vae.encode(x.movedim(1, -1) * 0.5 + 0.5)
        if hasattr(self.forge_objects.vae.first_stage_model, "process_in"):
            sample = self.forge_objects.vae.first_stage_model.process_in(sample)
        return sample.to(x)

    @torch.inference_mode()
    def decode_first_stage(self, x):
        if hasattr(self.forge_objects.vae.first_stage_model, "process_out"):
            sample = self.forge_objects.vae.first_stage_model.process_out(x)
        else:
            sample = x
        sample = self.forge_objects.vae.decode(sample).movedim(-1, 1) * 2.0 - 1.0
        return sample.to(x)
