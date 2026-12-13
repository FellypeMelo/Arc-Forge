"""
Unit tests for backend/models_registry.py and models/recipes.toml.
Pure Python + temp synthetic safetensors headers — runs without torch or GPU.
"""

import json
import os
import struct
import tempfile
import unittest

from backend.models_registry import (
    DEFAULT_RECIPES_PATH,
    check_missing_dependencies,
    classify_model_keys,
    load_recipes,
    read_safetensors_header,
    resolve_model_recipe,
    scan_loras,
    scan_models,
)


def _write_fake_safetensors(path: str, header_dict: dict):
    raw = json.dumps(header_dict).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)


class TestModelsRegistry(unittest.TestCase):
    def test_recipes_toml_parses_all_target_models(self):
        data = load_recipes(DEFAULT_RECIPES_PATH)
        recipes = data.get("recipes", {})
        for expected in ("sd15", "sdxl", "flux_dev", "flux_schnell", "chroma", "z_image", "moss_image", "diffusers_generic"):
            self.assertIn(expected, recipes)
        deps = data.get("shared_dependencies", {})
        self.assertIn("qwen3_5_9b", deps)
        self.assertIn("qwen3_4b", deps)
        self.assertIn("t5xxl", deps)
        self.assertIn("flux2_vae", deps)

    def test_header_only_safetensors_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            lora_dir = os.path.join(models_dir, "Lora")
            shared_dir = os.path.join(models_dir, "shared")
            os.makedirs(lora_dir)
            os.makedirs(shared_dir)

            _write_fake_safetensors(
                os.path.join(models_dir, "my_sdxl.safetensors"),
                {
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
                    "model.diffusion_model.label_emb.0.0.weight": {"dtype": "F16", "shape": [1], "data_offsets": [2, 4]},
                },
            )
            _write_fake_safetensors(
                os.path.join(models_dir, "moss_5b.safetensors"),
                {
                    "__metadata__": {"modelspec.architecture": "MOSS-Image-5B"},
                    "transformer.layers.0.attn.q_proj.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                },
            )
            _write_fake_safetensors(
                os.path.join(models_dir, "z_image_turbo.safetensors"),
                {
                    "transformer.x_embedder.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                    "text_encoder.model.embed_tokens.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
                },
            )
            _write_fake_safetensors(
                os.path.join(lora_dir, "cyber_style.safetensors"),
                {
                    "__metadata__": {
                        "ss_base_model_version": "sdxl_base_v1-0",
                        "ss_tag_frequency": json.dumps({"ds": {"neon_glow": 120, "rain": 80}}),
                    },
                    "lora_unet_down_blocks_0.lora_up.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
                },
            )

            models = scan_models(models_dir, shared_dir=shared_dir, total_vram_gb=12.0)
            by_name = {m.name: m for m in models}
            self.assertEqual(by_name["my_sdxl.safetensors"].arch, "sdxl")
            self.assertEqual(by_name["moss_5b.safetensors"].arch, "moss_image")
            self.assertEqual(by_name["z_image_turbo.safetensors"].arch, "z_image_turbo")

            # Missing deps for MOSS-Image on 12GB Arc should recommend Q4 Qwen3.5-9B + FLUX.2 VAE
            moss_deps = {d["id"]: d for d in by_name["moss_5b.safetensors"].missing_dependencies}
            self.assertIn("qwen3_5_9b", moss_deps)
            self.assertEqual(moss_deps["qwen3_5_9b"]["recommended_variant"], "q4")
            self.assertIn("flux2_vae", moss_deps)

            loras = scan_loras(lora_dir)
            self.assertEqual(len(loras), 1)
            self.assertEqual(loras[0]["base_model"], "sdxl_base_v1-0")
            self.assertEqual(loras[0]["trigger_words"][0], "neon_glow")

    def test_classify_keys_variants(self):
        self.assertEqual(classify_model_keys(["double_blocks.0.img_attn.qkv.weight"], filename="flux1-dev.safetensors"), "flux_dev")
        self.assertEqual(classify_model_keys(["double_blocks.0.img_attn.qkv.weight"], filename="flux1-schnell.safetensors"), "flux_schnell")
        self.assertEqual(classify_model_keys(["joint_blocks.0.x_block.attn.qkv.weight"]), "sd35")
        self.assertEqual(classify_model_keys(["model.diffusion_model.input_blocks.0.0.weight"]), "sd15")
        self.assertEqual(classify_model_keys(["distilled_guidance_layer.in_proj.weight"]), "chroma")

    def test_resolve_model_recipe_distinguishes_turbo_from_standard(self):
        recipes = load_recipes(DEFAULT_RECIPES_PATH).get("recipes", {})
        turbo = resolve_model_recipe("sdxl", "sd_xl_turbo_1.0_fp16.safetensors", recipes)
        self.assertEqual(turbo["speed_class"], "turbo")
        self.assertEqual(turbo["default_steps"], 4)
        self.assertEqual(turbo["default_cfg"], 1.5)

        lightning = resolve_model_recipe("sdxl", "juggernautXL_v9Rdphoto2Lightning.safetensors", recipes)
        self.assertEqual(lightning["speed_class"], "turbo")
        self.assertEqual(lightning["default_steps"], 8)

        standard = resolve_model_recipe("sdxl", "realvisxlV50.safetensors", recipes)
        self.assertEqual(standard["speed_class"], "standard")
        self.assertEqual(standard["default_steps"], 25)


if __name__ == "__main__":
    unittest.main()
