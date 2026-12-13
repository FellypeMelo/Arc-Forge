"""
Unit tests for VRAMPlanner, PromptEmbeddingCache, and TiledDiffusion.
Runs completely without torch/GPU for core planner logic, and skips tensor
tests gracefully if torch is absent.
"""

import importlib.util
import os
import unittest

try:
    from backend.xpu.vram_planner import plan_generation
except ImportError:
    _vp_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend", "xpu", "vram_planner.py")
    _spec = importlib.util.spec_from_file_location("vram_planner", _vp_path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    plan_generation = _mod.plan_generation


class TestVRAMPlanner(unittest.TestCase):
    def test_moss_image_12gb_enforces_stage_isolation_and_q4(self):
        plan = plan_generation(
            free_vram_mb=10500,
            total_vram_mb=12288,
            arch="moss_image",
            model_size_mb=9500,
            width=1024,
            height=1024,
            profile="auto",
        )
        self.assertTrue(plan.stage_isolation)
        self.assertTrue(plan.block_offload)
        self.assertEqual(plan.recommended_quant, "q4")

    def test_big_image_2048_enables_tiled_diffusion_and_single_pass_vae(self):
        plan = plan_generation(
            free_vram_mb=9800,
            total_vram_mb=12288,
            arch="sdxl",
            model_size_mb=6500,
            width=2048,
            height=2048,
            profile="auto",
        )
        self.assertTrue(plan.tiled_diffusion)
        self.assertEqual(plan.tiled_vae, "single_pass")
        self.assertEqual(plan.diffusion_tile_size, 1024)

    def test_8gb_low_vram_uses_smaller_vae_tiles(self):
        plan = plan_generation(
            free_vram_mb=3200,
            total_vram_mb=8192,
            arch="flux_dev",
            model_size_mb=6000,
            width=1024,
            height=1024,
            profile="low_vram",
        )
        self.assertTrue(plan.stage_isolation)
        self.assertTrue(plan.block_offload)
        self.assertEqual(plan.tiled_vae, "single_pass")
        self.assertEqual(plan.vae_tile_size, 32)
        self.assertEqual(plan.risk_level, "high")

    def test_sd15_512_speed_profile_keeps_offload_and_tiling_off(self):
        plan = plan_generation(
            free_vram_mb=11000,
            total_vram_mb=12288,
            arch="sd15",
            model_size_mb=2000,
            width=512,
            height=512,
            profile="speed",
        )
        self.assertFalse(plan.stage_isolation)
        self.assertFalse(plan.block_offload)
        self.assertEqual(plan.tiled_vae, "off")
        self.assertFalse(plan.tiled_diffusion)
        self.assertEqual(plan.risk_level, "safe")


class TestPromptCacheAndTiledDiffusion(unittest.TestCase):
    def test_prompt_cache_lru_eviction(self):
        try:
            import torch
            from backend.xpu.prompt_cache import PromptEmbeddingCache
        except ImportError:
            self.skipTest("torch not installed in test python")

        cache = PromptEmbeddingCache(max_bytes=128)
        t1 = torch.zeros(16, dtype=torch.float32)  # 64 bytes
        t2 = torch.ones(16, dtype=torch.float32)   # 64 bytes
        t3 = torch.full((16,), 2.0, dtype=torch.float32)  # 64 bytes

        cache.put("k1", t1)
        cache.put("k2", t2)
        self.assertIsNotNone(cache.get("k1"))  # touches k1 -> k2 becomes LRU
        cache.put("k3", t3)  # should evict k2, keeping k1 and k3
        self.assertIsNotNone(cache.get("k1"))
        self.assertIsNone(cache.get("k2"))
        self.assertIsNotNone(cache.get("k3"))

    def test_tiled_denoise_step_blends_smoothly(self):
        try:
            import torch
            from backend.xpu.tiled_diffusion import tiled_denoise_step
        except ImportError:
            self.skipTest("torch not installed in test python")

        latent = torch.ones((1, 4, 96, 96), dtype=torch.float32)
        calls = []

        def _identity(tile, coords):
            calls.append(coords)
            return tile * 2.0

        out = tiled_denoise_step(latent, _identity, tile_latent_size=64, overlap=16)
        self.assertGreater(len(calls), 1)
        self.assertTrue(torch.allclose(out, torch.full_like(latent, 2.0), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
