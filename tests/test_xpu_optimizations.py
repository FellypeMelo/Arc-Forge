"""Unit tests for OpenVINO removal and pure-PyTorch XPU optimizations (pure-Python compatible)."""

import ast
import asyncio
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from PIL import Image

from backend.config import BackendOptions

try:
    from backend.xpu.upscaler import upscale_image_tiled
except ImportError:
    _root_up = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _up_spec = importlib.util.spec_from_file_location("upscaler", os.path.join(_root_up, "backend", "xpu", "upscaler.py"))
    _up_mod = importlib.util.module_from_spec(_up_spec)
    _up_spec.loader.exec_module(_up_mod)
    upscale_image_tiled = _up_mod.upscale_image_tiled

try:
    from backend.server.runner import EventBroadcaster, XPURunner
except ImportError:
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _xpu_pkg = types.ModuleType("backend.xpu")
    _xpu_pkg.__path__ = [os.path.join(_root, "backend", "xpu")]
    sys.modules.setdefault("backend.xpu", _xpu_pkg)
    from backend.server.runner import EventBroadcaster, XPURunner


class _FakeCloneable:
    def __init__(self, patches=None):
        self.patches = list(patches or [])
        self.model = None
        self.cond_stage_model = None

    def clone(self):
        return _FakeCloneable(self.patches)

    def add_patches(self, filename, patches, strength_patch=1.0):
        self.patches.append((filename, strength_patch))


class _FakeForgeObjects:
    def __init__(self):
        self.unet = _FakeCloneable()
        self.clip = _FakeCloneable()

    def shallow_copy(self):
        cp = _FakeForgeObjects()
        cp.unet = self.unet
        cp.clip = self.clip
        return cp


class _FakeEngine:
    def __init__(self):
        self.forge_objects_original = _FakeForgeObjects()
        self.forge_objects = self.forge_objects_original.shallow_copy()
        self.apply_calls = 0

    def apply_loras(self, resolved):
        self.apply_calls += 1


class TestXPUOptimizations(unittest.TestCase):
    def test_openvino_completely_removed(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertFalse(os.path.exists(os.path.join(root, "backend", "openvino.py")))
        self.assertFalse(os.path.exists(os.path.join(root, "tests", "test_openvino_wrapper.py")))
        opts = BackendOptions()
        self.assertFalse(hasattr(opts, "openvino_enable"))
        self.assertFalse(hasattr(opts, "openvino_int8"))

    def test_event_broadcaster_has_listeners(self):
        hub = EventBroadcaster()
        self.assertFalse(hub.has_listeners())
        q = asyncio.Queue()
        hub.add_sse_queue(q)
        self.assertTrue(hub.has_listeners())
        hub.remove_sse_queue(q)
        self.assertFalse(hub.has_listeners())

    def test_apply_loras_caches_signature_and_restores_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            lora_dir = os.path.join(models_dir, "Lora")
            os.makedirs(lora_dir)
            with open(os.path.join(lora_dir, "film_grain.safetensors"), "wb") as f:
                f.write(b"\x08\x00\x00\x00\x00\x00\x00\x00{}")

            runner = XPURunner(models_dir=models_dir, outputs_dir=os.path.join(tmp, "outputs"))
            runner._applied_lora_sig = ()
            eng = _FakeEngine()

            # Calling with identical LoRA specs twice should only apply once.
            runner._apply_loras(eng, [{"name": "film_grain", "weight": 0.8}])
            runner._apply_loras(eng, [{"name": "film_grain", "weight": 0.8}])
            self.assertEqual(eng.apply_calls, 1)

            # Changing weight triggers re-apply; clearing triggers reset.
            runner._apply_loras(eng, [{"name": "film_grain", "weight": 1.2}])
            self.assertEqual(eng.apply_calls, 2)
            runner._apply_loras(eng, [])
            self.assertEqual(eng.apply_calls, 3)

    def test_block_manager_and_attention_define_expected_optimizations(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "backend", "xpu", "block_manager.py"), encoding="utf-8") as f:
            bm_src = f.read()
        bm_tree = ast.parse(bm_src)
        bm_cls = next(n for n in bm_tree.body if isinstance(n, ast.ClassDef) and n.name == "XPUBlockManager")
        bm_methods = {n.name for n in bm_cls.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("invalidate_cache", bm_methods)
        self.assertIn("_get_or_create_pinned_cpu_copy", bm_methods)
        self.assertIn("_cache_block_cpu_master", bm_methods)

        with open(os.path.join(root, "backend", "xpu", "attention.py"), encoding="utf-8") as f:
            attn_src = f.read()
        attn_tree = ast.parse(attn_src)
        attn_funcs = {n.name for n in attn_tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("_can_use_fused_sdpa", attn_funcs)

        with open(os.path.join(root, "backend", "operations_xpu.py"), encoding="utf-8") as f:
            ops_src = f.read()
        ops_tree = ast.parse(ops_src)
        ops_funcs = {n.name for n in ops_tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("enable_channels_last_if_xpu", ops_funcs)

    def test_hires_fix_fractional_upscale_and_schema_defaults(self):
        img = Image.new("RGB", (64, 48), color=(40, 80, 120))
        out_15 = upscale_image_tiled(img, model_path=None, scale=1.5)
        self.assertEqual(out_15.size, (96, 72))
        out_4 = upscale_image_tiled(img, model_path=None, scale=4)
        self.assertEqual(out_4.size, (256, 192))

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "backend", "server", "schemas.py"), encoding="utf-8") as f:
            schema_src = f.read()
        self.assertIn("upscale_factor: float = 1.0", schema_src)
        self.assertIn("hires_steps: int = 0", schema_src)
        self.assertIn("hires_denoise: float = 0.42", schema_src)
        self.assertIn("batch_size: int = 1", schema_src)
        self.assertIn("batch_count: int = 1", schema_src)


if __name__ == "__main__":
    unittest.main()
