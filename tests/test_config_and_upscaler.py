"""Unit tests for backend/config.py and backend/xpu/upscaler.py (pure Python)."""

import importlib.util
import os
import tempfile
import unittest
from PIL import Image

from backend.config import BackendOptions, opts, sha256_file
try:
    from backend.xpu.upscaler import compute_image_tile_grid, scan_upscalers, upscale_image_tiled
except ImportError:
    _up_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend", "xpu", "upscaler.py")
    _spec = importlib.util.spec_from_file_location("upscaler", _up_path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    compute_image_tile_grid = _mod.compute_image_tile_grid
    scan_upscalers = _mod.scan_upscalers
    upscale_image_tiled = _mod.upscale_image_tiled


class TestBackendConfigAndUpscaler(unittest.TestCase):
    def test_backend_config_defaults_and_sha256_cache(self):
        self.assertIsInstance(opts, BackendOptions)
        self.assertEqual(opts.emphasis, "Original")
        self.assertEqual(opts.arc_memory_headroom, 2048)

        with tempfile.NamedTemporaryFile("wb", delete=False) as tf:
            tf.write(b"arc-forge-v2")
            path = tf.name
        try:
            d1 = sha256_file(path)
            d2 = sha256_file(path)
            self.assertEqual(d1, d2)
            self.assertEqual(len(d1), 64)
        finally:
            os.unlink(path)

    def test_upscaler_tile_grid_scan_and_lanczos_fallback(self):
        tiles = compute_image_tile_grid(1024, 1024, tile_size=384, overlap=32)
        self.assertGreater(len(tiles), 4)
        self.assertEqual(tiles[0], (0, 384, 0, 384))
        self.assertEqual(tiles[-1][1], 1024)
        self.assertEqual(tiles[-1][3], 1024)

        with tempfile.TemporaryDirectory() as tmp:
            up_dir = os.path.join(tmp, "Upscale")
            os.makedirs(up_dir)
            with open(os.path.join(up_dir, "4x-UltraSharp.pth"), "wb") as f:
                f.write(b"stub")
            found = scan_upscalers(tmp)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["name"], "4x-UltraSharp")

        img = Image.new("RGB", (64, 48), color=(10, 20, 30))
        out = upscale_image_tiled(img, model_path=None, scale=2)
        self.assertEqual(out.size, (128, 96))


if __name__ == "__main__":
    unittest.main()
