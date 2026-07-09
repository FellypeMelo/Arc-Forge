"""End-to-end OpenVINO UNet path test for Arc-Forge (Intel Arc / XPU).

Proves the *real* OpenVINO runtime works on the box: it loads a cached OV IR onto
the GPU via the shipping ``backend.openvino.get_components`` and drives one UNet
inference through ``OpenVINOUNetWrapper.forward`` with realistic diffusion tensors
(batched cond+uncond), then asserts a finite, correctly-shaped, non-constant noise
prediction. This exercises exactly the code paths that only fail against a real OV
model + GPU (scalar timestep port, dict-like ModelOutput unwrap, device transfer)
-- the parts unit tests with a fake UNet cannot cover.

Heavy + hardware/asset bound, so it is:
  * marked ``@pytest.mark.e2e`` (deselected by default via ``-m "not e2e"``), and
  * skipped unless a usable XPU, the OpenVINO stack, AND a *pre-converted* IR pair
    (base + _int8) are all present. It deliberately never triggers a fresh 7 GB IR
    conversion -- run the conversion out-of-band first (see docs/BENCHMARKS.md).

Run it explicitly on the Arc box::

    venv/Scripts/python.exe -m pytest tests/test_e2e_openvino.py -m e2e -s
"""

from __future__ import annotations

import glob
import os
import sys
import types
from unittest.mock import MagicMock

import pytest

# backend.openvino does `from modules import shared, paths` at import time, which
# runs argparse.parse_args() against pytest's argv and SystemExits. Inject stubs
# first (same pattern as tests/test_openvino_wrapper.py); real values are set
# per-test via monkeypatch on ov.shared / ov.paths.
sys.modules.setdefault("modules.shared", MagicMock())
sys.modules.setdefault("modules.paths", MagicMock())

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OV_ROOT = os.path.join(_REPO_ROOT, "models", "OpenVINO")
_CKPT_DIR = os.path.join(_REPO_ROOT, "models", "Stable-diffusion")


def _xpu_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _ov_available() -> bool:
    try:
        import openvino  # noqa: F401
        from optimum.intel import OVStableDiffusionXLPipeline  # noqa: F401
        return True
    except Exception:
        return False


def _find_ready_ir():
    """Return (model_hash, base_ir_dir, is_sdxl) for a cached IR that has BOTH a
    base and an _int8 build ready, or None. Never provokes a conversion."""
    for int8_index in glob.glob(os.path.join(_OV_ROOT, "*_int8", "model_index.json")):
        int8_dir = os.path.dirname(int8_index)
        model_hash = os.path.basename(int8_dir)[: -len("_int8")]
        base_dir = os.path.join(_OV_ROOT, model_hash)
        if os.path.isfile(os.path.join(base_dir, "model_index.json")):
            is_sdxl = os.path.isdir(os.path.join(base_dir, "text_encoder_2"))
            return model_hash, base_dir, is_sdxl
    return None


_SKIP_REASON = None
if not _xpu_available():
    _SKIP_REASON = "no usable XPU device (Intel Arc) available"
elif not _ov_available():
    _SKIP_REASON = "OpenVINO / optimum-intel not importable"
elif _find_ready_ir() is None:
    _SKIP_REASON = "no pre-converted OpenVINO IR (base + _int8) cached under models/OpenVINO"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or ""),
]


def _install_ov_stubs(monkeypatch, models_path, int8):
    """backend.openvino reads modules.shared.opts / modules.paths at call time."""
    from backend import openvino as ov
    opts = types.SimpleNamespace(
        openvino_enable=True, openvino_int8=int8, openvino_int8_dataset="",
        sdxl_crop_top=0, sdxl_crop_left=0,
    )
    monkeypatch.setattr(ov, "shared", types.SimpleNamespace(opts=opts))
    monkeypatch.setattr(ov, "paths", types.SimpleNamespace(models_path=models_path))
    return ov


@pytest.mark.parametrize("int8", [True, False], ids=["int8", "fp16"])
def test_ov_unet_runs_on_gpu(monkeypatch, int8):
    import torch

    model_hash, _base_dir, is_sdxl = _find_ready_ir()
    ov = _install_ov_stubs(monkeypatch, os.path.join(_REPO_ROOT, "models"), int8)

    # Any file path works: the hash routes to the cached IR, so no conversion runs.
    ckpts = glob.glob(os.path.join(_CKPT_DIR, "*.safetensors"))
    ckpt = ckpts[0] if ckpts else os.path.join(_CKPT_DIR, "dummy.safetensors")

    comps = ov.get_components(ckpt, model_hash, is_sdxl=is_sdxl)
    assert comps is not None and set(comps.keys()) == {"unet"}, comps
    wrapper = comps["unet"]

    # Realistic 512x512 SDXL/SD latents, batched cond+uncond (the shape that
    # exposed the scalar-timestep-port bug on the GPU plugin).
    dev = torch.device("xpu")
    b = 2
    x = torch.randn(b, 4, 64, 64, device=dev, dtype=torch.float32)
    timesteps = torch.full((b,), 500.0, device=dev, dtype=torch.float32)
    ctx_dim = 2048 if is_sdxl else 768
    context = torch.randn(b, 77, ctx_dim, device=dev, dtype=torch.float32)
    y = torch.randn(b, 2816, device=dev, dtype=torch.float32) if is_sdxl else None

    out = wrapper.forward(x, timesteps, context=context, y=y)

    assert out.shape == x.shape
    assert out.device.type == "xpu"
    assert torch.isfinite(out).all(), "OV UNet produced non-finite noise"
    # A real UNet noise prediction is not a constant field.
    assert out.float().std().item() > 1e-3, "OV UNet output is suspiciously constant"
