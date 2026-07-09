"""Unit tests for the OpenVINO UNet path (backend/openvino.py).

These cover the pure, host-side logic that does NOT need a real OV model or GPU:
  * SDXL time_ids reconstruction from the latent spatial size,
  * text_embeds split, input mapping for SD1.5 vs SDXL,
  * explicit ControlNet rejection (no silent no-op),
  * CACHE_DIR (compiled-blob) config assembly and INT8 cache-dir naming,
  * UNet-only component selection (VAE / text encoder stay on torch).

End-to-end generation through the OV runtime on real Arc hardware is a separate,
manual gate (see STATE.md) -- it needs an IR conversion + full pipeline run.
"""

import os
import sys
import types
from unittest.mock import MagicMock

import pytest
import torch

# backend.openvino does `from modules import shared, paths`. Importing the real
# modules.shared runs argparse.parse_args() at import time, which errors under
# pytest's argv. Inject lightweight stand-ins first (same pattern the other test
# modules use). Per-test we still monkeypatch ov.shared / ov.paths for control.
sys.modules.setdefault("modules.shared", MagicMock())
sys.modules.setdefault("modules.paths", MagicMock())

from backend import openvino as ov  # noqa: E402


class FakeOVUnet:
    """Stand-in for optimum-intel's OVModelUnet: records the call, returns noise."""

    def __init__(self):
        self.last = None

    def __call__(self, **kwargs):
        self.last = kwargs
        sample = kwargs["sample"]
        return (torch.zeros_like(sample),)


class FakeOVUnetModelOutput:
    """optimum returns a ModelOutput (OrderedDict subclass) even with
    return_dict=False, and its noise key is 'out_sample', not 'sample'."""

    def __init__(self):
        self.last = None

    def __call__(self, **kwargs):
        self.last = kwargs
        from collections import OrderedDict
        return OrderedDict(out_sample=torch.zeros_like(kwargs["sample"]))


def _opts(**kw):
    base = dict(
        sdxl_crop_top=0,
        sdxl_crop_left=0,
        openvino_enable=True,
        openvino_int8=False,
        openvino_int8_dataset="",
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


@pytest.fixture
def patched_opts(monkeypatch):
    def _apply(**kw):
        monkeypatch.setattr(ov, "shared", types.SimpleNamespace(opts=_opts(**kw)))
    return _apply


def test_is_sdxl_detection_from_config():
    w = ov.OpenVINOUNetWrapper(FakeOVUnet(), {"addition_embed_type": "text_time"})
    assert w.is_sdxl is True
    w2 = ov.OpenVINOUNetWrapper(FakeOVUnet(), {})
    assert w2.is_sdxl is False
    # Explicit override wins over config sniffing.
    w3 = ov.OpenVINOUNetWrapper(FakeOVUnet(), {"addition_embed_type": "text_time"}, is_sdxl=False)
    assert w3.is_sdxl is False


def test_controlnet_raises_explicitly(patched_opts):
    patched_opts()
    w = ov.OpenVINOUNetWrapper(FakeOVUnet(), {}, is_sdxl=False)
    x = torch.randn(1, 4, 64, 64)
    with pytest.raises(NotImplementedError):
        w.forward(
            x,
            torch.tensor([1.0]),
            context=torch.randn(1, 77, 768),
            control={"output": [torch.randn(1, 4, 64, 64)]},
        )


def test_sd15_forward_maps_inputs_without_added_cond(patched_opts):
    patched_opts()
    fake = FakeOVUnet()
    w = ov.OpenVINOUNetWrapper(fake, {}, is_sdxl=False)
    x = torch.randn(2, 4, 64, 64)
    out = w.forward(x, torch.tensor([1.0, 1.0]), context=torch.randn(2, 77, 768))
    assert out.shape == x.shape
    assert {"sample", "timestep", "encoder_hidden_states"} <= set(fake.last)
    # SD1.5 has no pooled/time conditioning.
    assert "text_embeds" not in fake.last
    assert "time_ids" not in fake.last
    assert fake.last["return_dict"] is False


def test_sdxl_time_ids_reconstruction_default(patched_opts):
    patched_opts(sdxl_crop_top=0, sdxl_crop_left=0)
    fake = FakeOVUnet()
    w = ov.OpenVINOUNetWrapper(fake, {}, is_sdxl=True)
    x = torch.randn(1, 4, 128, 128)  # 128 * 8 = 1024 px
    y = torch.randn(1, 2816)         # 1280 text_embeds + 1536 Fourier time embed
    out = w.forward(x, torch.tensor([1.0]), context=torch.randn(1, 77, 2048), y=y)
    assert out.shape == x.shape

    text_embeds = fake.last["text_embeds"]
    time_ids = fake.last["time_ids"]
    assert text_embeds.shape == (1, 1280)
    assert torch.allclose(text_embeds, y[..., :1280].float())
    # Standard txt2img: orig == target == actual pixel size, crop 0.
    assert time_ids.tolist() == [[1024, 1024, 0, 0, 1024, 1024]]


def test_sdxl_time_ids_respects_crop_and_nonsquare_batch(patched_opts):
    patched_opts(sdxl_crop_top=32, sdxl_crop_left=16)
    fake = FakeOVUnet()
    w = ov.OpenVINOUNetWrapper(fake, {}, is_sdxl=True)
    x = torch.randn(3, 4, 96, 64)  # h=768, w=512
    y = torch.randn(3, 2816)
    w.forward(x, torch.tensor([1.0, 1.0, 1.0]), context=torch.randn(3, 77, 2048), y=y)
    time_ids = fake.last["time_ids"]
    assert time_ids.shape == (3, 6)
    assert time_ids[0].tolist() == [768, 512, 32, 16, 768, 512]


def test_sdxl_missing_y_raises(patched_opts):
    patched_opts()
    w = ov.OpenVINOUNetWrapper(FakeOVUnet(), {}, is_sdxl=True)
    with pytest.raises(ValueError):
        w.forward(
            torch.randn(1, 4, 64, 64),
            torch.tensor([1.0]),
            context=torch.randn(1, 77, 2048),
            y=None,
        )


def test_timestep_collapsed_to_single_element(patched_opts):
    # The exported OV UNet has a scalar timestep port (shape [1]); Forge passes a
    # per-batch timestep (shape [B]). The wrapper must collapse it to [1] or the OV
    # GPU plugin rejects it ("model input (shape=[1]) and tensor (shape=[2])").
    patched_opts()
    fake = FakeOVUnet()
    w = ov.OpenVINOUNetWrapper(fake, {}, is_sdxl=False)
    x = torch.randn(2, 4, 64, 64)
    w.forward(x, torch.tensor([7.0, 7.0]), context=torch.randn(2, 77, 768))
    assert tuple(fake.last["timestep"].shape) == (1,)
    assert float(fake.last["timestep"][0]) == 7.0


def test_modeloutput_dict_result_unwrapped(patched_opts):
    # optimum returns a dict-like ModelOutput keyed 'out_sample' (not 'sample'):
    # the wrapper must unwrap the first value, not choke on the container.
    patched_opts()
    fake = FakeOVUnetModelOutput()
    w = ov.OpenVINOUNetWrapper(fake, {}, is_sdxl=False)
    x = torch.randn(2, 4, 64, 64)
    out = w.forward(x, torch.tensor([1.0, 1.0]), context=torch.randn(2, 77, 768))
    assert torch.is_tensor(out)
    assert out.shape == x.shape


def test_output_dtype_and_device_preserved(patched_opts):
    patched_opts()
    w = ov.OpenVINOUNetWrapper(FakeOVUnet(), {}, is_sdxl=False)
    x = torch.randn(1, 4, 64, 64, dtype=torch.float32)
    out = w.forward(x, torch.tensor([1.0]), context=torch.randn(1, 77, 768))
    assert out.dtype == x.dtype
    assert out.device == x.device


def test_kmodel_contract_attributes_present():
    # KModel reads storage_dtype/computation_dtype; UnetPatcher reads *_device.
    w = ov.OpenVINOUNetWrapper(FakeOVUnet(), {}, is_sdxl=False)
    for attr in ("storage_dtype", "computation_dtype", "dtype",
                 "load_device", "offload_device", "initial_device"):
        assert hasattr(w, attr), attr


def test_cache_dir_int8_suffix(monkeypatch, tmp_path):
    monkeypatch.setattr(ov, "paths", types.SimpleNamespace(models_path=str(tmp_path)))
    base = ov.get_cache_dir("abc123", int8=False)
    int8 = ov.get_cache_dir("abc123", int8=True)
    int4 = ov.get_cache_dir("abc123", int4=True)
    assert base.endswith("abc123")
    assert int8.endswith("abc123_int8")
    assert int4.endswith("abc123_int4")
    assert os.path.isdir(base) and os.path.isdir(int8) and os.path.isdir(int4)


def test_ov_load_config_sets_compiled_cache_dir(tmp_path):
    cfg = ov._ov_load_config(str(tmp_path))
    assert "CACHE_DIR" in cfg
    assert os.path.isdir(cfg["CACHE_DIR"])
    assert str(tmp_path) in cfg["CACHE_DIR"]


def test_quantization_config_none_when_disabled():
    assert ov._quantization_config(False) is None
    assert ov._quantization_config(0) is None
    assert ov._quantization_config(16) is None


def test_quantization_config_bits(monkeypatch):
    monkeypatch.setattr(ov, "shared", types.SimpleNamespace(opts=_opts(openvino_int8_dataset="")))
    cfg8 = ov._quantization_config(8)
    cfg4 = ov._quantization_config(4)
    assert getattr(cfg8, "bits", None) == 8
    assert getattr(cfg4, "bits", None) == 4


def test_get_components_returns_unet_only(monkeypatch, tmp_path):
    # Pretend the IR is already exported so no conversion/GPU work happens.
    monkeypatch.setattr(ov, "paths", types.SimpleNamespace(models_path=str(tmp_path)))
    monkeypatch.setattr(ov, "shared", types.SimpleNamespace(opts=_opts(openvino_int8=False)))

    ir_dir = os.path.join(str(tmp_path), "OpenVINO", "hhh")
    os.makedirs(ir_dir, exist_ok=True)
    open(os.path.join(ir_dir, "model_index.json"), "w").close()

    class FakeUnet:
        config = {"addition_embed_type": None}

    class FakePipe:
        def __init__(self):
            self.unet = FakeUnet()
            self.vae_decoder = object()
            self.text_encoder = object()

        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

    monkeypatch.setattr(ov, "OVStableDiffusionPipeline", FakePipe)

    comps = ov.get_components("dummy.safetensors", "hhh", is_sdxl=False)
    assert comps is not None
    # UNet only: VAE and text encoder deliberately stay on the torch path.
    assert set(comps.keys()) == {"unet"}
    assert isinstance(comps["unet"], ov.OpenVINOUNetWrapper)
