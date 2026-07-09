"""
Tests for the Arc-Forge model-size-aware FP8 gate in memory_management.unet_dtype.

FP8 storage on Arc buys VRAM but no compute speedup (weights are dequantized to
FP16 before every matmul). So on "Auto" precision the UNet should stay FP16-resident
whenever it fits with headroom, and only fall back to FP8 when the FP16 weights would
not fit. An explicit "FP8 (Turbo)" choice must always win.
"""

import torch
import pytest

import backend.memory_management as mm


# Approx parameter counts for the models the gate must classify on a 12GB card.
SDXL_PARAMS = 2_600_000_000    # ~5.2GB in FP16 -- fits in the 60% budget (7.4GB)
FLUX_PARAMS = 12_000_000_000   # ~24GB in FP16 -- does not fit
TOTAL_VRAM_12GB_MB = 12288


@pytest.fixture
def arc_auto_precision(monkeypatch):
    """Force the XPU 'Auto' path: Intel XPU present, 12GB VRAM, Auto (not FP8 Turbo)."""
    monkeypatch.setattr(mm, "is_intel_xpu", lambda: True)
    monkeypatch.setattr(mm, "total_vram", TOTAL_VRAM_12GB_MB, raising=False)
    # 'Auto' precision mode -> get_optimal_dtype returns FP16, not FP8.
    import backend.xpu.config as cfg
    monkeypatch.setattr(cfg, "get_optimal_dtype", lambda: torch.float16)
    # The FP16-resident fall-through path asks should_use_fp16; on XPU it's True.
    monkeypatch.setattr(mm, "should_use_fp16", lambda *a, **k: True)
    # Ensure no CLI dtype override is forcing a result.
    for flag in ("unet_in_bf16", "unet_in_fp16", "unet_in_fp8_e4m3fn", "unet_in_fp8_e5m2"):
        monkeypatch.setattr(mm.args, flag, False, raising=False)


def test_sdxl_stays_fp16_resident_when_it_fits(arc_auto_precision):
    # SDXL (~5.2GB FP16) fits the 60% budget on 12GB -> keep FP16, skip FP8 dequant path.
    assert mm.unet_dtype(model_params=SDXL_PARAMS) == torch.float16


def test_flux_falls_back_to_fp8_when_it_does_not_fit(arc_auto_precision):
    # Flux (~24GB FP16) cannot fit 12GB -> FP8 storage is the only option.
    assert mm.unet_dtype(model_params=FLUX_PARAMS) == torch.float8_e4m3fn


def test_unknown_model_size_is_conservative_fp8(arc_auto_precision):
    # model_params == 0 (size unknown) preserves the old safe behavior: auto-FP8.
    assert mm.unet_dtype(model_params=0) == torch.float8_e4m3fn


def test_explicit_fp8_turbo_always_wins_even_if_model_fits(arc_auto_precision, monkeypatch):
    # User picked "FP8 (Turbo)" -> honored regardless of fit.
    import backend.xpu.config as cfg
    monkeypatch.setattr(cfg, "get_optimal_dtype", lambda: torch.float8_e4m3fn)
    assert mm.unet_dtype(model_params=SDXL_PARAMS) == torch.float8_e4m3fn


def test_cli_fp16_override_bypasses_arc_gate(arc_auto_precision, monkeypatch):
    # --unet-in-fp16 short-circuits before the Arc policy regardless of size.
    monkeypatch.setattr(mm.args, "unet_in_fp16", True, raising=False)
    assert mm.unet_dtype(model_params=FLUX_PARAMS) == torch.float16
