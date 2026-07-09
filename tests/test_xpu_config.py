import torch

from backend.xpu import config, device


def test_get_optimal_settings_known_model():
    settings = config.get_optimal_settings("B580")
    assert settings["vram_gb"] == 12
    assert settings["vae_tiled"] is True
    assert settings["model"] == "B580"
    assert settings["auto_detected"] is True


def test_get_optimal_settings_unknown_model_uses_safe_defaults():
    settings = config.get_optimal_settings("Z9999")
    assert settings["model"] == "Z9999"
    assert settings["vram_mode"] == "low"
    assert settings["auto_detected"] is True


def test_get_optimal_settings_no_model_not_marked_auto_detected(monkeypatch):
    # get_optimal_settings(None) falls back to real hardware auto-detection,
    # which would make this test's outcome depend on the machine it runs on
    # (this dev box happens to have a real XPU device). Force the "nothing
    # detected" branch explicitly instead.
    monkeypatch.setattr(device, "get_arc_model", lambda device_id=0: None)
    settings = config.get_optimal_settings(None)
    assert settings["auto_detected"] is False


def test_should_use_tiled_vae_threshold():
    assert config.should_use_tiled_vae(8) is True
    assert config.should_use_tiled_vae(11.9) is True
    assert config.should_use_tiled_vae(12) is False
    assert config.should_use_tiled_vae(16) is False


def test_get_vram_mode_for_gpu_buckets():
    assert config.get_vram_mode_for_gpu(16) == "normal"
    assert config.get_vram_mode_for_gpu(12) == "normal"
    assert config.get_vram_mode_for_gpu(8) == "low"
    assert config.get_vram_mode_for_gpu(6) == "low"
    assert config.get_vram_mode_for_gpu(4) == "no_vram"


def test_precision_mode_controls_optimal_dtype():
    try:
        config.set_precision_mode("Auto (FP16)")
        assert config.get_optimal_dtype() == torch.float16

        config.set_precision_mode("FP8 (Turbo)")
        assert config.get_optimal_dtype() == torch.float8_e4m3fn
    finally:
        config.set_precision_mode("Auto (FP16)")  # avoid leaking state into other tests


def test_native_attention_toggle_defaults_enabled():
    try:
        assert config.is_native_attention_enabled() is True

        config.set_native_attention_enabled(False)
        assert config.is_native_attention_enabled() is False
    finally:
        config.set_native_attention_enabled(True)  # avoid leaking state into other tests


def test_channels_last_toggle_defaults_enabled():
    try:
        assert config.is_channels_last_enabled() is True

        config.set_channels_last_enabled(False)
        assert config.is_channels_last_enabled() is False
    finally:
        config.set_channels_last_enabled(True)  # avoid leaking state into other tests
