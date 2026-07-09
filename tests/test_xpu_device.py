import pytest
import torch

from backend.xpu import device


def test_is_xpu_available_matches_torch():
    assert device.is_xpu_available() == (hasattr(torch, 'xpu') and torch.xpu.is_available())


def test_get_arc_model_recognizes_known_models(monkeypatch):
    monkeypatch.setattr(device, "is_xpu_available", lambda: True)
    monkeypatch.setattr(device, "get_device_name", lambda device_id=0: "Intel(R) Arc(TM) B580 Graphics")
    assert device.get_arc_model() == "B580"


def test_get_arc_model_generic_arc_naming(monkeypatch):
    monkeypatch.setattr(device, "get_device_name", lambda device_id=0: "Intel(R) Arc(TM) Graphics (Future Model)")
    assert device.get_arc_model() == "Arc (Unknown Model)"


def test_get_arc_model_non_arc_device(monkeypatch):
    monkeypatch.setattr(device, "get_device_name", lambda device_id=0: "Intel(R) UHD Graphics 770")
    assert device.get_arc_model() is None


def test_get_arc_model_no_device(monkeypatch):
    monkeypatch.setattr(device, "get_device_name", lambda device_id=0: None)
    assert device.get_arc_model() is None


def test_is_arc_gpu_reflects_model_detection(monkeypatch):
    monkeypatch.setattr(device, "get_arc_model", lambda device_id=0: "A770")
    assert device.is_arc_gpu() is True

    monkeypatch.setattr(device, "get_arc_model", lambda device_id=0: None)
    assert device.is_arc_gpu() is False


def test_get_device_info_when_unavailable(monkeypatch):
    monkeypatch.setattr(device, "is_xpu_available", lambda: False)
    info = device.get_device_info()
    assert info == {"available": False}
