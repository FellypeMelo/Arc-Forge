import pytest
import torch

from backend.xpu import stats


class _FakeXPU:
    def __init__(self, reserved, active):
        self._stats = {'reserved_bytes.all.current': reserved, 'active_bytes.all.current': active}

    def is_available(self):
        return True

    def memory_stats(self, device):
        return self._stats


def test_fragmentation_factor_computed_from_reserved_and_active(monkeypatch):
    fake = _FakeXPU(reserved=1000 * 1024 * 1024, active=600 * 1024 * 1024)
    monkeypatch.setattr(torch, "xpu", fake, raising=False)

    result = stats.get_xpu_fragmentation_stats(torch.device("cpu"))

    assert result["factor"] == pytest.approx(0.4)
    assert result["reserved_mb"] == 1000
    assert result["active_mb"] == 600
    assert result["free_internal_mb"] == 400


def test_fragmentation_factor_zero_when_nothing_reserved(monkeypatch):
    fake = _FakeXPU(reserved=0, active=0)
    monkeypatch.setattr(torch, "xpu", fake, raising=False)

    result = stats.get_xpu_fragmentation_stats(torch.device("cpu"))
    assert result["factor"] == 0.0


def test_fragmentation_stats_unavailable_when_no_xpu(monkeypatch):
    monkeypatch.delattr(torch, "xpu", raising=False)
    result = stats.get_xpu_fragmentation_stats(torch.device("cpu"))
    assert result == {"factor": 0.0, "reserved_mb": 0.0, "active_mb": 0.0, "free_internal_mb": 0.0}
