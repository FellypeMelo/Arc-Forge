#!/usr/bin/env python3
"""Auxiliary XPU VRAM probe for the txt2img benchmark.

The stock ``GET /sdapi/v1/memory`` route only reports GPU peaks under a ``cuda``
key gated on ``torch.cuda.is_available()``. On a native torch-XPU (Intel Arc)
build that branch is False, so ``bench_txt2img.query_vram_peak`` returns None.

This module reads the true per-process XPU allocator peak via
``torch.xpu.max_memory_allocated``. It only reflects the peak of the process it
runs in, so it is meaningful when executed *inside the server process* (e.g.
imported by an instrumentation hook), not from a separate bench client.

Usage patterns
--------------
* As a CLI, in the same venv, to snapshot the current XPU allocator peak::

    venv/Scripts/python.exe tests/e2e/xpu_mem_probe.py

* Programmatically, to bracket a generation inside the server process::

    from tests.e2e.xpu_mem_probe import reset_peak, read_peak_mb
    reset_peak()
    ...  # run generation
    peak_mb = read_peak_mb()

Importing this module never requires an XPU; the functions degrade gracefully.
"""

from __future__ import annotations

import json
from typing import Optional


def _xpu_available() -> bool:
    try:
        import torch
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    except Exception:
        return False


def reset_peak(device: Optional[int] = None) -> bool:
    """Reset the XPU allocator peak counter. Returns success."""
    if not _xpu_available():
        return False
    try:
        import torch
        torch.xpu.reset_peak_memory_stats(device)
        return True
    except Exception:
        return False


def read_peak_mb(device: Optional[int] = None) -> Optional[float]:
    """Return the XPU max-allocated bytes since last reset, in MB (or None)."""
    if not _xpu_available():
        return None
    try:
        import torch
        peak = torch.xpu.max_memory_allocated(device)
        return round(float(peak) / (1024 ** 2), 1)
    except Exception:
        return None


def read_reserved_peak_mb(device: Optional[int] = None) -> Optional[float]:
    """Return the XPU max-reserved bytes since last reset, in MB (or None)."""
    if not _xpu_available():
        return None
    try:
        import torch
        peak = torch.xpu.max_memory_reserved(device)
        return round(float(peak) / (1024 ** 2), 1)
    except Exception:
        return None


def snapshot() -> dict:
    """Return a small dict describing current XPU memory peaks."""
    return {
        "xpu_available": _xpu_available(),
        "max_allocated_mb": read_peak_mb(),
        "max_reserved_mb": read_reserved_peak_mb(),
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2))
