"""
Arc-Forge Memory Management
===========================
XPU memory utilities for Intel Arc GPUs.
Uses torch.xpu.mem_get_info() when available so system-wide allocations
(desktop, Level-Zero driver, other processes) are accounted for honestly.
"""

import torch
from typing import Optional, Tuple

from .device import is_xpu_available


def get_free_memory(
    device: Optional[torch.device] = None,
    torch_free_too: bool = False,
) -> int | Tuple[int, int]:
    """Get free XPU memory in bytes (or (total_free, torch_pool_free))."""
    if not is_xpu_available():
        return (0, 0) if torch_free_too else 0

    try:
        if device is None:
            device = torch.device("xpu", torch.xpu.current_device())

        stats = torch.xpu.memory_stats(device)
        mem_active = stats.get("active_bytes.all.current", 0)
        mem_reserved = stats.get("reserved_bytes.all.current", 0)
        mem_free_torch = max(0, mem_reserved - mem_active)

        if hasattr(torch.xpu, "mem_get_info"):
            try:
                driver_free, _ = torch.xpu.mem_get_info(device)
                mem_free_total = int(driver_free) + mem_free_torch
                return (mem_free_total, mem_free_torch) if torch_free_too else mem_free_total
            except Exception:
                pass

        total_memory = torch.xpu.get_device_properties(device).total_memory
        mem_free_xpu = max(0, total_memory - mem_reserved)
        mem_free_total = mem_free_xpu + mem_free_torch

        if torch_free_too:
            return (mem_free_total, mem_free_torch)
        return mem_free_total

    except Exception:
        return (0, 0) if torch_free_too else 0


def get_memory_stats(device: Optional[torch.device] = None) -> dict:
    """Get detailed XPU memory statistics (in MB)."""
    if not is_xpu_available():
        return {"available": False}

    try:
        if device is None:
            device = torch.device("xpu", torch.xpu.current_device())

        props = torch.xpu.get_device_properties(device)
        stats = torch.xpu.memory_stats(device)

        total = int(props.total_memory)
        reserved = int(stats.get("reserved_bytes.all.current", 0))
        active = int(stats.get("active_bytes.all.current", 0))
        driver_free = None
        if hasattr(torch.xpu, "mem_get_info"):
            try:
                driver_free, driver_total = torch.xpu.mem_get_info(device)
                if driver_total:
                    total = int(driver_total)
            except Exception:
                driver_free = None

        free = int(driver_free) if driver_free is not None else max(0, total - reserved)
        used = max(0, total - free)

        return {
            "available": True,
            "total_mb": round(total / (1024**2), 2),
            "reserved_mb": round(reserved / (1024**2), 2),
            "active_mb": round(active / (1024**2), 2),
            "free_mb": round(free / (1024**2), 2),
            "used_mb": round(used / (1024**2), 2),
            "utilization_percent": round((used / total) * 100, 1) if total > 0 else 0.0,
        }

    except Exception as e:
        return {"available": False, "error": str(e)}


def empty_cache() -> None:
    """Clear XPU memory cache."""
    if is_xpu_available():
        try:
            torch.xpu.empty_cache()
        except Exception:
            pass


def synchronize(device: Optional[torch.device] = None) -> None:
    """Synchronize XPU device."""
    if is_xpu_available():
        try:
            if device is None:
                torch.xpu.synchronize()
            else:
                torch.xpu.synchronize(device)
        except Exception:
            pass
