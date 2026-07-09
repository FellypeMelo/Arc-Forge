"""
Arc-Forge XPU Statistics
========================
Memory fragmentation analysis for Intel Arc GPUs.
"""

import torch
from typing import Dict, Any

def get_xpu_fragmentation_stats(device: torch.device) -> Dict[str, Any]:
    """
    Calculate memory fragmentation statistics for an XPU device.
    
    Fragmentation Factor = (Reserved - Active) / Reserved
    If Reserved is 0, Factor is 0.
    """
    if not hasattr(torch, 'xpu') or not torch.xpu.is_available():
        return {"factor": 0.0, "reserved": 0, "active": 0}
    
    try:
        stats = torch.xpu.memory_stats(device)
        reserved = stats.get('reserved_bytes.all.current', 0)
        active = stats.get('active_bytes.all.current', 0)
        
        factor = (reserved - active) / reserved if reserved > 0 else 0.0
        
        return {
            "factor": factor,
            "reserved_mb": reserved / (1024 * 1024),
            "active_mb": active / (1024 * 1024),
            "free_internal_mb": (reserved - active) / (1024 * 1024)
        }
    except Exception:
        return {"factor": 0.0, "reserved_mb": 0, "active_mb": 0, "free_internal_mb": 0}

