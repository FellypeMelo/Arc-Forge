"""
Arc-Forge Backend Configuration & Path Registry
===============================================
Self-contained backend options, paths, and file hashing.
"""

from dataclasses import dataclass
import hashlib
import os
from typing import Dict, Tuple


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
models_path = os.environ.get("ARC_FORGE_MODELS_DIR") or os.path.join(_REPO_ROOT, "models")
outputs_path = os.environ.get("ARC_FORGE_OUTPUTS_DIR") or os.path.join(_REPO_ROOT, "outputs")


@dataclass
class BackendOptions:
    emphasis: str = "Original"
    sd3_enable_t5: bool = True
    sdxl_crop_left: int = 0
    sdxl_crop_top: int = 0
    sdxl_refiner_high_aesthetic_score: float = 6.0
    sdxl_refiner_low_aesthetic_score: float = 2.5
    arc_memory_headroom: int = 2048


opts = BackendOptions()

_HASH_CACHE: Dict[Tuple[str, float, int], str] = {}


def sha256_file(path: str) -> str:
    """Compute (and cache in memory by path/mtime/size) a file's SHA-256 hex digest."""
    st = os.stat(path)
    cache_key = (os.path.abspath(path), st.st_mtime, st.st_size)
    cached = _HASH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _HASH_CACHE[cache_key] = digest
    return digest
