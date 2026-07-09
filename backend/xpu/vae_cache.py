"""
Arc-Forge VAE Tile Content Cache
================================
Exact-match caching of decoded VAE tile outputs, keyed by content hash.

This is a dedup cache for byte-identical latents (e.g. repeated live-preview
decodes of an unchanged region) -- an MD5 hash of the raw tensor bytes only
matches when the content is identical, not merely visually similar. There is
no perceptual/fuzzy matching here; treat any "similar tile" framing as future
work, not current behavior.
"""

import torch
import hashlib
from typing import Callable, Dict, Optional, Tuple

class XPUVAECache:
    """
    Caches and reuses VAE tile outputs based on exact latent content hashes.
    Bounded by an approximate RAM budget (not tile count), since tile size
    varies with resolution.
    """
    def __init__(self, max_bytes: int = 512 * 1024 * 1024):
        self.cache: Dict[str, torch.Tensor] = {}
        self._order: list = []
        self._bytes_used = 0
        self._max_bytes = max_bytes

    def _hash(self, latent_tile: torch.Tensor) -> str:
        """Stable content hash over the raw tensor bytes -- exact match only.

        No downsampling: avg-pooling before hashing (a prior version of this
        cache did this "to keep hashing cheap") is lossy -- distinct latents
        can share the same pooled average and collide, silently returning a
        stale decode for different content. A latent tile is small enough
        (tens of KB) that hashing it directly is already cheap.
        """
        data = latent_tile.detach().cpu().numpy().tobytes()
        return hashlib.md5(data).hexdigest()

    def get_or_decode(self, latent_tile: torch.Tensor, decode_fn: Callable[[], torch.Tensor]) -> Tuple[torch.Tensor, bool]:
        """
        Return the cached decode for latent_tile's content hash, or call
        decode_fn() and store its result on a miss. Returns (result, was_cached).
        Hashing once here (instead of once in a separate lookup() call and
        again in store()) avoids paying for it twice per decode.
        """
        h = self._hash(latent_tile)
        cached = self.cache.get(h)
        if cached is not None:
            return cached, True

        result = decode_fn()
        self._store(h, result)
        return result, False

    def _store(self, tile_hash: str, pixel_tile: torch.Tensor):
        cpu_tile = pixel_tile.detach().cpu()
        tile_bytes = cpu_tile.element_size() * cpu_tile.nelement()

        while self._order and (self._bytes_used + tile_bytes) > self._max_bytes:
            oldest_hash = self._order.pop(0)
            evicted = self.cache.pop(oldest_hash, None)
            if evicted is not None:
                self._bytes_used -= evicted.element_size() * evicted.nelement()

        self.cache[tile_hash] = cpu_tile
        self._order.append(tile_hash)
        self._bytes_used += tile_bytes

    def clear(self):
        self.cache.clear()
        self._order.clear()
        self._bytes_used = 0

# Global singleton
_VAE_CACHE = XPUVAECache()

def get_vae_cache():
    return _VAE_CACHE
