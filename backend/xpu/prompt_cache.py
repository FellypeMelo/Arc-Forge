"""
Arc-Forge Prompt Embedding Cache
================================
Thread-safe byte-bounded LRU cache for CPU-pinned text embeddings.
Avoids re-running heavy text encoders (Qwen3.5-9B, Qwen3-4B, T5-XXL) when
iterating on seeds, samplers, steps, or resolutions with the same prompt.
"""

from collections import OrderedDict
import hashlib
import json
import threading
from typing import Any, Callable, Optional
import torch


def _tensor_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.element_size() * obj.nelement()
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


def _move_to_cpu_detached(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _move_to_cpu_detached(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_cpu_detached(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_cpu_detached(v) for v in obj)
    return obj


class PromptEmbeddingCache:
    """Byte-bounded thread-safe LRU cache for text conditioning tensors."""

    def __init__(self, max_bytes: int = 256 * 1024 * 1024):
        self._max_bytes = max_bytes
        self._bytes_used = 0
        self._entries: "OrderedDict[str, tuple[Any, int]]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(model_id: str, arch: str, prompt: str, negative_prompt: str = "", extra: Optional[dict] = None) -> str:
        payload = json.dumps(
            {
                "model_id": model_id,
                "arch": arch,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "extra": extra or {},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return item[0]

    def put(self, key: str, value: Any) -> None:
        cpu_val = _move_to_cpu_detached(value)
        nbytes = max(1, _tensor_bytes(cpu_val))
        if nbytes > self._max_bytes:
            return
        with self._lock:
            if key in self._entries:
                _, old_bytes = self._entries.pop(key)
                self._bytes_used -= old_bytes

            while self._entries and (self._bytes_used + nbytes) > self._max_bytes:
                _, (_, evicted_bytes) = self._entries.popitem(last=False)
                self._bytes_used -= evicted_bytes

            self._entries[key] = (cpu_val, nbytes)
            self._bytes_used += nbytes

    def get_or_compute(self, key: str, compute_fn: Callable[[], Any]) -> Any:
        cached = self.get(key)
        if cached is not None:
            return cached
        val = compute_fn()
        self.put(key, val)
        return val

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes_used = 0

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes_used


_PROMPT_CACHE = PromptEmbeddingCache()


def get_prompt_cache() -> PromptEmbeddingCache:
    return _PROMPT_CACHE
