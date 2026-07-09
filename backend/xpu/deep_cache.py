"""
Arc-Forge DeepCache (Temporal Feature Caching)
==============================================
Optimized calculation skipping for Intel Arc GPUs.
Caches high-resolution feature maps to skip redundant UNet passes.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple

from backend.xpu.architecture import get_high_resolution_blocks

class XPUDeepCache:
    """
    Caches and reuses UNet block outputs across sampling steps.
    """
    def __init__(self, model: nn.Module):
        self.model = model
        # Keyed by block name -> (input_signature, cached_output). The
        # signature guards against returning a stale tensor for a different
        # batch composition/resolution (e.g. cond+uncond batch size changes,
        # or a mid-generation resolution change) -- see _wrap_block.
        self.cache: Dict[str, Tuple[Any, Any]] = {}
        self.current_step = 0
        self.skip_interval = 1 # Default: Skip every other step for cached blocks
        self.enabled = True

        self._patch_high_res_blocks()

    def _patch_high_res_blocks(self):
        """
        Identify and patch high-resolution blocks (outer layers of the UNet).
        Uses the shared architecture registry so this agrees with
        block_manager.py on the same block boundaries. Not yet supported for
        MMDiT/Flux/SD3 (joint_blocks) -- patches zero blocks there rather than
        guessing at cacheable boundaries.
        """
        target_blocks = get_high_resolution_blocks(self.model, count=4)

        for name, block in target_blocks:
            self._wrap_block(name, block)

        print(f"[Arc-Forge] DeepCache: Patched {len(target_blocks)} high-res blocks for skipping.")

    def _wrap_block(self, name: str, block: nn.Module):
        original_forward = block.forward

        def wrapped_forward(*args, **kwargs):
            if not self.enabled:
                return original_forward(*args, **kwargs)

            # Signature guards the cache against a differently-shaped call
            # (e.g. cond/uncond batch composition or resolution changed
            # between steps) silently returning a wrong-shaped tensor.
            signature = args[0].shape if args and isinstance(args[0], torch.Tensor) else None

            is_skip_step = (self.current_step % (self.skip_interval + 1)) != 0

            if is_skip_step and name in self.cache:
                cached_signature, cached_value = self.cache[name]
                if cached_signature == signature:
                    return cached_value
                # Signature mismatch: cache is stale for this call, recompute below.

            res = original_forward(*args, **kwargs)

            if isinstance(res, torch.Tensor):
                self.cache[name] = (signature, res.detach())
            elif isinstance(res, tuple) and len(res) > 0 and isinstance(res[0], torch.Tensor):
                # UNet blocks often return tuples/lists
                self.cache[name] = (signature, res)

            return res

        block.forward = wrapped_forward

    def next_step(self):
        self.current_step += 1

    def reset(self):
        self.current_step = 0
        self.cache.clear()

def enable_deepcache_for_model(model: nn.Module, skip_interval: int = 1):
    """
    Main entry point to activate DeepCache for a model.
    """
    if not hasattr(model, '_xpu_deepcache'):
        model._xpu_deepcache = XPUDeepCache(model)
    
    model._xpu_deepcache.skip_interval = skip_interval
    model._xpu_deepcache.enabled = True
    return model
