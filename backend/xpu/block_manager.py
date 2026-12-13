"""
Arc-Forge UNet/DiT Block Manager
================================
Just-in-time sub-module offloading for Intel Arc GPUs.
Splits large models (UNet/Flux/MMDiT/DiT) into execution blocks to minimize
peak VRAM, reusing read-only pinned CPU master copies for parameters and buffers
(eliminating redundant GPU->CPU copies) and prefetching the next block on the
mover XPU stream without duplicate `.to()` calls.
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn

from backend.xpu.architecture import get_execution_blocks


class XPUBlockManager:
    """Manages the residency of model execution blocks on the XPU device."""

    def __init__(self, model: nn.Module, enable_prefetch: bool = True):
        self.model = model
        self.blocks: List[nn.Module] = []
        self.current_block_index = -1
        try:
            self.device = next(model.parameters()).device
        except StopIteration:
            self.device = torch.device("cpu")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            self.target_device = torch.device("xpu", torch.xpu.current_device())
        else:
            self.target_device = self.device
        self.offload_device = torch.device("cpu")
        self.enable_prefetch = enable_prefetch

        # (block_index, 'p'|'b', tensor_index) -> immutable pinned CPU master tensor.
        self._pinned_staging: Dict[Tuple[int, str, int], torch.Tensor] = {}
        self._prefetched_index = -1
        self._prefetch_event = None

        self._identify_blocks()
        self._patch_forward()

    def _identify_blocks(self):
        self.blocks = get_execution_blocks(self.model)
        print(f"[Arc-Forge] Block Manager: Identified {len(self.blocks)} execution blocks.")

    def _patch_forward(self):
        for i, block in enumerate(self.blocks):
            if getattr(block, "_xpu_orig_forward", None) is not None:
                continue
            original_forward = block.forward
            block._xpu_orig_forward = original_forward

            def make_wrapped_forward(idx, blk, orig_f):
                def wrapped_forward(*args, **kwargs):
                    self._ensure_block_on_device(idx, blk)
                    return orig_f(*args, **kwargs)

                return wrapped_forward

            block.forward = make_wrapped_forward(i, block, original_forward)

    def invalidate_cache(self):
        """Clear cached CPU master copies (must be called after LoRA patching)."""
        self._pinned_staging.clear()
        self._prefetched_index = -1
        self._prefetch_event = None

    def _get_or_create_pinned_cpu_copy(self, key: Tuple[int, str, int], tensor_data: torch.Tensor) -> torch.Tensor:
        staging = self._pinned_staging.get(key)
        if staging is not None and staging.shape == tensor_data.shape and staging.dtype == tensor_data.dtype:
            # Weights are immutable during inference; reuse pinned CPU copy without D2H transfer.
            return staging

        staging = torch.empty_like(tensor_data, device=self.offload_device)
        if self.target_device.type == "xpu":
            try:
                staging = staging.pin_memory()
            except Exception:
                pass
        staging.copy_(tensor_data, non_blocking=(tensor_data.device.type != "cpu"))
        self._pinned_staging[key] = staging
        return staging

    def _cache_block_cpu_master(self, index: int, block: nn.Module):
        """Snapshot CPU tensors into pinned cache before H2D transfer."""
        for param_idx, p in enumerate(block.parameters()):
            if p.data.device.type == "cpu":
                self._get_or_create_pinned_cpu_copy((index, "p", param_idx), p.data)
        for buf_idx, b in enumerate(block.buffers()):
            if b.data.device.type == "cpu":
                self._get_or_create_pinned_cpu_copy((index, "b", buf_idx), b.data)

    def _offload_block(self, index: int):
        block = self.blocks[index]
        for param_idx, p in enumerate(block.parameters()):
            p.data = self._get_or_create_pinned_cpu_copy((index, "p", param_idx), p.data)
        for buf_idx, b in enumerate(block.buffers()):
            b.data = self._get_or_create_pinned_cpu_copy((index, "b", buf_idx), b.data)

    def _prefetch_next_block(self, next_index: int):
        if not self.enable_prefetch or next_index >= len(self.blocks):
            return
        try:
            from backend import stream

            if not stream.should_use_stream():
                return
            next_block = self.blocks[next_index]
            self._cache_block_cpu_master(next_index, next_block)
            with stream.stream_context()(stream.mover_stream):
                next_block.to(self.target_device, non_blocking=True)
                self._prefetch_event = stream.mover_stream.record_event()
            self._prefetched_index = next_index
        except Exception:
            self._prefetched_index = -1
            self._prefetch_event = None

    def _ensure_block_on_device(self, index: int, block: nn.Module):
        if self.current_block_index == index:
            return

        was_prefetched = self._prefetch_event is not None and self._prefetched_index == index
        if was_prefetched:
            try:
                from backend import stream

                if stream.current_stream is not None:
                    stream.current_stream.wait_event(self._prefetch_event)
            except Exception:
                was_prefetched = False
            self._prefetch_event = None
            self._prefetched_index = -1

        if self.current_block_index != -1:
            self._offload_block(self.current_block_index)

        if not was_prefetched:
            self._cache_block_cpu_master(index, block)
            block.to(self.target_device, non_blocking=True)

        self.current_block_index = index
        self._prefetch_next_block(index + 1)

    def offload_all(self):
        """Flush the active block back to CPU (used between isolated stages)."""
        if self.current_block_index != -1:
            self._offload_block(self.current_block_index)
            self.current_block_index = -1
        self._prefetched_index = -1
        self._prefetch_event = None


def patch_model_for_block_offload(model: nn.Module, enable_prefetch: bool = True):
    """Activate block-level offloading for a model."""
    if not hasattr(model, "_xpu_block_manager"):
        model._xpu_block_manager = XPUBlockManager(model, enable_prefetch=enable_prefetch)
    return model
