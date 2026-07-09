"""
Arc-Forge UNet Block Manager
============================
Just-in-time sub-module offloading for Intel Arc GPUs.
Splits large models (UNet/Transformers) into execution blocks to minimize peak VRAM.
"""

import torch
import torch.nn as nn
from typing import List, Any

from backend.xpu.architecture import get_execution_blocks

class XPUBlockManager:
    """
    Manages the residency of model blocks on the XPU device.
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.blocks: List[nn.Module] = []
        self.current_block_index = -1
        self.device = next(model.parameters()).device
        self.target_device = torch.device("xpu", torch.xpu.current_device())
        self.offload_device = torch.device("cpu")
        
        # (block_index, param_index) -> persistent pinned CPU staging tensor.
        # Keyed positionally, not by Parameter object id(): nn.Module.to()
        # may or may not preserve Parameter identity across calls depending on
        # torch version, but block.parameters() always yields the same
        # parameters in the same order for a given block.
        self._pinned_staging = {}

        self._identify_blocks()
        self._patch_forward()

    def _identify_blocks(self):
        """
        Identify logical blocks based on model architecture (see
        backend.xpu.architecture for the shared recognition logic, also used
        by DeepCache so both agree on the same block boundaries).
        """
        self.blocks = get_execution_blocks(self.model)
        print(f"[Arc-Forge] Block Manager: Identified {len(self.blocks)} execution blocks.")

    def _patch_forward(self):
        """
        Wraps each block's forward method to ensure it's on XPU during execution.
        """
        for i, block in enumerate(self.blocks):
            original_forward = block.forward
            
            def make_wrapped_forward(idx, blk, orig_f):
                def wrapped_forward(*args, **kwargs):
                    self._ensure_block_on_device(idx, blk)
                    res = orig_f(*args, **kwargs)
                    # We don't offload immediately after; we offload when the NEXT block is needed
                    # to allow for potential reuse or simpler logic.
                    return res
                return wrapped_forward
                
            block.forward = make_wrapped_forward(i, block, original_forward)

    def _ensure_block_on_device(self, index: int, block: nn.Module):
        """
        Moves the requested block to XPU and offloads the previous one if needed.
        Uses Pinned Memory for near-instant zero-copy DMA transfers.
        """
        if self.current_block_index == index:
            return

        # 1. Offload previous block
        if self.current_block_index != -1:
            prev_index = self.current_block_index
            prev_block = self.blocks[prev_index]
            # A plain `.to(cpu)` always allocates a fresh, unpinned CPU tensor
            # -- pinned status can't survive a device round-trip -- so pinning
            # after every offload (the previous approach) paid a full
            # page-locked allocation + copy on every single swap instead of
            # once. Copy into a persistent pinned staging buffer instead,
            # allocated (and pinned) only the first time each parameter is
            # offloaded, and reused for every cycle after that.
            for param_idx, p in enumerate(prev_block.parameters()):
                key = (prev_index, param_idx)
                staging = self._pinned_staging.get(key)
                if staging is None:
                    staging = torch.empty_like(p.data, device=self.offload_device).pin_memory()
                    self._pinned_staging[key] = staging
                staging.copy_(p.data, non_blocking=True)
                p.data = staging

        # 2. Load current block
        # With pinned memory, non_blocking=True is much more effective
        block.to(self.target_device, non_blocking=True)
        
        self.current_block_index = index

def patch_model_for_block_offload(model: nn.Module):
    """
    Main entry point to activate block-level offloading for a model.
    """
    if not hasattr(model, '_xpu_block_manager'):
        model._xpu_block_manager = XPUBlockManager(model)
    return model
