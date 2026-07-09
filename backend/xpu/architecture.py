"""
Arc-Forge UNet/DiT Architecture Recognition
============================================
Single source of truth for identifying a denoiser's execution blocks, so
block-level offload (block_manager.py) and temporal feature caching
(deep_cache.py) agree on the same block list instead of each re-deriving it
via their own copy of hasattr() sniffing.
"""

import torch.nn as nn
from typing import List, Optional, Tuple


def get_execution_blocks(model: nn.Module) -> List[nn.Module]:
    """Ordered list of a denoiser's top-level execution blocks, entry to exit."""
    if _is_unet(model):
        return _unet_blocks(model)
    if _is_mmdit(model):
        return _mmdit_blocks(model)
    return list(model.children())


def get_high_resolution_blocks(model: nn.Module, count: int = 4) -> List[Tuple[str, nn.Module]]:
    """
    Named (id, block) pairs for the outer/high-resolution blocks worth
    caching (DeepCache). Only supported for the UNet-style architecture today;
    MMDiT/Flux/SD3 (joint_blocks) have no equivalent "high-res outer block"
    concept, so this returns an empty list for them rather than guessing.
    """
    if not _is_unet(model):
        return []

    blocks = []
    for i in range(min(count, len(model.input_blocks))):
        blocks.append((f"input_{i}", model.input_blocks[i]))
    for i in range(max(0, len(model.output_blocks) - count), len(model.output_blocks)):
        blocks.append((f"output_{i}", model.output_blocks[i]))
    return blocks


def _is_unet(model: nn.Module) -> bool:
    return hasattr(model, 'input_blocks') and hasattr(model, 'output_blocks')


def _is_mmdit(model: nn.Module) -> bool:
    return hasattr(model, 'joint_blocks')


def _unet_blocks(model: nn.Module) -> List[nn.Module]:
    blocks = []
    if hasattr(model, 'conv_in'):
        blocks.append(model.conv_in)
    if hasattr(model, 'time_embed'):
        blocks.append(model.time_embed)
    blocks.extend(model.input_blocks)
    if hasattr(model, 'middle_block'):
        blocks.append(model.middle_block)
    blocks.extend(model.output_blocks)
    if hasattr(model, 'out'):
        blocks.append(model.out)
    return blocks


def _mmdit_blocks(model: nn.Module) -> List[Optional[nn.Module]]:
    blocks = [
        getattr(model, 'x_embedder', None),
        getattr(model, 'context_embedder', None),
        *model.joint_blocks,
        getattr(model, 'final_layer', None),
    ]
    return [b for b in blocks if b is not None]
