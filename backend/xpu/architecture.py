"""
Arc-Forge UNet/DiT Architecture Recognition
============================================
Single source of truth for identifying a denoiser's execution blocks across
SD1.5/SD2/SDXL (UNet), Flux/Chroma (Double+Single stream), SD3 (MMDiT), and
Single-Stream DiTs (Z-Image, MOSS-Image, etc.).
"""

import torch.nn as nn
from typing import List, Optional, Tuple


def detect_model_family(model: nn.Module) -> str:
    """Classify a denoiser module into its architectural family."""
    if _is_unet(model):
        return "unet"
    if _is_flux(model):
        return "flux"
    if _is_mmdit(model):
        return "mmdit"
    if _is_single_stream_dit(model):
        return "dit"
    return "generic"


def get_execution_blocks(model: nn.Module) -> List[nn.Module]:
    """Ordered list of a denoiser's top-level execution blocks, entry to exit."""
    if _is_unet(model):
        return _unet_blocks(model)
    if _is_flux(model):
        return _flux_blocks(model)
    if _is_mmdit(model):
        return _mmdit_blocks(model)
    if _is_single_stream_dit(model):
        return _single_stream_dit_blocks(model)
    return list(model.children())


def get_high_resolution_blocks(model: nn.Module, count: int = 4) -> List[Tuple[str, nn.Module]]:
    """
    Named (id, block) pairs for the outer/high-resolution blocks of a UNet.
    Returns empty for transformer/DiT models.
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
    return hasattr(model, "input_blocks") and hasattr(model, "output_blocks")


def _is_flux(model: nn.Module) -> bool:
    return hasattr(model, "double_blocks") and hasattr(model, "single_blocks")


def _is_mmdit(model: nn.Module) -> bool:
    return hasattr(model, "joint_blocks")


def _is_single_stream_dit(model: nn.Module) -> bool:
    for attr in ("layers", "blocks", "transformer_blocks"):
        candidate = getattr(model, attr, None)
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
            return True
    return False


def _unet_blocks(model: nn.Module) -> List[nn.Module]:
    blocks = []
    for attr in ("conv_in", "time_embed", "label_emb"):
        mod = getattr(model, attr, None)
        if mod is not None:
            blocks.append(mod)
    blocks.extend(model.input_blocks)
    if hasattr(model, "middle_block") and model.middle_block is not None:
        blocks.append(model.middle_block)
    blocks.extend(model.output_blocks)
    if hasattr(model, "out") and model.out is not None:
        blocks.append(model.out)
    return blocks


def _flux_blocks(model: nn.Module) -> List[nn.Module]:
    blocks: List[Optional[nn.Module]] = [
        getattr(model, "img_in", None),
        getattr(model, "txt_in", None),
        getattr(model, "time_in", None),
        getattr(model, "vector_in", None),
        getattr(model, "guidance_in", None),
        *model.double_blocks,
        *model.single_blocks,
        getattr(model, "final_layer", None),
    ]
    return [b for b in blocks if b is not None]


def _mmdit_blocks(model: nn.Module) -> List[Optional[nn.Module]]:
    blocks: List[Optional[nn.Module]] = [
        getattr(model, "x_embedder", None),
        getattr(model, "context_embedder", None),
        *model.joint_blocks,
        getattr(model, "final_layer", None),
    ]
    return [b for b in blocks if b is not None]


def _single_stream_dit_blocks(model: nn.Module) -> List[nn.Module]:
    blocks: List[nn.Module] = []
    for attr in (
        "x_embedder",
        "img_in",
        "txt_in",
        "t_embedder",
        "y_embedder",
        "cap_embedder",
        "context_embedder",
        "noise_refiner",
        "context_refiner",
    ):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module):
            blocks.append(mod)

    for attr in ("layers", "blocks", "transformer_blocks"):
        candidate = getattr(model, attr, None)
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
            blocks.extend(candidate)
            break

    for attr in ("norm_out", "proj_out", "final_layer"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module):
            blocks.append(mod)

    return blocks
