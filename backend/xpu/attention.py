"""
Arc-Forge Attention Mechanisms
==============================
XPU-optimized attention with Arc 4GB allocation limit workaround.

Intel Arc GPUs cannot allocate a single memory block larger than 4GB.
This module provides chunked attention implementations that pre-allocate
outputs and fall back to sequence-length chunking whenever a single head
exceeds the device allocation limit.

Reference: https://github.com/intel/compute-runtime/issues/627
"""

import os
import torch
from typing import Optional

# Arc GPUs cannot allocate >4GB in a single block
ARC_MAX_ALLOCATION_BYTES = 4 * 1024 * 1024 * 1024  # 4GB

# Cache for per-device allocation limits (may vary by GPU)
_device_allocation_limits: dict = {}


def get_allocation_limit(device: torch.device) -> int:
    """
    Get the maximum single allocation size for an XPU device.

    Uses min(total_memory / 8, 4GB) which provides a good balance between
    performance and stability.
    """
    device_id = device.index if device.index is not None else 0

    if device_id not in _device_allocation_limits:
        try:
            total_memory = torch.xpu.get_device_properties(device_id).total_memory
            limit = min(total_memory // 8, ARC_MAX_ALLOCATION_BYTES)
            _device_allocation_limits[device_id] = max(1, limit)
        except Exception:
            _device_allocation_limits[device_id] = ARC_MAX_ALLOCATION_BYTES

    return _device_allocation_limits[device_id]


def _run_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    enable_gqa: bool,
) -> torch.Tensor:
    if enable_gqa:
        return torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=True,
        )
    return torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
    )


def _can_use_fused_sdpa(
    query: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    enable_gqa: bool,
) -> bool:
    """Check if XPU Flash/Mem-Efficient SDPA can execute without materializing N^2."""
    if os.environ.get("ARC_FORGE_FORCE_CHUNKED_ATTN") == "1":
        return False
    return (
        query.device.type == "xpu"
        and query.dtype in (torch.float16, torch.bfloat16)
        and attn_mask is None
        and dropout_p == 0.0
        and not enable_gqa
        and query.shape[-1] in (64, 80, 96, 128)
    )


def attention_xpu_chunked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """
    Chunked scaled dot-product attention for Intel Arc GPUs.

    Attempts O(N) fused XPU SDPA when supported, falling back to batch/head or
    sequence-length chunking below the 4GB single-allocation limit on Arc GPUs.
    """
    if key.dtype != query.dtype:
        key = key.to(query.dtype)
    if value.dtype != query.dtype:
        value = value.to(query.dtype)
    if attn_mask is not None and attn_mask.dtype != torch.bool and attn_mask.dtype != query.dtype:
        attn_mask = attn_mask.to(query.dtype)

    if query.dim() == 4:
        batch_size, num_heads, seq_len, head_dim = query.shape
        source_len = key.size(2)
        total_batch = batch_size * num_heads
        is_4d = True
    else:
        batch_size, seq_len, head_dim = query.shape
        source_len = key.size(1)
        total_batch = batch_size
        is_4d = False

    allocation_limit = get_allocation_limit(query.device)
    bytes_per_element = query.element_size()
    per_slice_bytes = max(1, seq_len * source_len * bytes_per_element)
    attention_matrix_size = total_batch * per_slice_bytes

    if attention_matrix_size <= allocation_limit:
        return _run_sdpa(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)

    if _can_use_fused_sdpa(query, attn_mask, dropout_p, enable_gqa):
        try:
            return _run_sdpa(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)
        except RuntimeError:
            pass

    # Fall back to query-sequence chunking when GQA is active OR when even a
    # single head/batch slice exceeds the allocation limit (common at 2K/4K).
    if enable_gqa or per_slice_bytes > allocation_limit:
        return _attention_xpu_chunked_by_sequence(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            allocation_limit,
            enable_gqa=enable_gqa,
        )

    batch_limit = max(1, allocation_limit // per_slice_bytes)

    if is_4d:
        query_flat = query.reshape(total_batch, seq_len, head_dim)
        key_flat = key.reshape(total_batch, source_len, head_dim)
        value_flat = value.reshape(total_batch, source_len, head_dim)
        if attn_mask is not None:
            attn_mask_flat = attn_mask.reshape(total_batch, seq_len, source_len)
        else:
            attn_mask_flat = None
    else:
        query_flat = query
        key_flat = key
        value_flat = value
        attn_mask_flat = attn_mask

    # Pre-allocate output buffer directly to avoid holding chunks + torch.cat copy.
    result = torch.empty_like(query_flat)

    for start in range(0, total_batch, batch_limit):
        end = min(start + batch_limit, total_batch)

        q_chunk = query_flat[start:end].unsqueeze(1)
        k_chunk = key_flat[start:end].unsqueeze(1)
        v_chunk = value_flat[start:end].unsqueeze(1)

        mask_chunk = attn_mask_flat[start:end].unsqueeze(1) if attn_mask_flat is not None else None

        chunk_output = _run_sdpa(
            q_chunk,
            k_chunk,
            v_chunk,
            attn_mask=mask_chunk,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=False,
        )

        result[start:end] = chunk_output.squeeze(1)

    if is_4d:
        result = result.reshape(batch_size, num_heads, seq_len, head_dim)

    return result


def _attention_xpu_chunked_by_sequence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    allocation_limit: int,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """
    Query-sequence-length chunking: slices only the query tensor along seq_len,
    keeping memory bounded below allocation_limit even for single-head high-res
    attention and GQA models.
    """
    seq_len = query.size(-2)
    bytes_per_element = query.element_size()

    batch_dims = query.shape[:-2]
    total_batch = 1
    for d in batch_dims:
        total_batch *= d

    source_len = key.size(-2)
    denom = max(1, total_batch * source_len * bytes_per_element)
    chunk_size = max(1, allocation_limit // denom)

    result = torch.empty_like(query)
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        q_chunk = query[..., start:end, :]

        mask_chunk = None
        if attn_mask is not None:
            if attn_mask.ndim >= 2 and attn_mask.size(-2) == seq_len:
                mask_chunk = attn_mask[..., start:end, :]
            else:
                mask_chunk = attn_mask

        result[..., start:end, :] = _run_sdpa(
            q_chunk,
            key,
            value,
            attn_mask=mask_chunk,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )

    return result
