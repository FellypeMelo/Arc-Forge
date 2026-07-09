"""
attention_pytorch's OOM-recovery fallbacks (XPU-chunked -> attention_sub_quad,
plain SDPA -> attention_split) reshape q/k/v from 4D (b, heads, seq, dim_head)
down to merged-head 3D (b, seq, heads*dim_head) before calling the fallback,
but used to forward the caller's *original* skip_reshape flag unchanged. When
skip_reshape=True (how GQA models like Flux/SD3 call in), the fallback then
tried `b, _, _, dim_head = query.shape` on an already-3D tensor and crashed
with a ValueError instead of recovering. These tests force an OOM on the
primary path and confirm the fallback completes and returns a correctly
shaped, correctly valued result.
"""

import torch
import pytest

import backend.attention as attn_mod
import backend.memory_management as mm


def _reference_attention(q, k, v, heads):
    # q, k, v: (b, heads, seq, dim_head) -- plain eager equivalent of SDPA.
    scale = q.shape[-1] ** -0.5
    weights = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * scale, dim=-1)
    out = weights @ v.float()
    b, h, seq, dim_head = out.shape
    return out.transpose(1, 2).reshape(b, seq, h * dim_head)


def test_plain_sdpa_oom_fallback_recovers_with_skip_reshape_true(monkeypatch):
    monkeypatch.setattr(mm, "is_intel_xpu", lambda: False)

    def raise_oom(*args, **kwargs):
        raise mm.OOM_EXCEPTION("simulated OOM")

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", raise_oom)

    torch.manual_seed(0)
    b, heads, seq, dim_head = 2, 4, 6, 8
    q = torch.randn(b, heads, seq, dim_head)
    k = torch.randn(b, heads, seq, dim_head)
    v = torch.randn(b, heads, seq, dim_head)

    out = attn_mod.attention_pytorch(q, k, v, heads, skip_reshape=True)

    assert out.shape == (b, seq, heads * dim_head)
    expected = _reference_attention(q, k, v, heads)
    assert torch.allclose(out.float(), expected, atol=1e-4)


def test_xpu_chunked_oom_fallback_recovers_with_skip_reshape_true(monkeypatch):
    monkeypatch.setattr(mm, "is_intel_xpu", lambda: True)
    monkeypatch.setattr(attn_mod, "_arc_native_attention_enabled", lambda: True)

    def raise_oom(*args, **kwargs):
        raise mm.OOM_EXCEPTION("simulated OOM")

    # attention_xpu_chunked is imported inline inside attention_pytorch, so patch
    # it on the module it's imported from.
    import backend.xpu.attention as xpu_attn_mod
    monkeypatch.setattr(xpu_attn_mod, "attention_xpu_chunked", raise_oom)

    torch.manual_seed(0)
    b, heads, seq, dim_head = 2, 4, 6, 8
    q = torch.randn(b, heads, seq, dim_head)
    k = torch.randn(b, heads, seq, dim_head)
    v = torch.randn(b, heads, seq, dim_head)

    out = attn_mod.attention_pytorch(q, k, v, heads, skip_reshape=True)

    assert out.shape == (b, seq, heads * dim_head)
    expected = _reference_attention(q, k, v, heads)
    assert torch.allclose(out.float(), expected, atol=1e-4)
