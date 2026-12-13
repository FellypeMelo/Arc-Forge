"""
Unit tests for backend/xpu/attention.py chunked SDPA (pre-allocated output,
batch/head chunking, GQA sequence chunking, and single-head > allocation_limit
overflow fallback).
"""

import unittest
from unittest.mock import patch
import torch

import backend.xpu.attention as xpu_attn


class TestXPUAttentionChunked(unittest.TestCase):
    def setUp(self):
        xpu_attn._device_allocation_limits.clear()

    def _eager_ref(self, q, k, v):
        scale = q.shape[-1] ** -0.5
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v.float())

    def test_batch_chunking_matches_eager_reference(self):
        torch.manual_seed(0)
        q = torch.randn(2, 4, 8, 16)
        k = torch.randn(2, 4, 8, 16)
        v = torch.randn(2, 4, 8, 16)

        # Force chunking across heads/batch (each slice 8*8*4 = 256 bytes, total 2048 bytes)
        with patch.object(xpu_attn, "get_allocation_limit", return_value=512):
            out = xpu_attn.attention_xpu_chunked(q, k, v)

        self.assertEqual(out.shape, q.shape)
        self.assertTrue(torch.allclose(out, self._eager_ref(q, k, v), atol=1e-4))

    def test_single_head_overflow_falls_back_to_sequence_chunking(self):
        torch.manual_seed(1)
        q = torch.randn(1, 2, 16, 8)
        k = torch.randn(1, 2, 16, 8)
        v = torch.randn(1, 2, 16, 8)

        # Single slice = 16*16*4 = 1024 bytes > limit 256 bytes -> must sequence-chunk!
        with patch.object(xpu_attn, "get_allocation_limit", return_value=256):
            with patch.object(
                xpu_attn,
                "_attention_xpu_chunked_by_sequence",
                wraps=xpu_attn._attention_xpu_chunked_by_sequence,
            ) as spy:
                out = xpu_attn.attention_xpu_chunked(q, k, v)
                self.assertEqual(spy.call_count, 1)

        self.assertEqual(out.shape, q.shape)
        self.assertTrue(torch.allclose(out, self._eager_ref(q, k, v), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
