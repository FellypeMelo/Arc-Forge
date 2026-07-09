"""
compute_cond_mark's output depends only on (cond_or_uncond, batch size, device,
dtype) -- all constant for the life of a sampling run -- but it was rebuilt
from a fresh Python list and re-uploaded to the device on every single call
(every to_run batch of every step). It's now cached; these tests confirm the
cache returns the same tensor object for an identical key, produces correct
values, and distinguishes different keys (no cross-contamination).
"""

import torch

from backend.sampling.sampling_function import compute_cond_mark, _cond_mark_cache


def test_same_key_returns_the_same_cached_tensor():
    _cond_mark_cache.clear()
    sigmas = torch.zeros(2)

    a = compute_cond_mark([0, 1], sigmas)
    b = compute_cond_mark([0, 1], sigmas)

    assert a.data_ptr() == b.data_ptr()


def test_value_matches_uncached_computation():
    _cond_mark_cache.clear()
    sigmas = torch.zeros(2)

    result = compute_cond_mark([0, 1], sigmas)

    assert torch.equal(result, torch.tensor([0.0, 0.0, 1.0, 1.0]))


def test_different_cond_or_uncond_pattern_is_not_confused_with_cache_hit():
    _cond_mark_cache.clear()
    sigmas = torch.zeros(1)

    only_cond = compute_cond_mark([0], sigmas)
    only_uncond = compute_cond_mark([1], sigmas)

    assert not torch.equal(only_cond, only_uncond)


def test_different_batch_size_is_not_confused_with_cache_hit():
    _cond_mark_cache.clear()

    small = compute_cond_mark([0, 1], torch.zeros(1))
    large = compute_cond_mark([0, 1], torch.zeros(2))

    assert small.shape != large.shape
