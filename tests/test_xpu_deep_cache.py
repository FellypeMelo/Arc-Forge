import torch
import torch.nn as nn

from backend.xpu.deep_cache import XPUDeepCache, enable_deepcache_for_model


class FakeUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_blocks = nn.ModuleList([_CountingBlock() for _ in range(4)])
        self.output_blocks = nn.ModuleList([_CountingBlock() for _ in range(4)])


class _CountingBlock(nn.Module):
    """A block whose forward returns a tensor derived from its input, and
    counts how many times it was actually executed (vs served from cache)."""
    def __init__(self):
        super().__init__()
        self.call_count = 0

    def forward(self, x):
        self.call_count += 1
        return x * 2


def test_skip_step_reuses_cache_when_shape_matches():
    model = FakeUNet()
    cache = XPUDeepCache(model)
    cache.skip_interval = 1

    x = torch.ones(2, 4, 8, 8)
    block = model.input_blocks[0]

    block(x)  # step 0: compute step (0 % 2 == 0) -> executes and caches
    cache.next_step()
    result = block(x)  # step 1: skip step (1 % 2 != 0), same shape -> cache hit

    assert block.call_count == 1  # second call served from cache, not re-executed
    assert torch.equal(result, x * 2)


def test_skip_step_recomputes_when_shape_differs():
    """
    Regression test for the DeepCache correctness bug: a naive name-only cache
    key would silently return a wrong-shaped tensor (e.g. from a previous
    cond/uncond batch composition) instead of recomputing. The signature check
    must force a recompute when the input shape changes between steps.
    """
    model = FakeUNet()
    cache = XPUDeepCache(model)
    cache.skip_interval = 1

    block = model.input_blocks[0]
    x_batch2 = torch.ones(2, 4, 8, 8)
    x_batch4 = torch.ones(4, 4, 8, 8)  # different batch composition

    block(x_batch2)  # step 0: compute, caches signature for batch=2
    cache.next_step()
    result = block(x_batch4)  # step 1: would be a skip step, but shape changed

    assert block.call_count == 2  # recomputed instead of returning the batch=2 cache entry
    assert result.shape == x_batch4.shape


def test_reset_clears_cache_and_step_counter():
    model = FakeUNet()
    cache = XPUDeepCache(model)
    cache.current_step = 5
    cache.cache["input_0"] = (torch.Size([1]), torch.zeros(1))

    cache.reset()

    assert cache.current_step == 0
    assert cache.cache == {}


def test_disabled_cache_always_executes_block():
    model = FakeUNet()
    cache = XPUDeepCache(model)
    cache.enabled = False

    block = model.input_blocks[0]
    x = torch.ones(1, 4, 8, 8)
    block(x)
    cache.next_step()
    block(x)

    assert block.call_count == 2  # disabled -> never served from cache


def test_enable_deepcache_for_model_is_idempotent():
    model = FakeUNet()
    enable_deepcache_for_model(model, skip_interval=2)
    first_instance = model._xpu_deepcache

    enable_deepcache_for_model(model, skip_interval=3)

    assert model._xpu_deepcache is first_instance  # same cache object reused
    assert model._xpu_deepcache.skip_interval == 3  # but config is refreshed
