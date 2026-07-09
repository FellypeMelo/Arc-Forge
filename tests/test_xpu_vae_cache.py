import torch

from backend.xpu.vae_cache import XPUVAECache


def test_get_or_decode_calls_decode_fn_on_miss_then_hits_cache():
    cache = XPUVAECache()
    latent = torch.ones(1, 4, 8, 8)
    calls = []

    def decode():
        calls.append(1)
        return torch.zeros(1, 3, 8, 8)

    result1, was_cached1 = cache.get_or_decode(latent, decode)
    result2, was_cached2 = cache.get_or_decode(latent, decode)

    assert was_cached1 is False
    assert was_cached2 is True
    assert len(calls) == 1  # decode_fn only invoked once -- second call was a cache hit
    assert torch.equal(result1, result2)


def test_get_or_decode_recomputes_for_different_content():
    cache = XPUVAECache()
    a = torch.zeros(1, 4, 8, 8)
    b = torch.ones(1, 4, 8, 8)

    calls = []

    def decode():
        calls.append(1)
        return torch.full((1, 3, 8, 8), float(len(calls)))

    cache.get_or_decode(a, decode)
    cache.get_or_decode(b, decode)

    assert len(calls) == 2  # different latent content -- both are cache misses


def test_eviction_respects_byte_budget():
    pixel_tile = torch.zeros(4, 4, 4, 4)  # float32: 256 elements * 4 bytes = 1024 bytes
    tile_bytes = pixel_tile.element_size() * pixel_tile.nelement()
    cache = XPUVAECache(max_bytes=tile_bytes)  # room for exactly one tile

    latent1 = torch.zeros(1, 4, 8, 8)
    latent2 = torch.ones(1, 4, 8, 8)

    cache.get_or_decode(latent1, lambda: torch.zeros(4, 4, 4, 4))
    assert len(cache.cache) == 1

    cache.get_or_decode(latent2, lambda: torch.ones(4, 4, 4, 4))
    # Adding a second tile should evict the first to stay within the byte budget
    assert len(cache.cache) == 1


def test_clear_resets_cache_and_byte_accounting():
    cache = XPUVAECache()
    cache.get_or_decode(torch.zeros(1, 4, 8, 8), lambda: torch.zeros(1, 3, 8, 8))
    assert len(cache.cache) == 1

    cache.clear()

    assert len(cache.cache) == 0
    assert cache._bytes_used == 0


def test_hash_does_not_collide_on_tiles_with_the_same_2x2_block_average():
    # A prior version of _hash ran avg_pool2d(kernel_size=2) before hashing, to
    # "keep hashing cheap". These two tiles are DIFFERENT content that happens
    # to share the same per-2x2-block average (0.0), so the old lossy hash
    # would treat them as identical and incorrectly serve tile A's stale
    # decoded output for tile B. The cache must treat them as distinct misses.
    cache = XPUVAECache()
    tile_a = torch.tensor([[[[0.0, 0.0], [0.0, 0.0]]]])
    tile_b = torch.tensor([[[[-1.0, 1.0], [1.0, -1.0]]]])
    assert torch.nn.functional.avg_pool2d(tile_a, kernel_size=2).item() == \
        torch.nn.functional.avg_pool2d(tile_b, kernel_size=2).item()  # same lossy average

    calls = []

    def decode():
        calls.append(1)
        return torch.full((1, 3, 2, 2), float(len(calls)))

    _, was_cached_a = cache.get_or_decode(tile_a, decode)
    _, was_cached_b = cache.get_or_decode(tile_b, decode)

    assert was_cached_a is False
    assert was_cached_b is False  # must NOT hit tile_a's cached entry
    assert len(calls) == 2
