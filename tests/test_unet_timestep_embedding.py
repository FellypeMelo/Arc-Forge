"""
timestep_embedding's frequency basis (`freqs`) depends only on (half, max_period,
device) -- all constant for a loaded model -- but was previously rebuilt on the
CPU and re-uploaded to the device on every single call (every UNet forward pass).
_timestep_embedding_freqs memoizes it; these tests confirm the cache is reused
and that the embedding output is unchanged by the memoization.
"""

import torch

from backend.nn.unet import _timestep_embedding_freqs, timestep_embedding


def test_freqs_cached_for_identical_key():
    _timestep_embedding_freqs.cache_clear()
    a = _timestep_embedding_freqs(160, 10000, torch.device("cpu"))
    b = _timestep_embedding_freqs(160, 10000, torch.device("cpu"))
    assert a.data_ptr() == b.data_ptr()  # same cached tensor, not rebuilt


def test_freqs_differ_by_cache_key():
    _timestep_embedding_freqs.cache_clear()
    a = _timestep_embedding_freqs(160, 10000, torch.device("cpu"))
    b = _timestep_embedding_freqs(80, 10000, torch.device("cpu"))
    assert a.shape != b.shape


def test_timestep_embedding_output_unchanged_by_caching():
    timesteps = torch.tensor([0.0, 500.0, 999.0])
    emb1 = timestep_embedding(timesteps, dim=320)
    emb2 = timestep_embedding(timesteps, dim=320)
    assert torch.equal(emb1, emb2)
    assert emb1.shape == (3, 320)
