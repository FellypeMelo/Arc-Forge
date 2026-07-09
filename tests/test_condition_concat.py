"""
Condition.concat / ConditionCrossAttn.concat call torch.cat even when there's
only one item to concatenate (others=[]), which still forces a fresh copy.
cond_cat (backend/sampling/sampling_function.py) hits this every step whenever
a to_run batch ends up with just one conditioning entry for a given key (e.g.
cfg_scale==1, or cond/uncond can't be batched together). These tests pin that
the single-item fast path is value-identical to the old torch.cat behavior,
and that the real multi-item concat path is unaffected.
"""

import torch

from backend.sampling.condition import Condition, ConditionCrossAttn


def test_condition_concat_single_item_skips_copy_but_matches_value():
    t = torch.randn(1, 8)
    c = Condition(t)

    result = c.concat([])

    assert torch.equal(result, torch.cat([t]))
    assert result.data_ptr() == t.data_ptr()  # aliased, not copied


def test_condition_concat_multi_item_unaffected():
    t1 = torch.randn(1, 8)
    t2 = torch.randn(1, 8)
    c1, c2 = Condition(t1), Condition(t2)

    result = c1.concat([c2])

    assert torch.equal(result, torch.cat([t1, t2]))


def test_cross_attn_concat_single_item_skips_copy_but_matches_value():
    t = torch.randn(1, 77, 8)
    c = ConditionCrossAttn(t)

    result = c.concat([])

    assert torch.equal(result, torch.cat([t]))
    assert result.data_ptr() == t.data_ptr()  # aliased, not copied


def test_cross_attn_concat_multi_item_with_length_mismatch_unaffected():
    # Different crossattn token counts (e.g. differing prompt lengths) --
    # exercises the lcm-based repeat-to-match-length logic, which must still
    # run when there's more than one item.
    t1 = torch.randn(1, 77, 8)
    t2 = torch.randn(1, 154, 8)
    c1, c2 = ConditionCrossAttn(t1), ConditionCrossAttn(t2)

    result = c1.concat([c2])

    assert result.shape == (2, 154, 8)
