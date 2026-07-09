"""
Characterization tests for two trivial hot-path fixes in
backend/sampling/sampling_function.py's calc_cond_uncond_batch: replacing
`ones_like(x) * eps` with `full_like(x, eps)` (drops a redundant intermediate
allocation), and skipping `torch.cat` for a length-1 batch list (torch.cat
always allocates a fresh copy, even for one item). Both are meant to be
value-identical to the code they replaced; these tests pin that equivalence.
"""

import torch


def test_full_like_is_value_equivalent_to_ones_like_times_epsilon():
    x = torch.randn(2, 4, 8, 8)
    old = torch.ones_like(x) * 1e-37
    new = torch.full_like(x, 1e-37)
    assert torch.equal(old, new)


def test_single_item_list_alias_matches_cat_value_but_skips_the_copy():
    t = torch.randn(1, 4, 8, 8)
    items = [t]
    aliased = items[0] if len(items) == 1 else torch.cat(items)
    copied = torch.cat(items)

    assert torch.equal(aliased, copied)
    assert aliased.data_ptr() == t.data_ptr()  # no copy -- same storage as input
    assert copied.data_ptr() != t.data_ptr()   # torch.cat always allocates, even for len==1
