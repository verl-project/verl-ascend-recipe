# SPDX-License-Identifier: Apache-2.0
"""Selection checks that do not need a model checkpoint or an NPU."""

import pytest
import torch
from qsa_prefix_bench import select_blocks


@pytest.mark.parametrize("length,ratio,k,chunk", [(1, 4, 1, 3), (11, 4, 2, 4), (12, 4, 2, 1), (57, 3, 4, 5)])
def test_visible_complete_blocks(length, ratio, k, chunk):
    rng = torch.Generator().manual_seed(7)
    q = torch.randn(length, 3, 8, generator=rng)
    keys = torch.randn(length // ratio, 8, generator=rng)
    actual, _ = select_blocks(q, keys, ratio, k, chunk)
    reference, _ = select_blocks(q, keys, ratio, k, 0)
    torch.testing.assert_close(actual.sort().values, reference.sort().values)
    for row, chosen in enumerate(actual):
        complete = (row + 1) // ratio
        valid = chosen[chosen >= 0]
        assert len(valid) == len(valid.unique()) == min(k, complete)
        assert (valid < complete).all()


def test_future_keys_do_not_change_earlier_rows():
    # Make the second block dominate once it is complete, but never before.
    q = torch.ones(9, 1, 2)
    keys = torch.tensor([[1.0, 0.0], [9.0, 0.0], [100.0, 0.0]])
    ids, fallback = select_blocks(q, keys, 3, 1, 8)
    assert ids.flatten().tolist() == [-1, -1, 0, 0, 0, 1, 1, 1, 2]
    assert fallback == 0


def test_ties_use_the_unpadded_reference():
    q = torch.zeros(21, 2, 8)
    keys = torch.ones(10, 8)
    selected, fallback = select_blocks(q, keys, 2, 2, 7)
    reference, _ = select_blocks(q, keys, 2, 2, 0)
    assert fallback == 16
    torch.testing.assert_close(selected, reference)


def test_reject_invalid_projections():
    q = torch.ones(16, 2, 8)
    keys = torch.ones(4, 8)
    with pytest.raises(ValueError, match="frozen"):
        select_blocks(q.clone().requires_grad_(), keys, 4, 1, 2)
    with pytest.raises(ValueError, match="complete block"):
        select_blocks(q, keys[:-1], 4, 1, 2)
    keys[0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        select_blocks(q, keys, 4, 1, 2)
