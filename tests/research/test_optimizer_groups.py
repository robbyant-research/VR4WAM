# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Optimizer parameter groups stay below the size DeepSpeed ZeRO can update correctly."""

import torch

from vr4wam.training_scope import MAX_OPTIMIZER_GROUP_ELEMENTS, split_optimizer_groups


def _params(*sizes):
    return [torch.nn.Parameter(torch.zeros(size)) for size in sizes]


def test_small_parameter_list_stays_one_group():
    """A model below the limit keeps a single group with its parameters in order."""
    params = _params(10, 20, 30)
    groups = split_optimizer_groups(params)
    assert len(groups) == 1 and groups[0]["params"] == params


def test_large_group_splits_in_order_below_the_limit():
    """Groups are cut at parameter boundaries, keep the order and never exceed the limit."""
    params = _params(4, 4, 4, 4, 4)
    groups = split_optimizer_groups(params, max_elements=9)
    assert [len(group["params"]) for group in groups] == [2, 2, 1]
    assert [p for group in groups for p in group["params"]] == params
    assert all(sum(p.numel() for p in group["params"]) <= 9 for group in groups)


def test_group_options_are_kept_on_every_part():
    """Learning-rate multipliers from a model's parameter-group hook survive the split."""
    fast, slow = _params(5, 5, 5), _params(5)
    groups = split_optimizer_groups([{"params": fast, "lr": 2e-4}, {"params": slow}], max_elements=10)
    assert [group.get("lr") for group in groups] == [2e-4, 2e-4, None]
    optimizer = torch.optim.AdamW(groups, lr=1e-4)
    assert [group["lr"] for group in optimizer.param_groups] == [2e-4, 2e-4, 1e-4]


def test_limit_keeps_a_zero_slice_below_two_to_the_31():
    """Even on one GPU, where a rank holds the whole group, no group reaches 2**31 elements."""
    assert MAX_OPTIMIZER_GROUP_ELEMENTS < 2**31
