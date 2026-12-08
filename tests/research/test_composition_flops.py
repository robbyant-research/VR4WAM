# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Exercise FLOP instrumentation on the actual WAM graph with tiny CPU experts."""

import copy

import pytest
import torch

from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition
from vr4wam.training_scope import apply_train_mode
from vr4wam.utils.training_flops import TrainingFlopCounter
from tests.research.test_composition_wam import _FrozenSpace, _model, _sample


@pytest.fixture(autouse=True)
def frozen_helpers(monkeypatch):
    monkeypatch.setattr(
        VR4WAMComposition, "_make_frozen_space", staticmethod(_FrozenSpace)
    )


@pytest.mark.parametrize(
    "method", ["repa", "fusion", "multi_stream", "late_fusion", "small_world"]
)
@pytest.mark.parametrize("checkpointing", [False, True])
def test_actual_two_pass_graph_keeps_losses_gradients_rng(
    method, checkpointing, monkeypatch
):
    if method == "small_world":
        from vr4wam.research.representation.small_world_composition import (
            VR4WAMSmallWorldComposition,
        )
        from tests.research.test_small_world_composition import model

        monkeypatch.setattr(
            VR4WAMSmallWorldComposition,
            "_make_frozen_space",
            staticmethod(_FrozenSpace),
        )
        original = model()
    else:
        original = _model(method, proprio_dim=4)
    original.video_expert.use_gradient_checkpointing = checkpointing
    original.action_expert.use_gradient_checkpointing = checkpointing
    apply_train_mode(original, "dit")
    measured = copy.deepcopy(original)
    sample = _sample(proprio=True)
    torch.manual_seed(123)
    baseline, baseline_metrics = original.training_loss(sample)
    baseline.backward()
    expected_rng = torch.get_rng_state()
    torch.manual_seed(123)
    with TrainingFlopCounter() as counter:
        actual, metrics = measured.training_loss(sample)
        counter.phase = "backward"
        actual.backward()
    assert not counter.errors
    assert not counter.unsupported
    assert counter.flops["forward"] > 0 and counter.flops["backward"] > 0
    assert torch.equal(baseline, actual)
    assert baseline_metrics == metrics
    assert torch.equal(expected_rng, torch.get_rng_state())
    for before, after in zip(original.parameters(), measured.parameters()):
        if before.grad is None:
            assert after.grad is None
        else:
            assert torch.equal(before.grad, after.grad)


def test_multi_stream_has_higher_executed_compute_than_position_sum():
    totals = {}
    for method in ("fusion", "multi_stream"):
        model = _model(method)
        apply_train_mode(model, "dit")
        with TrainingFlopCounter() as counter:
            loss, _ = model.training_loss(_sample())
            counter.phase = "backward"
            loss.backward()
        assert not counter.errors and not counter.unsupported
        totals[method] = sum(counter.flops.values())
    assert totals["multi_stream"] > totals["fusion"]
