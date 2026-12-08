# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Training compute accounting must not change losses, gradients or RNG."""

import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from vr4wam.utils.training_flops import TrainingFlopCounter, TrainingFlops


def _reduce(tensor, *, reduction):
    assert reduction == "sum"
    return tensor


def _step(meter, step, *, accumulation=1, world=1):
    model = nn.Linear(4, 6, bias=False)
    sample = torch.ones(2, 4)
    for _ in range(accumulation):
        with meter.measure(step - 1):
            loss = model(sample).sum()
            meter.backward()
            loss.backward()
    meter.finish_step(step, reduce_sum=lambda value, **_: value * world, device="cpu")


def test_linear_and_frozen_encoding_count_actual_backward():
    frozen = nn.Linear(4, 4, bias=False).requires_grad_(False)
    trainable = nn.Linear(4, 6, bias=False)
    with TrainingFlopCounter() as counter:
        with torch.no_grad():
            state = frozen(torch.ones(2, 4))
        loss = trainable(state).sum()
        counter.phase = "backward"
        loss.backward()
    assert counter.flops == {
        "forward": 2 * 2 * 4 * 4 + 2 * 2 * 4 * 6,
        "backward": 2 * 2 * 4 * 6,
    }
    assert not counter.errors and not counter.unsupported


@pytest.mark.parametrize("backend", ["math", "flash"])
def test_attention_counts_forward_and_backward_without_double_counting(backend):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    tensors = [torch.randn(2, 3, 5, 4, requires_grad=True) for _ in range(3)]
    selected = SDPBackend.MATH if backend == "math" else SDPBackend.FLASH_ATTENTION
    with sdpa_kernel(selected), TrainingFlopCounter() as counter:
        output = F.scaled_dot_product_attention(*tensors)
        counter.phase = "backward"
        output.sum().backward()
    one_mm = 2 * 2 * 3 * 5 * 5 * 4
    assert counter.flops["forward"] == 2 * one_mm
    assert counter.flops["backward"] == (4 if backend == "math" else 5) * one_mm
    assert not counter.errors and not counter.unsupported


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoint_recompute_and_bit_identical_gradients(reentrant):
    base = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.25), nn.Linear(8, 4))
    plain, counted = copy.deepcopy(base), copy.deepcopy(base)
    value = torch.randn(2, 4, requires_grad=True)

    def run(model, counter=None, use_checkpoint=False):
        from contextlib import nullcontext

        torch.manual_seed(42)
        with counter if counter is not None else nullcontext():
            loss = (
                (
                    checkpoint(model, value.clone(), use_reentrant=reentrant)
                    if use_checkpoint
                    else model(value.clone())
                )
                .square()
                .mean()
            )
            if counter is not None:
                counter.phase = "backward"
            loss.backward()
        return loss.detach(), torch.get_rng_state()

    expected, expected_rng = run(plain, use_checkpoint=True)
    counter = TrainingFlopCounter()
    actual, actual_rng = run(counted, counter, use_checkpoint=True)
    assert torch.equal(expected, actual)
    assert torch.equal(expected_rng, actual_rng)
    for first, second in zip(plain.parameters(), counted.parameters()):
        assert torch.equal(first.grad, second.grad)
    no_checkpoint = TrainingFlopCounter()
    run(copy.deepcopy(base), no_checkpoint)
    assert counter.flops["forward"] == no_checkpoint.flops["forward"]
    assert counter.flops["backward"] > no_checkpoint.flops["backward"]


def test_profiler_annotations_do_not_invalidate_dense_flops():
    layer = nn.Linear(4, 6, bias=False)
    counter = TrainingFlopCounter()
    with counter:
        with torch.autograd.profiler.record_function("deepspeed_forward"):
            loss = layer(torch.ones(2, 4)).sum()
        counter.phase = "backward"
        with torch.autograd.profiler.record_function("deepspeed_backward"):
            loss.backward()
    assert counter.flops == {"forward": 96, "backward": 96}
    assert not counter.unsupported and not counter.errors


def test_resize_is_not_mistaken_for_an_unsupported_linear_layer():
    # Dense-equivalent accounting excludes resize arithmetic, like other pointwise ops.
    x = torch.randn(1, 3, 4, 4, requires_grad=True)
    counter = TrainingFlopCounter()
    with counter:
        output = torch.nn.functional.interpolate(x, size=(8, 8), mode="bilinear")
        counter.phase = "backward"
        output.sum().backward()
    assert not counter.unsupported and not counter.errors


def test_two_forwards_and_gradient_accumulation_are_counted_once():
    meter = TrainingFlops(enabled=True, profile_steps=1, profile_every=3)
    for step in range(1, 5):
        _step(meter, step, accumulation=2, world=4)
    # Linear input needs no gradient: one forward and one weight-gradient matmul.
    per_step = 2 * (2 * 2 * 4 * 6) * 2 * 4
    assert meter.total == per_step * 4
    assert meter.measured == per_step * 2
    assert meter.profiled_steps == meter.estimated_steps == 2
    assert meter.metrics(0.3)["compute/loss_action"] == 0.3
    assert meter.metrics()["compute/cumulative_flops_estimate"] == per_step * 4


def test_new_profile_adapts_to_changed_graph_cost():
    meter = TrainingFlops(enabled=True, profile_steps=1, profile_every=2)
    _step(meter, 1)
    first = meter.last_flops
    _step(meter, 2, accumulation=3)
    _step(meter, 3, accumulation=3)
    assert meter.total == first * 7


def test_resume_retains_totals_and_reprofiles():
    original = TrainingFlops(enabled=True, profile_steps=1, profile_every=1000)
    _step(original, 1)
    _step(original, 2)
    restored = TrainingFlops(enabled=True, profile_steps=1, profile_every=1000)
    restored.restore(json.loads(json.dumps(original.state_dict())), step=2)
    assert restored.total == original.total
    assert restored.start_step == 0
    _step(restored, 3)
    _step(original, 3)
    assert restored.total == original.total
    assert restored.profiled_steps == 2


@pytest.mark.parametrize("state", [None, {"version": 999}, {"version": 1, "step": 999}])
def test_old_or_invalid_resume_never_invents_historical_compute(state):
    meter = TrainingFlops(enabled=True)
    meter.restore(state, step=10000)
    _step(meter, 10001)
    metrics = meter.metrics(0.5)
    assert metrics["compute/counting_start_step"] == 10000
    assert metrics["compute/segment_flops_estimate"] > 0
    assert "compute/cumulative_flops_estimate" not in metrics
    assert "compute/loss_action" not in metrics


def test_disabled_meter_is_inert(tmp_path):
    meter = TrainingFlops(enabled=False)
    _step(meter, 1)
    meter.write_summary(tmp_path)
    assert meter.metrics(0.2) == {}
    assert not list(tmp_path.iterdir())


def test_formula_failure_does_not_stop_training_or_publish_partial_totals(monkeypatch):
    from torch.utils.flop_counter import flop_registry

    def broken(*_args, **_kwargs):
        raise ValueError("unsupported shape")

    monkeypatch.setitem(flop_registry, torch.ops.aten.mm, broken)
    meter = TrainingFlops(enabled=True)
    _step(meter, 1)
    assert meter.missing_steps == 1
    assert meter.metrics()["compute/available"] == 0
    assert "compute/cumulative_flops_estimate" not in meter.metrics()
    assert meter.last_profile["errors_local"]


def test_unregistered_opaque_kernel_is_visible_and_invalidates_profile():
    @torch.library.custom_op("vr4wam_flops_test::opaque", mutates_args=())
    def opaque(value: torch.Tensor) -> torch.Tensor:
        return value.clone()

    meter = TrainingFlops(enabled=True)
    with meter.measure(0):
        opaque(torch.ones(2, 4))
    meter.finish_step(1, reduce_sum=_reduce, device="cpu")
    assert meter.last_profile["unsupported_local"] == {"vr4wam_flops_test.opaque": 1}
    assert meter.missing_steps == 1


def test_failure_on_other_rank_is_not_hidden():
    meter = TrainingFlops(enabled=True)
    with meter.measure(0):
        torch.ones(2, 4) @ torch.ones(4, 6)

    def bad_rank(tensor, **_kwargs):
        result = tensor * 2
        result[-1] = 1
        return result

    meter.finish_step(1, reduce_sum=bad_rank, device="cpu")
    assert meter.last_profile["invalid_ranks"] == 1
    assert "compute/cumulative_flops_estimate" not in meter.metrics()


def test_model_errors_are_not_swallowed():
    meter = TrainingFlops(enabled=True)
    with pytest.raises(RuntimeError), meter.measure(0):
        torch.ones(2, 4) @ torch.ones(5, 6)


def test_summary_is_explicit_about_estimates_and_exclusions(tmp_path):
    meter = TrainingFlops(enabled=True)
    _step(meter, 1)
    meter.write_summary(tmp_path)
    report = json.loads((tmp_path / "training_compute.json").read_text())
    assert report["state"] == meter.state_dict()
    assert "MAC=2" in report["convention"]
    assert "evaluation" in report["excludes"]
    assert "checkpoint recompute" in report["scope"]
    meter.write_summary(tmp_path / "missing")  # Telemetry IO is not a launch gate.


def test_trainer_state_includes_compute_progress(tmp_path):
    source = Path(__file__).resolve().parents[2] / "src/vr4wam/trainer.py"
    tree = ast.parse(source.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Wan22Trainer"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_save_trainer_state"
    )
    import os

    namespace = {"os": os, "json": json}
    exec(  # noqa: S102 - Repository method only.
        compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    meter = TrainingFlops(enabled=True)
    _step(meter, 1)
    trainer = SimpleNamespace(
        global_step=1,
        epoch=0,
        batch_in_epoch=1,
        accelerator=SimpleNamespace(num_processes=1),
        training_flops=meter,
    )
    namespace["_save_trainer_state"](trainer, str(tmp_path))
    saved = json.loads((tmp_path / "trainer_state.json").read_text())
    assert saved["training_flops"] == meter.state_dict()


def test_config_enables_future_training_and_wandb_compute_axis():
    from omegaconf import OmegaConf

    root = Path(__file__).resolve().parents[2]
    config = OmegaConf.load(root / "configs/train.yaml")
    assert config.training_flops.enabled
    source = (root / "src/vr4wam/trainer.py").read_text()
    assert (
        '"compute/loss_action", step_metric="compute/cumulative_flops_estimate"'
        in source
    )


def _distributed_worker(rank, rendezvous, directory):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        meter = TrainingFlops(enabled=True, profile_steps=1, profile_every=3)
        model = nn.Linear(4, 6, bias=False)

        def reduce_sum(value, *, reduction):
            assert reduction == "sum"
            dist.all_reduce(value)
            return value

        for step in range(1, 4):
            for _ in range(2):
                with meter.measure(step - 1):
                    loss = model(torch.ones(rank + 1, 4)).sum()
                    meter.backward()
                    loss.backward()
            meter.finish_step(step, reduce_sum=reduce_sum, device="cpu")
        Path(directory, f"rank{rank}.json").write_text(json.dumps(meter.state_dict()))
    finally:
        dist.destroy_process_group()


def test_real_two_rank_sum_with_unequal_microbatch_cost(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    torch.multiprocessing.spawn(
        _distributed_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    first, second = [
        json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)
    ]
    assert first == second
    # batch sizes 1 + 2; two matmuls per microbatch; two accumulated microbatches.
    per_step = (1 + 2) * 4 * 6 * 2 * 2 * 2
    assert first["total"] == 3 * per_step
    assert first["measured"] == 2 * per_step
