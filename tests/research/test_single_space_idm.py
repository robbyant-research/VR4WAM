# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import contextlib

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from vr4wam.research.representation.semantic_vae import SemanticFeatureVAE
from vr4wam.research.representation.single_space_idm import (
    ChunkInverseDynamicsHead,
    SingleSpaceIDMTask,
    chunk_inverse_dynamics_per_window,
    row_anchored_chunk_inverse_dynamics_loss,
    single_space_idm_stage1_loss,
)


def _task(head_type: str = "decoder") -> SingleSpaceIDMTask:
    codec = SemanticFeatureVAE(
        input_dim=8,
        latent_dim=4,
        model_dim=8,
        num_layers=1,
        num_heads=2,
        intermediate_size=16,
    )
    head = ChunkInverseDynamicsHead(
        latent_dim=4,
        action_dim=3,
        grid_size=(2, 2),
        num_views=2,
        num_transitions=2,
        actions_per_transition=2,
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        head_type=head_type,
    )
    return SingleSpaceIDMTask(codec, head)


def _microbatch(
    rank: int, step: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1000 + 10 * int(rank) + int(step))
    row_tokens = torch.randn(1, 4, 8, generator=generator)
    is_anchor = int(rank) == int(step)
    window_tokens = (
        torch.randn(1, 6, 4, 8, generator=generator)
        if is_anchor
        else torch.empty(0, 6, 4, 8)
    )
    action = (
        torch.randn(1, 4, 3, generator=generator)
        if is_anchor
        else torch.empty(0, 4, 3)
    )
    action_is_pad = torch.zeros(action.shape[:2], dtype=torch.bool)
    action_dim_is_pad = torch.zeros(
        (int(action.shape[0]), 3), dtype=torch.bool
    )
    return (
        row_tokens,
        window_tokens,
        action,
        action_is_pad,
        action_dim_is_pad,
    )


def _microbatch_loss(task, rank: int, step: int) -> torch.Tensor:
    row, window, action, action_is_pad, action_dim_is_pad = _microbatch(rank, step)
    output = task(
        row,
        idm_window_tokens=window,
        sample_posterior=False,
    )
    return single_space_idm_stage1_loss(
        output,
        row,
        action,
        action_is_pad,
        action_dim_is_pad,
        row_batch_size=1,
        rows_per_window=6,
        kl_weight=1e-4,
        kl_scale=1.0,
        idm_weight=1.0,
        idm_scale=1.0,
    ).total


def _sparse_idm_ddp_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(123)
        distributed = DistributedDataParallel(
            _task(),
            find_unused_parameters=False,
        )
        distributed.zero_grad(set_to_none=True)
        accumulation = 2
        for step in range(accumulation):
            sync = (
                contextlib.nullcontext()
                if step + 1 == accumulation
                else distributed.no_sync()
            )
            with sync:
                (_microbatch_loss(distributed, rank, step) / accumulation).backward()

        torch.manual_seed(123)
        reference = _task()
        reference.zero_grad(set_to_none=True)
        reference_loss = sum(
            _microbatch_loss(reference, source_rank, step)
            for source_rank in range(world_size)
            for step in range(accumulation)
        ) / float(world_size * accumulation)
        reference_loss.backward()

        for name, parameter in distributed.module.inverse_dynamics.named_parameters():
            expected = dict(reference.inverse_dynamics.named_parameters())[name]
            assert parameter.grad is not None
            assert expected.grad is not None
            torch.testing.assert_close(
                parameter.grad,
                expected.grad,
                rtol=1e-5,
                atol=1e-6,
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_chunk_idm_predicts_full_action_horizon_from_native_rows() -> None:
    torch.manual_seed(0)
    task = _task()
    row_tokens = torch.randn(2, 4, 8)
    window_tokens = torch.randn(1, 6, 4, 8)
    output = task(
        row_tokens,
        idm_window_tokens=window_tokens,
        sample_posterior=True,
    )
    assert tuple(output.visual.reconstruction.shape) == (2, 4, 8)
    assert output.predicted_action is not None
    assert tuple(output.predicted_action.shape) == (1, 4, 3)
    output.predicted_action.square().mean().backward()
    assert task.codec.posterior.weight.grad is not None
    assert task.inverse_dynamics.output_projection.weight.grad is not None


@pytest.mark.parametrize("head_type", ("decoder", "joint_token", "cross_only"))
def test_chunk_idm_head_topologies_share_one_shape_and_gradient_contract(
    head_type: str,
) -> None:
    torch.manual_seed(7)
    task = _task(head_type)
    output = task(
        torch.randn(2, 4, 8),
        idm_window_tokens=torch.randn(1, 6, 4, 8),
        sample_posterior=False,
    )
    assert output.predicted_action is not None
    assert tuple(output.predicted_action.shape) == (1, 4, 3)
    assert task.inverse_dynamics.architecture()["topology"] == head_type
    output.predicted_action.square().mean().backward()
    assert all(
        parameter.grad is not None
        for parameter in task.inverse_dynamics.parameters()
    )


def test_cross_only_head_does_not_mix_action_queries() -> None:
    torch.manual_seed(11)
    head = _task("cross_only").inverse_dynamics.eval()
    states = torch.randn(1, 3, 2, 4, 4)
    before = head(states)
    with torch.no_grad():
        head.action_queries[0, 0].add_(
            torch.arange(head.hidden_dim, dtype=head.action_queries.dtype)
        )
    after = head(states)
    torch.testing.assert_close(before[:, 1], after[:, 1])
    torch.testing.assert_close(before[:, 3], after[:, 3])
    assert not torch.equal(before[:, 0], after[:, 0])
    assert not torch.equal(before[:, 2], after[:, 2])


def test_chunk_idm_mask_and_row_anchor_weighting() -> None:
    predicted = torch.zeros(1, 4, 3)
    target = torch.ones_like(predicted)
    action_is_pad = torch.tensor([[False, False, False, True]])
    action_dim_is_pad = torch.tensor([[False, False, True]])
    per_window = chunk_inverse_dynamics_per_window(
        predicted,
        target,
        action_is_pad,
        action_dim_is_pad,
    )
    torch.testing.assert_close(per_window, torch.tensor([0.5]))
    loss = row_anchored_chunk_inverse_dynamics_loss(
        predicted,
        target,
        action_is_pad,
        action_dim_is_pad,
        row_batch_size=1,
        rows_per_window=6,
    )
    torch.testing.assert_close(loss, torch.tensor(3.0))


def test_chunk_idm_rejects_pooled_or_misaligned_state_grid() -> None:
    task = _task()
    bad_window = torch.randn(1, 6, 1, 8)
    try:
        task.predict_action(bad_window)
    except ValueError as error:
        assert "expected tail" in str(error)
    else:
        raise AssertionError("Chunk-IDM accepted a pooled one-token state grid.")


def test_empty_anchor_batch_keeps_every_idm_parameter_in_graph() -> None:
    task = _task()
    row_tokens = torch.randn(1, 4, 8)
    output = task(
        row_tokens,
        idm_window_tokens=torch.empty(0, 6, 4, 8),
        sample_posterior=False,
    )
    assert output.predicted_action is None
    output.idm_parameter_dependency.backward()
    assert all(
        parameter.grad is not None
        for parameter in task.inverse_dynamics.parameters()
    )


def test_sparse_anchor_accumulation_matches_global_ddp_reference(tmp_path) -> None:
    rendezvous = tmp_path / "single_space_idm_ddp.rendezvous"
    mp.spawn(
        _sparse_idm_ddp_worker,
        args=(2, str(rendezvous)),
        nprocs=2,
        join=True,
    )
