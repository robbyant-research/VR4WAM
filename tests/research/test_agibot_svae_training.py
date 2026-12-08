# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU contracts for AGIbot codec schedules, calibration and epoch exports."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import random
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/training/train_single_space_svae.py"
)
SPEC = importlib.util.spec_from_file_location("agibot_svae_training", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
TRAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAIN)
CPU = torch.device("cpu")


def test_svae_distributed_startup_allows_full_cache_validation(monkeypatch):
    """Rank-zero hashing must not trip the default ten-minute NCCL wait."""
    for key, value in {"WORLD_SIZE": "32", "RANK": "9", "LOCAL_RANK": "1"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    devices = []
    monkeypatch.setattr(torch.cuda, "set_device", devices.append)
    monkeypatch.setattr(TRAIN.dist, "is_initialized", lambda: False)
    captured = {}
    monkeypatch.setattr(TRAIN.dist, "init_process_group", lambda **kw: captured.update(kw))
    assert TRAIN._init_distributed() == (9, 32, 1, torch.device("cuda", 1))
    assert devices == [1]
    assert captured == {
        "backend": "nccl", "init_method": "env://", "timeout": timedelta(minutes=60),
    }


def test_svae_distributed_startup_reuses_existing_process_group(monkeypatch):
    """Extending startup tolerance does not recreate an established group."""
    monkeypatch.setenv("WORLD_SIZE", "32")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(TRAIN.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(TRAIN.dist, "init_process_group", lambda **kw: pytest.fail("reinit"))
    TRAIN._init_distributed()


def test_svae_rank_zero_validation_still_propagates_corruption(monkeypatch):
    """A longer wait must not turn failed integrity validation into success."""
    monkeypatch.setattr(TRAIN.dist, "is_initialized", lambda: True)
    broadcasts = []
    monkeypatch.setattr(TRAIN.dist, "broadcast_object_list", lambda payload, **kw: broadcasts.append(payload))

    def invalid_cache():
        raise ValueError("cache shard checksum mismatch")

    with pytest.raises(RuntimeError, match="cache shard checksum mismatch"):
        TRAIN._rank0_validate_or_raise(0, invalid_cache)
    assert len(broadcasts) == 1 and broadcasts[0][0]["value"] is None


def test_32_rank_codec_sampler_covers_every_training_row():
    """450k rows require sixteen deterministic padded rows, not a launch failure."""
    rows = range(450000)
    samplers = [TRAIN._train_sampler(
        rows, profile_name="agibot_dinov3_4l", rank=rank, world_size=32, seed=42,
    ) for rank in range(32)]
    sampled = [index for sampler in samplers for index in sampler]
    assert len(sampled) == 450016
    assert set(sampled) == set(rows)
    assert {len(sampler) for sampler in samplers} == {14063}
    assert list(samplers[0]) == list(samplers[0])
    before = list(samplers[0])
    samplers[0].set_epoch(1)
    assert list(samplers[0]) != before


def test_partial_accumulation_uses_actual_count_only_for_agibot():
    """The final three microbatches must have full weight; legacy stays unchanged."""
    for step, expected in ((1, 4), (14060, 4), (14061, 3), (14062, 3), (14063, 3)):
        assert TRAIN._accumulation_divisor(
            micro_step=step, loader_steps=14063, accumulation=4,
            profile_name="agibot_dinov3_4l",
        ) == expected
    assert TRAIN._accumulation_divisor(
        micro_step=14063, loader_steps=14063, accumulation=4, profile_name="dinov3",
    ) == 4
    with pytest.raises(ValueError, match="divide"):
        TRAIN._train_sampler(range(450000), profile_name="dinov3", rank=0,
                             world_size=32, seed=42)


def _args(profile="agibot_dinov3_4l", *extra):
    return TRAIN._parse_args(
        [
            "--profile",
            profile,
            "--cache-dir",
            "/unused",
            "--output-dir",
            "/unused",
            *extra,
        ]
    )


@pytest.fixture
def cache_identity():
    meta = {
        "profile": {"name": "agibot_dinov3_4l"},
        "train_windows": 50000,
        "validation_windows": 2000,
        "rows_per_window": 9,
        "dataset_seed": 42,
    }
    return meta, {"content": "fixed"}


def _signature(args, profile, cache_identity):
    meta, _ = cache_identity
    return TRAIN._stage1_signature(
        profile=profile,
        model=SimpleNamespace(architecture=lambda: {"latent_dim": args.latent_dim}),
        raw_cache_meta=meta,
        args=args,
        world_size=1,
        optimizer_updates=args.epochs * 7,
        scheduler_updates=args.scheduler_epochs * 7,
    )


def test_agibot_defaults_share_one_200_epoch_schedule(cache_identity):
    """All endpoints use one LR trajectory and the fixed ten-epoch KL ramp."""
    args, profile = _args()
    assert (args.epochs, args.scheduler_epochs, args.latent_dim) == (200, 200, 32)
    assert args.export_epochs == [30, 100, 200]
    assert args.kl_warmup_epochs == 10 and args.idm_weight == 0.0
    assert args.latent_stats_batch_size == 32
    assert args.validation_batches == 0
    assert (
        TRAIN._kl_warmup_updates(args=args, updates_per_epoch=7, scheduler_updates=1400)
        == 70
    )
    signature = _signature(args, profile, cache_identity)
    assert signature["training_posterior_readout"] == "sample"
    assert signature["schedule"] == {
        "lr_schedule": "cosine_floor_0p9",
        "scheduler_epochs": 200,
        "scheduler_updates": 1400,
        "warmup_epochs": 1,
        "kl_warmup_epochs": 10,
    }
    assert (
        signature["latent_statistics"]["latent_stat_space"] == "post_pool_policy_grid"
    )
    for epoch in args.export_epochs:
        lr = TRAIN._lr_scale(epoch * 7, total_steps=1400, warmup_steps=7)
        assert 0.9 <= lr <= 1.0
        if epoch < 200:
            assert lr > TRAIN._lr_scale(
                epoch * 7, total_steps=epoch * 7, warmup_steps=7
            )
    explicit, _ = _args("agibot_dinov3_4l", "--scheduler-epochs", "200")
    assert _signature(explicit, profile, cache_identity) == signature


def test_agibot_rejects_mean_only_training_artifact_signature(tmp_path, cache_identity):
    """A run trained with the unintended deterministic objective is not taken as complete."""
    args, profile = _args()
    expected = _signature(args, profile, cache_identity)
    incorrect = {**expected, "training_posterior_readout": "mean"}
    (tmp_path / "encoder.pt").write_bytes(b"x")
    TRAIN._atomic_json(
        {"signature": incorrect, "outputs": ["encoder.pt"]}, tmp_path / "COMPLETE.json"
    )
    with pytest.raises(ValueError, match="other settings"):
        TRAIN._validate_stage1_complete(tmp_path, expected_signature=expected)


@pytest.mark.parametrize(
    "options",
    [
        ["--epochs", "30"],
        ["--epochs", "100"],
        ["--latent-dim", "16"],
        ["--scheduler-epochs", "300"],
        ["--kl-warmup-epochs", "40"],
        ["--idm-weight", "1", "--export-epochs", "30", "100", "200"],
        ["--export-epochs", "30", "200"],
        ["--export-epochs", "30", "100", "100", "200"],
        ["--lr-schedule", "cosine_to_zero"],
    ],
)
def test_agibot_rejects_incompatible_science_before_cuda(options, monkeypatch):
    """Bad scientific options fail during parsing, without initializing CUDA."""
    monkeypatch.setattr(
        TRAIN, "_init_distributed", lambda: pytest.fail("CUDA accessed")
    )
    with pytest.raises(SystemExit) as error:
        _args("agibot_dinov3_4l", *options)
    assert error.value.code == 2


def test_two_camera_defaults_and_explicit_schedule_signature(cache_identity):
    """Omitted flags give the 32-D S-VAE the configs read, no exports and fractional KL warmup."""
    args, profile = _args("dinov3")
    assert args.latent_dim == 32 and args.export_epochs == []
    assert args.kl_warmup_epochs is None
    assert args.latent_stats_batch_size is None
    assert args.validation_batches == 64
    assert (
        TRAIN._kl_warmup_updates(args=args, updates_per_epoch=7, scheduler_updates=1400)
        == 280
    )
    signature = _signature(args, profile, cache_identity)
    assert (
        not {
            "schedule",
            "export_epochs",
            "latent_statistics",
            "training_posterior_readout",
        }
        & signature.keys()
    )
    explicit, profile = _args(
        "dinov3", "--epochs", "30", "--scheduler-epochs", "100", "--study", "legacy"
    )
    schedule = _signature(explicit, profile, cache_identity)["schedule"]
    assert schedule["kl_warmup_fraction"] == 0.2
    assert "kl_warmup_epochs" not in schedule
    assert (
        TRAIN._kl_warmup_updates(
            args=explicit, updates_per_epoch=7, scheduler_updates=700
        )
        == 140
    )


def test_agibot_idm_preserves_visual_schedule_and_uses_nine_row_anchors(cache_identity):
    """The paired IDM run changes the auxiliary objective, not the visual budget."""
    args, profile = _args("agibot_dinov3_4l", "--idm-weight", "1")
    visual, _ = _args()
    assert args.export_epochs == []
    assert args.kl_warmup_epochs == visual.kl_warmup_epochs == 10
    assert args.idm_head_type == "decoder" and args.idm_warmup_fraction == 0.2
    assert args.validation_batches == 0 and args.latent_dim == 32
    assert TRAIN.validate_single_space_chunk_idm_treatment(
        profile_name=profile.name, latent_dim=32, weight=1.0
    ) == 1.0
    meta, complete = cache_identity
    idm_cache = ({**meta, "action_sidecar": {"action_dim": 26, "horizon": 32}}, complete)
    signature = _signature(args, profile, idm_cache)
    assert signature["schedule"] == _signature(visual, profile, cache_identity)["schedule"]
    assert signature["protocol"] == TRAIN.IDM_STAGE1_PROTOCOL
    assert signature["idm"]["sampling"] == "one_window_anchor_per_9_visual_rows"
    assert signature["idm"]["head"]["action_dim"] == 26
    assert signature["idm"]["head"]["actions_per_transition"] == 16


def test_agibot_idm_three_camera_head_backpropagates_to_codec():
    """The existing head handles three cameras and all 26 action coordinates."""
    codec = TRAIN.SemanticFeatureVAE(
        input_dim=64, latent_dim=32, model_dim=32,
        num_layers=1, num_heads=4, intermediate_size=64,
    )
    head = TRAIN.ChunkInverseDynamicsHead(
        latent_dim=32, action_dim=26, grid_size=(2, 2), num_views=3,
        hidden_dim=32, num_layers=2, num_heads=4,
    )
    task = TRAIN.SingleSpaceIDMTask(codec, head)
    rows = torch.randn(1, 4, 64)
    window = torch.randn(1, 9, 4, 64, requires_grad=True)
    output = task(rows, idm_window_tokens=window, sample_posterior=True)
    assert output.predicted_action.shape == (1, 32, 26)
    loss = TRAIN.single_space_idm_stage1_loss(
        output, rows, torch.zeros(1, 32, 26), torch.zeros(1, 32, dtype=torch.bool),
        torch.zeros(1, 26, dtype=torch.bool), row_batch_size=1, rows_per_window=9,
        kl_weight=1e-4, kl_scale=1.0, idm_weight=1.0, idm_scale=1.0,
    )
    loss.total.backward()
    assert torch.isfinite(loss.total)
    assert (window.grad.abs().sum((2, 3)) > 0).all()
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_stats_batch_size_is_configurable_without_changing_scientific_identity(
    cache_identity,
):
    """A runtime memory/throughput setting does not redefine the codec treatment."""
    defaults, profile = _args()
    configured, _ = _args("agibot_dinov3_4l", "--latent-stats-batch-size", "7")
    assert configured.latent_stats_batch_size == 7
    assert _signature(configured, profile, cache_identity) == _signature(
        defaults, profile, cache_identity
    )
    with pytest.raises(SystemExit):
        _args("agibot_dinov3_4l", "--latent-stats-batch-size", "0")


@pytest.mark.parametrize(
    "options",
    [
        ["--export-epochs", "0"],
        ["--export-epochs", "201"],
        ["--kl-warmup-epochs", "-1"],
    ],
)
def test_export_options_reject_out_of_schedule_values(options):
    """Optional controls never admit impossible epochs or negative warmup."""
    with pytest.raises(SystemExit):
        _args("dinov3", *options)


class Rows(Dataset):
    def __init__(self, values, split="train"):
        self.values = values
        self.split = split
        self.read_indices = []

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        self.read_indices.append(index)
        return self.values[index]


class MeanCodec(nn.Module):
    latent_dim = 2

    def __init__(self):
        super().__init__()
        self.batches = []

    def encode(self, tokens, *, sample_posterior):
        assert not sample_posterior
        self.batches.append(len(tokens))
        mean = tokens[..., :2]
        return mean, torch.zeros_like(mean), mean


def test_validation_zero_limit_reads_every_held_out_row(monkeypatch):
    class Counter(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = 0

        def forward(self, tokens, *, sample_posterior):
            assert not sample_posterior
            self.seen += len(tokens)
            return tokens

    monkeypatch.setattr(torch, "autocast", lambda **_: contextlib.nullcontext())
    monkeypatch.setattr(
        TRAIN,
        "_visual_losses",
        lambda model, output, tokens: {
            name: tokens.float().mean()
            for name in ("reconstruction", "mse", "cosine", "spectral", "kl")
        },
    )
    dataset = Rows(torch.arange(11.0).reshape(11, 1, 1), split="validation")
    model = Counter()
    metrics = TRAIN._validation(
        model, DataLoader(dataset, batch_size=3), device=CPU, max_batches=0
    )
    assert model.seen == 11
    assert metrics["mse"] == 5.0
    model.seen = 0
    TRAIN._validation(
        model, DataLoader(dataset, batch_size=3), device=CPU, max_batches=2
    )
    assert model.seen == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 encoder CUDA check")
def test_gpu_stats_match_bf16_export_and_preserve_training_weights():
    _, profile = _args()
    torch.manual_seed(30)
    model = (
        TRAIN.SemanticFeatureVAE(
            input_dim=8,
            latent_dim=2,
            model_dim=8,
            num_layers=1,
            num_heads=2,
            intermediate_size=16,
        )
        .cuda()
        .eval()
    )
    with torch.no_grad():
        model.encoder_norm.weight.uniform_(0.82, 1.17)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    rows = torch.randn(9, 196, 8)
    mean, std, count = TRAIN._latent_stats(
        model,
        Rows(rows),
        rank=0,
        world_size=1,
        device=torch.device("cuda"),
        workers=0,
        profile=profile,
        batch_size=9,
    )
    encoder = TRAIN.FrozenSemanticVAEEncoder(
        input_dim=8,
        latent_dim=2,
        model_dim=8,
        num_layers=1,
        num_heads=2,
        intermediate_size=16,
        num_views=3,
        resample_mode="adaptive_avg",
        output_view_layout="robotwin",
        normalize_after_resample=True,
    )
    encoder.load_state_dict(TRAIN._encoder_state(model), strict=False)
    encoder.to(device="cuda", dtype=torch.bfloat16).eval()
    native = rows.reshape(1, 3, 3, 14, 14, 8).permute(0, 1, 3, 2, 4, 5)
    native = native.reshape(1, 3 * 14 * 42, 8).cuda().bfloat16()
    with torch.no_grad():
        latents = encoder.encode(native, grid_size=(3, 14, 42))
        pooled = TRAIN.pool_robotwin_rows(
            latents.reshape(1, 3, 14, 3, 14, 2)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(9, 196, 2),
            row_indices=torch.arange(9),
            source_grid=(14, 14),
            target_grid=(12, 10),
        ).double()
    assert count == 360
    torch.testing.assert_close(mean, pooled.mean(0).float().cpu(), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        std, pooled.std(0, correction=0).float().cpu(), rtol=1e-6, atol=1e-7
    )
    for name, value in model.state_dict().items():
        assert value.dtype == torch.float32
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def _values():
    spatial = torch.arange(196, dtype=torch.float32).reshape(1, 196, 1) / 8
    rows = torch.arange(18, dtype=torch.float32).reshape(18, 1, 1)
    cameras = rows.remainder(3) * 80
    return torch.cat(
        (spatial + rows + cameras, spatial.square() - rows - cameras), dim=-1
    )


def _expected_pooled(values, indices):
    shapes = ((8, 10), (4, 5), (4, 5))
    return torch.cat(
        [
            F.adaptive_avg_pool2d(
                values[index].reshape(14, 14, -1).permute(2, 0, 1)[None],
                shapes[index % 3],
            )
            .permute(0, 2, 3, 1)
            .reshape(-1, values.shape[-1])
            for index in indices
        ]
    ).double()


def test_batched_stats_weight_final_tokens_and_exclude_validation():
    """Train-only head/wrist statistics use 80/20/20 tokens, not equal row weights."""
    _, profile = _args()
    values = _values()
    dataset = Rows(values)
    codec = MeanCodec()
    mean, std, count = TRAIN._latent_stats(
        codec,
        dataset,
        rank=0,
        world_size=1,
        device=CPU,
        workers=0,
        profile=profile,
        batch_size=5,
    )
    expected = _expected_pooled(values, range(18))
    assert count == 6 * 120 == len(expected)
    torch.testing.assert_close(mean, expected.mean(0).float())
    torch.testing.assert_close(std, expected.std(0, correction=0).float())
    assert not torch.allclose(mean, values.reshape(-1, 2).mean(0))
    assert codec.batches == [5, 5, 5, 3]
    assert dataset.read_indices == list(range(18))
    validation = Rows(values + 1e6, split="validation")
    with pytest.raises(ValueError, match="train split only"):
        TRAIN._latent_stats(
            codec,
            validation,
            rank=0,
            world_size=1,
            device=CPU,
            workers=0,
            profile=profile,
        )
    assert validation.read_indices == []
    codec.batches.clear()
    automatic = TRAIN._latent_stats(
        codec, dataset, rank=0, world_size=1, device=CPU, workers=0, profile=profile
    )
    assert codec.batches == [18]
    torch.testing.assert_close(automatic[0], mean)
    torch.testing.assert_close(automatic[1], std)


def test_stats_use_global_camera_indices_on_uneven_rank_shards():
    """Strided rank shards keep global camera IDs and combine by token counts."""
    _, profile = _args()
    values = _values()
    total_sum = torch.zeros(2, dtype=torch.float64)
    total_square = torch.zeros_like(total_sum)
    total_count = 0
    for rank in range(4):
        dataset = Rows(values)
        mean, std, count = TRAIN._latent_stats(
            MeanCodec(),
            dataset,
            rank=rank,
            world_size=4,
            device=CPU,
            workers=0,
            profile=profile,
            batch_size=2,
        )
        indices = list(range(rank, len(values), 4))
        assert dataset.read_indices == indices
        pooled = _expected_pooled(values, indices)
        assert count == len(pooled)
        torch.testing.assert_close(mean, pooled.mean(0).float())
        torch.testing.assert_close(std, pooled.std(0, correction=0).float())
        total_sum += mean.double() * count
        total_square += (std.double().square() + mean.double().square()) * count
        total_count += count
    expected = _expected_pooled(values, range(len(values)))
    mean = total_sum / total_count
    variance = total_square / total_count - mean.square()
    assert total_count == len(expected)
    torch.testing.assert_close(mean, expected.mean(0), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        variance.sqrt(), expected.std(0, correction=0), rtol=1e-6, atol=1e-6
    )


def test_legacy_stats_still_measure_native_tokens_one_row_at_a_time():
    """Omitting the new profile preserves the original calibration reduction."""
    codec = MeanCodec()
    values = _values()
    mean, std, count = TRAIN._latent_stats(
        codec, Rows(values), rank=0, world_size=1, device=CPU, workers=0
    )
    assert codec.batches == [1] * 18
    assert count == 18 * 196
    torch.testing.assert_close(mean, values.double().reshape(-1, 2).mean(0).float())
    torch.testing.assert_close(
        std, values.double().reshape(-1, 2).std(0, correction=0).float()
    )


def _distributed_stats_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        rank=rank,
        world_size=4,
        init_method=rendezvous,
        timeout=timedelta(seconds=30),
    )
    try:
        _, profile = _args()
        values = _values()[:3]
        mean, std, count = TRAIN._latent_stats(
            MeanCodec(),
            Rows(values),
            rank=rank,
            world_size=4,
            device=CPU,
            workers=0,
            profile=profile,
            batch_size=2,
        )
        expected = _expected_pooled(values, range(3))
        assert count == 120
        torch.testing.assert_close(mean, expected.mean(0).float())
        torch.testing.assert_close(std, expected.std(0, correction=0).float())

        class FailingRows(Rows):
            def __getitem__(self, index):
                if rank == 1:
                    raise ValueError("injected rank failure")
                return super().__getitem__(index)

        with pytest.raises(RuntimeError, match="injected rank failure"):
            TRAIN._latent_stats(
                MeanCodec(),
                FailingRows(values),
                rank=rank,
                world_size=4,
                device=CPU,
                workers=0,
                profile=profile,
            )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.slow
@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="CPU Gloo unavailable"
)
def test_cpu_distributed_stats_reduce_token_counts_and_synchronize_failures(tmp_path):
    """All ranks, including an empty shard, receive global stats or the same error."""
    torch.multiprocessing.spawn(
        _distributed_stats_worker,
        args=((tmp_path / "gloo-init").as_uri(),),
        nprocs=4,
        join=True,
    )


def _tiny_codec():
    return TRAIN.SemanticFeatureVAE(
        input_dim=32,
        latent_dim=32,
        model_dim=32,
        num_layers=1,
        num_heads=4,
        intermediate_size=64,
    )


@pytest.mark.parametrize("profile_name", ["agibot_dinov3_4l", "dinov3"])
def test_encoder_export_roundtrip_records_only_nondefault_layout(
    tmp_path, cache_identity, profile_name
):
    """Only AGIbot exports declare post-pool normalization and robotwin output."""
    _, profile = _args(profile_name)
    profile = replace(profile, input_dim=32)
    model = _tiny_codec()
    checkpoint = tmp_path / "checkpoint_final.pt"
    TRAIN._atomic_torch_save(
        TRAIN._feature_checkpoint_payload(
            model=model,
            profile=profile,
            epoch=30,
            update_step=210,
            best_validation=0.5,
        ),
        checkpoint,
    )
    path = tmp_path / "encoder.pt"
    export = TRAIN._export_encoder(
        model=model,
        checkpoint=checkpoint,
        output=path,
        profile=profile,
        latent_mean=torch.zeros(32),
        latent_std=torch.ones(32),
        token_count=360,
        stage1_objective="visual_reconstruction_plus_kl",
    )
    payload = torch.load(path, weights_only=True)
    loaded = TRAIN.FrozenSemanticVAEEncoder.from_artifact(path)
    assert loaded.architecture() == export["architecture"]
    assert payload["metadata"]["posterior_readout"] == "mean"
    assert payload["metadata"]["source_checkpoint"] == str(checkpoint)
    if profile_name == "agibot_dinov3_4l":
        assert payload["architecture"]["output_view_layout"] == "robotwin"
        assert payload["architecture"]["normalize_after_resample"] is True
        assert payload["metadata"]["latent_stat_space"] == "post_pool_policy_grid"
        assert payload["metadata"]["latent_stat_weighting"] == "global_final_tokens"
        assert payload["metadata"]["latent_stat_split"] == "train"
        assert payload["metadata"]["policy_grid"] == [12, 10]
    else:
        assert "output_view_layout" not in payload["architecture"]
        assert "normalize_after_resample" not in payload["architecture"]
        assert "latent_stat_space" not in payload["metadata"]


def _draw():
    return random.random(), np.random.random(5), torch.rand(5)


def _assert_draw_equal(actual, expected):
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])
    assert torch.equal(actual[2], expected[2])


@pytest.mark.parametrize("fail", [False, True])
def test_training_rng_and_module_modes_restore_even_after_export_failure(fail):
    """Export work cannot advance Python, NumPy or Torch streams, even on failure."""
    model = _tiny_codec().train()
    model.encoder_norm.eval()
    before = TRAIN._capture_rng_state(CPU)
    expected = _draw()
    TRAIN._restore_rng_state(before, CPU)
    try:
        with TRAIN._preserve_training_rng(model, CPU):
            _draw()
            model.eval()
            _tiny_codec()
            if fail:
                raise RuntimeError("export interrupted")
    except RuntimeError:
        assert fail
    _assert_draw_equal(_draw(), expected)
    assert model.training and not model.encoder_norm.training


@pytest.fixture
def epoch_run(tmp_path, cache_identity):
    args, profile = _args()
    profile = replace(profile, input_dim=32, native_grid=(2, 2), policy_grid=(3, 2))
    signature = _signature(args, profile, cache_identity)
    history = [
        {"epoch": epoch, "validation": {"reconstruction": 0.5}}
        for epoch in range(1, 31)
    ]
    model = _tiny_codec().train()
    TRAIN._atomic_torch_save(
        {
            "model": model.state_dict(),
            "signature": signature,
            "epoch": 30,
            "optimizer": {},
            "scheduler": {},
            "rng_states": [TRAIN._capture_rng_state(CPU)],
        },
        tmp_path / "checkpoint_resume.pt",
    )
    return {
        "model": model,
        "dataset": Rows(torch.ones(9, 4, 32)),
        "profile": profile,
        "output_dir": tmp_path,
        "epoch": 30,
        "update_step": 210,
        "best_validation": 0.5,
        "history": history,
        "signature": signature,
        "rank": 0,
        "world_size": 1,
        "device": CPU,
        "workers": 0,
    }


def test_epoch_export_is_atomic_rng_neutral_and_reusable(epoch_run, monkeypatch):
    """One published directory contains a full codec, resume state and calibrated encoder."""
    before = TRAIN._capture_rng_state(CPU)
    expected = _draw()
    TRAIN._restore_rng_state(before, CPU)
    TRAIN._export_epoch(**epoch_run)
    _assert_draw_equal(_draw(), expected)
    assert epoch_run["model"].training
    directory = epoch_run["output_dir"] / "epoch_030"
    assert {path.name for path in directory.iterdir()} == {
        *TRAIN._EPOCH_OUTPUTS,
        "manifest.json",
    }
    manifest = TRAIN._validate_epoch_export(
        directory, signature=epoch_run["signature"], epoch=30
    )
    checkpoint = torch.load(directory / "checkpoint_final.pt", weights_only=True)
    assert checkpoint["epoch"] == 30 and checkpoint["global_step"] == 210
    assert any(key.startswith("decoder_blocks.") for key in checkpoint["state_dict"])
    for key, value in epoch_run["model"].state_dict().items():
        assert torch.equal(value, checkpoint["state_dict"][key])
    encoder = torch.load(directory / "encoder.pt", weights_only=True)
    assert encoder["metadata"]["source_checkpoint"] == str(
        directory / "checkpoint_final.pt"
    )
    assert manifest["encoder"]["artifact"] == str(directory / "encoder.pt")
    monkeypatch.setattr(
        TRAIN, "_latent_stats", lambda *a, **k: pytest.fail("recalibrated export")
    )
    TRAIN._export_epoch(**epoch_run)
    assert (
        TRAIN._validate_epoch_export(
            directory, signature=epoch_run["signature"], epoch=30
        )
        == manifest
    )


def test_failed_export_leaves_resume_intact_and_can_be_retried(epoch_run, monkeypatch):
    """Interrupted staging is never published or mistaken for a completed epoch."""
    output_dir = epoch_run["output_dir"]
    resume_bytes = (output_dir / "checkpoint_resume.pt").read_bytes()
    original = TRAIN._export_encoder

    def fail_export(**_kwargs):
        _draw()
        raise ValueError("injected export failure")

    monkeypatch.setattr(TRAIN, "_export_encoder", fail_export)
    before = TRAIN._capture_rng_state(CPU)
    expected = _draw()
    TRAIN._restore_rng_state(before, CPU)
    with pytest.raises(RuntimeError, match="injected export failure"):
        TRAIN._export_epoch(**epoch_run)
    _assert_draw_equal(_draw(), expected)
    assert not (output_dir / "epoch_030").exists()
    assert list(output_dir.glob(".epoch_*.tmp.*")) == []
    assert (output_dir / "checkpoint_resume.pt").read_bytes() == resume_bytes
    TRAIN._validate_export_history(
        output_dir,
        signature=epoch_run["signature"],
        completed_epoch=30,
        history=epoch_run["history"],
    )
    monkeypatch.setattr(TRAIN, "_export_encoder", original)
    TRAIN._export_epoch(**epoch_run)
    TRAIN._validate_export_history(
        output_dir,
        signature=epoch_run["signature"],
        completed_epoch=30,
        history=epoch_run["history"],
    )


@pytest.mark.parametrize("mismatch", ["signature", "missing", "resume", "history"])
def test_existing_exports_fail_closed_without_overwriting(epoch_run, mismatch):
    """Setting, file and trajectory mismatches cannot mix epoch artifacts."""
    TRAIN._export_epoch(**epoch_run)
    directory = epoch_run["output_dir"] / "epoch_030"
    manifest_before = (directory / "manifest.json").read_bytes()
    if mismatch == "signature":
        epoch_run["signature"] = {**epoch_run["signature"], "seed": 43}
    elif mismatch == "missing":
        (directory / "latent_stats.pt").unlink()
    elif mismatch == "resume":
        TRAIN._atomic_torch_save(
            {"wrong": True}, epoch_run["output_dir"] / "checkpoint_resume.pt"
        )
    else:
        epoch_run["history"] = [
            *epoch_run["history"][:-1],
            {"epoch": 30, "different": True},
        ]
    with pytest.raises(RuntimeError):
        TRAIN._export_epoch(**epoch_run)
    assert (directory / "manifest.json").read_bytes() == manifest_before


def test_resume_cannot_skip_missing_historical_export(epoch_run):
    """Later weights must never be relabeled as an earlier missing endpoint."""
    with pytest.raises(ValueError, match="Missing historical"):
        TRAIN._validate_export_history(
            epoch_run["output_dir"],
            signature=epoch_run["signature"],
            completed_epoch=31,
            history=epoch_run["history"],
        )


@pytest.mark.slow
@pytest.mark.parametrize("interrupted_export", [False, True])
def test_cpu_training_resume_after_export_matches_uninterrupted_run(
    tmp_path, cache_identity, monkeypatch, interrupted_export
):
    """Stochastic S-VAE training preserves weights, RNG and exports across an ep30 restart."""
    original_model = TRAIN.SemanticFeatureVAE
    original_autocast = torch.autocast
    profile = replace(
        TRAIN.get_single_space_profile("agibot_dinov3_4l"),
        input_dim=32,
        native_grid=(2, 2),
        policy_grid=(3, 2),
    )
    meta, complete = cache_identity
    meta["profile"] = TRAIN.profile_contract(profile)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    TRAIN._atomic_json(meta, cache_dir / TRAIN.META_FILENAME)
    values = torch.randn(9, 4, 32, generator=torch.Generator().manual_seed(123))

    class TinyVAE(original_model):
        def __init__(self, **_kwargs):
            super().__init__(
                input_dim=32,
                latent_dim=32,
                model_dim=32,
                num_layers=1,
                num_heads=4,
                intermediate_size=64,
            )

        def forward(self, tokens, *, sample_posterior):
            assert sample_posterior is self.training
            return super().forward(tokens, sample_posterior=sample_posterior)

    def dataset(_root, *, split, **_kwargs):
        result = Rows(values if split == "train" else values + 0.5, split=split)
        result.meta = meta
        return result

    def autocast(*args, **kwargs):
        if kwargs.get("device_type") == "cuda":
            kwargs["device_type"] = "cpu"
        return original_autocast(*args, **kwargs)

    monkeypatch.setattr(TRAIN, "SemanticFeatureVAE", TinyVAE)
    monkeypatch.setattr(TRAIN, "get_single_space_profile", lambda _name: profile)
    monkeypatch.setattr(TRAIN, "RawFeatureDataset", dataset)
    monkeypatch.setattr(TRAIN, "validate_raw_feature_cache", lambda *a, **k: complete)
    monkeypatch.setattr(TRAIN, "_init_distributed", lambda: (0, 1, 0, CPU))
    monkeypatch.setattr(torch, "autocast", autocast)

    def run(name, stop=0):
        output = tmp_path / name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(SCRIPT),
                "--profile",
                profile.name,
                "--cache-dir",
                str(cache_dir),
                "--output-dir",
                str(output),
                "--num-workers",
                "0",
                "--micro-batch",
                "9",
                "--gradient-accumulation",
                "1",
                "--stop-after-epoch",
                str(stop),
            ],
        )
        TRAIN.main()
        return output

    uninterrupted = run("full")
    resumed = tmp_path / "resumed"
    export_before = None
    if interrupted_export:
        original_export = TRAIN._export_epoch

        def interrupt(**kwargs):
            if kwargs["epoch"] == 30:
                raise RuntimeError("interrupted before epoch export")
            return original_export(**kwargs)

        monkeypatch.setattr(TRAIN, "_export_epoch", interrupt)
        with pytest.raises(RuntimeError, match="interrupted before epoch export"):
            run("resumed", stop=30)
        assert not (resumed / "epoch_030").exists()
        monkeypatch.setattr(TRAIN, "_export_epoch", original_export)
    else:
        run("resumed", stop=30)
        export_before = (resumed / "epoch_030" / "manifest.json").read_bytes()
    assert not (resumed / "COMPLETE.json").exists()
    run("resumed")
    if export_before is not None:
        assert (resumed / "epoch_030" / "manifest.json").read_bytes() == export_before
    full = torch.load(uninterrupted / "checkpoint_resume.pt", weights_only=False)
    restarted = torch.load(resumed / "checkpoint_resume.pt", weights_only=False)
    assert full["history"] == restarted["history"]
    assert full["scheduler"] == restarted["scheduler"]
    assert full["epoch"] == restarted["epoch"] == 200
    for key in full["model"]:
        assert torch.equal(full["model"][key], restarted["model"][key]), key
    assert torch.equal(
        full["rng_states"][0]["torch"], restarted["rng_states"][0]["torch"]
    )
    for output in (uninterrupted, resumed):
        complete_payload = TRAIN._validate_stage1_complete(
            output, expected_signature=full["signature"]
        )
        assert all(
            f"epoch_{epoch:03d}/encoder.pt" in complete_payload["outputs"]
            for epoch in (30, 100, 200)
        )
        stats = torch.load(output / "latent_stats.pt", weights_only=True)
        terminal_stats = torch.load(
            output / "epoch_200/latent_stats.pt", weights_only=True
        )
        assert torch.equal(stats["latent_mean"], terminal_stats["latent_mean"])
        assert stats["token_count"] == 18
    assert math.isfinite(full["best_validation"])
