# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU-only AGIbot V-JEPA visual S-VAE32 schedule and export contracts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vr4wam.research.representation.camera_state_layout import pool_robotwin_rows
from vr4wam.research.representation.semantic_vae import FrozenSemanticVAEEncoder

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/training/train_single_space_svae.py"
)
SPEC = importlib.util.spec_from_file_location("agibot_vjepa21_svae_training", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
TRAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAIN)
PROFILE = "agibot_vjepa21"


def _args(*extra, profile=PROFILE):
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
        "profile": {"name": "agibot_vjepa21"},
        "train_windows": 50000,
        "validation_windows": 2000,
        "rows_per_window": 9,
        "dataset_seed": 42,
    }
    return meta, {"complete": True}


def _signature(args, profile, cache_identity):
    meta, _ = cache_identity
    return TRAIN._stage1_signature(
        profile=profile,
        model=SimpleNamespace(architecture=lambda: {"latent_dim": 32}),
        raw_cache_meta=meta,
        args=args,
        world_size=32,
        optimizer_updates=200 * 3516,
        scheduler_updates=200 * 3516,
    )


def test_vjepa_svae_defaults_match_dino_schedule_and_post_pool_contract(cache_identity):
    """Only the teacher identity changes, not 200ep training or calibration rules."""
    args, profile = _args()
    assert (args.latent_dim, args.epochs, args.scheduler_epochs) == (32, 200, 200)
    assert args.export_epochs == [30, 100, 200] and args.kl_warmup_epochs == 10
    assert args.validation_batches == 0 and args.latent_stats_batch_size == 32
    assert args.idm_weight == 0.0
    assert not args.explicit_schedule_contract
    signature = _signature(args, profile, cache_identity)
    assert signature["protocol"] == TRAIN.STAGE1_PROTOCOL
    assert "idm" not in signature
    assert signature["training_posterior_readout"] == "sample"
    assert signature["row_sampling"] == "distributed_shuffle_pad_to_world_size"
    assert signature["partial_accumulation"] == "actual_microbatch_count"
    assert signature["latent_statistics"] == {
        "latent_stat_space": "post_pool_policy_grid",
        "latent_stat_split": "train",
        "latent_stat_weighting": "global_final_tokens",
        "policy_grid": [12, 10],
        "output_view_layout": "robotwin",
        "normalize_after_resample": True,
    }
    dino_args, dino = _args(profile="agibot_dinov3_4l")
    dino_signature = _signature(dino_args, dino, cache_identity)
    assert {k: v for k, v in signature.items() if k != "profile"} == {
        k: v for k, v in dino_signature.items() if k != "profile"
    }
    explicit, _ = _args("--scheduler-epochs", "200")
    assert _signature(explicit, profile, cache_identity) == signature
    assert (
        TRAIN._kl_warmup_updates(args=args, updates_per_epoch=7, scheduler_updates=1400)
        == 70
    )
    assert dino_signature != signature


@pytest.mark.parametrize(
    "options",
    [
        ["--latent-dim", "16"],
        ["--epochs", "30"],
        ["--epochs", "100"],
        ["--scheduler-epochs", "100"],
        ["--kl-warmup-epochs", "40"],
        ["--lr-schedule", "cosine_to_zero"],
        ["--export-epochs", "200"],
        ["--idm-weight", "1"],
        ["--idm-weight", "0.001"],
        ["--idm-weight", "nan"],
        ["--latent-stats-batch-size", "0"],
        ["--validation-batches", "-1"],
    ],
)
def test_vjepa_svae_refuses_unapproved_science_before_cuda(options, monkeypatch):
    """No V-JEPA IDM, shortened codec or incompatible statistics option reaches CUDA."""
    monkeypatch.setattr(TRAIN, "_init_distributed", lambda: pytest.fail("CUDA reached"))
    with pytest.raises(SystemExit) as error:
        _args(*options)
    assert error.value.code == 2


def test_vjepa_rules_leave_dino_idm_and_legacy_defaults_intact():
    """Extending the AGIbot collection does not expand the approved IDM collection."""
    args, _ = _args("--idm-weight", "1", profile="agibot_dinov3_4l")
    assert args.idm_weight == 1 and args.export_epochs == []
    args, _ = _args(profile="vjepa21")
    assert args.latent_dim == 32 and args.validation_batches == 64
    assert args.kl_warmup_epochs is None and args.export_epochs == []


def test_vjepa_sampler_and_partial_accumulation_use_agibot_rules():
    """The fixed nine-row cache is padded, not truncated, across 32 ranks."""
    sampler = TRAIN._train_sampler(
        range(450000), profile_name=PROFILE, rank=0, world_size=32, seed=42
    )
    assert sampler.total_size == 450016 and len(sampler) == 14063
    assert not sampler.drop_last
    dino = TRAIN._train_sampler(
        range(450000), profile_name="agibot_dinov3_4l", rank=0, world_size=32, seed=42
    )
    assert list(sampler) == list(dino)
    for step, expected in ((1, 4), (14060, 4), (14061, 3), (14063, 3)):
        assert (
            TRAIN._accumulation_divisor(
                micro_step=step,
                loader_steps=14063,
                accumulation=4,
                profile_name=PROFILE,
            )
            == expected
        )


class _MeanCodec(nn.Module):
    latent_dim = 32

    def encode(self, tokens, *, sample_posterior):
        assert not sample_posterior
        return tokens[..., :32], None, None


class _Rows(torch.utils.data.Dataset):
    def __init__(self, values, split="train"):
        self.values, self.split = values, split

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


def test_vjepa_svae_stats_pool_24x24_before_fitting_32_channels():
    """S-VAE32 calibration uses full final-token weights and refuses held-out rows."""
    _, profile = _args()
    values = torch.arange(9 * 576).float().reshape(9, 576, 1).expand(-1, -1, 32) / 4096
    kwargs = {
        "rank": 0,
        "world_size": 1,
        "device": torch.device("cpu"),
        "workers": 0,
        "profile": profile,
        "batch_size": 4,
    }
    mean, std, count = TRAIN._latent_stats(_MeanCodec(), _Rows(values), **kwargs)
    expected = pool_robotwin_rows(
        values, row_indices=torch.arange(9), source_grid=(24, 24), target_grid=(12, 10)
    )
    assert count == 360 and mean.shape == std.shape == (32,)
    torch.testing.assert_close(mean, expected.mean(0))
    torch.testing.assert_close(std, expected.std(0, unbiased=False))
    with pytest.raises(ValueError, match="train split"):
        TRAIN._latent_stats(_MeanCodec(), _Rows(values, split="validation"), **kwargs)


def test_vjepa_svae_export_preserves_1408_to_32_interface(tmp_path, cache_identity):
    """The existing encoder exporter supports V-JEPA dimensions without an IDM head."""
    _, profile = _args()
    model = TRAIN.SemanticFeatureVAE(
        input_dim=1408,
        latent_dim=32,
        model_dim=32,
        num_layers=1,
        num_heads=4,
        intermediate_size=64,
    )
    checkpoint, path = tmp_path / "checkpoint.pt", tmp_path / "encoder.pt"
    TRAIN._atomic_torch_save(
        TRAIN._feature_checkpoint_payload(
            model=model,
            profile=profile,
            epoch=200,
            update_step=700,
            best_validation=0.5,
        ),
        checkpoint,
    )
    TRAIN._export_encoder(
        model=model,
        checkpoint=checkpoint,
        output=path,
        profile=profile,
        latent_mean=torch.zeros(32),
        latent_std=torch.ones(32),
        token_count=18000000,
        stage1_objective="visual_reconstruction_plus_kl",
    )
    encoder = FrozenSemanticVAEEncoder.from_artifact(path)
    architecture = encoder.architecture()
    assert architecture["input_dim"] == 1408 and architecture["latent_dim"] == 32
    assert (
        architecture["num_views"] == 3 and architecture["view_layout"] == "horizontal"
    )
    assert architecture["output_view_layout"] == "robotwin"
    assert architecture["normalize_after_resample"]
    payload = torch.load(path, weights_only=True)
    assert payload["metadata"]["profile_contract"] == TRAIN.profile_contract(profile)
    assert payload["metadata"]["latent_stat_space"] == "post_pool_policy_grid"
    assert payload["metadata"]["stage1_objective"] == "visual_reconstruction_plus_kl"
    native = torch.zeros(1, 24 * 72, 1408)
    encoded = encoder.encode(native, grid_size=(1, 24, 72))
    assert encoded.shape == (1, 24 * 72, 32)
    pooled = encoder.resample_tokens(
        encoded, source_grid=(1, 24, 72), target_grid=(1, 12, 10)
    )
    assert pooled.shape == (1, 120, 32) and torch.isfinite(pooled).all()
