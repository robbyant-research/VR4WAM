# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from vr4wam.research.representation.semantic_vae import (
    FrozenSemanticVAEEncoder,
    SemanticFeatureVAE,
)
from scripts.model.export_semantic_vae_encoder import export


def _semantic_vae() -> SemanticFeatureVAE:
    torch.manual_seed(7)
    return SemanticFeatureVAE(
        input_dim=16,
        latent_dim=4,
        model_dim=8,
        num_layers=1,
        num_heads=4,
        intermediate_size=32,
    ).eval()


def test_exported_encoder_matches_stage1_posterior_mean(tmp_path) -> None:
    source = tmp_path / "stage1.pt"
    artifact = tmp_path / "encoder.pt"
    model = _semantic_vae()
    torch.save(
        {
            "format": "fastwam_semantic_feature_vae_v1",
            "architecture": model.architecture(),
            "state_dict": model.state_dict(),
            "epoch": 10,
            "global_step": 20,
        },
        source,
    )
    latent_mean = torch.tensor([0.1, -0.2, 0.3, -0.4])
    latent_std = torch.tensor([0.5, 1.0, 1.5, 2.0])
    summary = export(
        source=source,
        output=artifact,
        latent_mean=latent_mean,
        latent_std=latent_std,
        sample_count=1234,
    )
    assert summary["metadata"]["latent_stat_token_count"] == 1234
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(summary))

    encoder = FrozenSemanticVAEEncoder.from_artifact(artifact)
    tokens = torch.randn(2, 3 * 2 * 4 * 4, 16)
    actual = encoder(tokens, grid_size=(3, 4, 8))
    per_view = (
        tokens.reshape(2, 3, 4, 8, 16)
        .reshape(2, 3, 4, 2, 4, 16)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(2 * 3 * 2, 16, 16)
    )
    with torch.no_grad():
        _, expected_raw, _ = model.encode(per_view, sample_posterior=False)
    expected = (expected_raw.float() - latent_mean) / latent_std
    expected = (
        expected.reshape(2, 3, 2, 4, 4, 4)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(2, 3 * 4 * 8, 4)
    )
    torch.testing.assert_close(actual, expected)
    assert not any(parameter.requires_grad for parameter in encoder.parameters())
    assert "decoder" not in " ".join(encoder.state_dict())


def test_export_strips_action_auxiliary_state(tmp_path) -> None:
    source = tmp_path / "action_aware_stage1.pt"
    artifact = tmp_path / "encoder.pt"
    stats_source = tmp_path / "latent_stats.pt"
    model = _semantic_vae()
    torch.save(
        {
            "format": "fastwam_semantic_feature_vae_v1",
            "architecture": model.architecture(),
            "state_dict": model.state_dict(),
            "action_auxiliary": {
                "architecture": {"mode": "fdm_idm"},
                "state_dict": {
                    "dynamics_head.output.weight": torch.randn(4, 8),
                    "inverse_head.action_output.weight": torch.randn(7, 8),
                },
            },
            "metadata": {
                "action_auxiliary": {
                    "mode": "fdm_idm",
                    "reconstruct_future": False,
                }
            },
            "epoch": 30,
            "global_step": 60,
        },
        source,
    )
    torch.save({"frame_sampling": "current_frame"}, stats_source)

    with pytest.raises(ValueError, match="requires stats frame_sampling"):
        export(
            source=source,
            output=artifact,
            latent_mean=torch.zeros(4),
            latent_std=torch.ones(4),
            sample_count=1234,
        )

    with pytest.raises(ValueError, match="stats/checkpoint sampling mismatch"):
        export(
            source=source,
            output=artifact,
            latent_mean=torch.zeros(4),
            latent_std=torch.ones(4),
            sample_count=1234,
            stats_frame_sampling="current_and_future_transition_endpoints",
        )

    export(
        source=source,
        output=artifact,
        latent_mean=torch.zeros(4),
        latent_std=torch.ones(4),
        sample_count=1234,
        stats_frame_sampling="current_frame",
        stats_source=stats_source,
    )

    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    exported_names = " ".join(payload["state_dict"])
    assert "decoder" not in exported_names
    assert "dynamics_head" not in exported_names
    assert "inverse_head" not in exported_names
    assert "action_auxiliary" not in payload
    assert payload["metadata"]["normalization_frame_sampling"] == "current_frame"
    assert payload["metadata"]["latent_stats_source"] == str(stats_source)
    assert "latent_stats_sha256" not in payload["metadata"]
    assert payload["metadata"]["stage1_action_auxiliary"] == {
        "mode": "fdm_idm",
        "reconstruct_future": False,
    }


def test_semantic_encoder_never_mixes_frames_or_views() -> None:
    encoder = FrozenSemanticVAEEncoder(
        input_dim=16,
        latent_dim=4,
        num_layers=1,
        num_heads=4,
        intermediate_size=32,
        num_views=2,
    ).eval()
    encoder.set_latent_stats(mean=torch.zeros(4), std=torch.ones(4))
    tokens = torch.randn(1, 2 * 4 * 8, 16)
    baseline = encoder(tokens, grid_size=(2, 4, 8))
    changed = tokens.clone().reshape(1, 2, 4, 8, 16)
    changed[:, 1, :, 4:] += 20.0
    changed = encoder(changed.reshape(1, -1, 16), grid_size=(2, 4, 8))

    baseline = baseline.reshape(1, 2, 4, 8, 4)
    changed = changed.reshape(1, 2, 4, 8, 4)
    torch.testing.assert_close(changed[:, 0], baseline[:, 0])
    torch.testing.assert_close(changed[:, 1, :, :4], baseline[:, 1, :, :4])
    assert not torch.equal(changed[:, 1, :, 4:], baseline[:, 1, :, 4:])


def test_semantic_encoder_resamples_each_view_independently() -> None:
    encoder = FrozenSemanticVAEEncoder(
        input_dim=16,
        latent_dim=4,
        num_layers=1,
        num_heads=4,
        intermediate_size=32,
        num_views=2,
    )
    source = torch.zeros(1, 4 * 8, 4)
    source.reshape(1, 1, 4, 8, 4)[:, :, :, 4:] = 1.0
    resized = encoder.resample_tokens(
        source,
        source_grid=(1, 4, 8),
        target_grid=(1, 2, 4),
    ).reshape(1, 1, 2, 4, 4)
    torch.testing.assert_close(resized[:, :, :, :2], torch.zeros_like(resized[:, :, :, :2]))
    torch.testing.assert_close(resized[:, :, :, 2:], torch.ones_like(resized[:, :, :, 2:]))


def test_checkpoint_placeholder_round_trip_is_self_contained(tmp_path) -> None:
    artifact = tmp_path / "encoder.pt"
    model = _semantic_vae()
    source = tmp_path / "stage1.pt"
    torch.save(
        {
            "format": "fastwam_semantic_feature_vae_v1",
            "architecture": model.architecture(),
            "state_dict": model.state_dict(),
            "epoch": 30,
            "global_step": 60,
        },
        source,
    )
    export(
        source=source,
        output=artifact,
        latent_mean=torch.tensor([0.1, -0.2, 0.3, -0.4]),
        latent_std=torch.tensor([0.5, 1.0, 1.5, 2.0]),
        sample_count=1234,
    )
    trained = FrozenSemanticVAEEncoder.from_artifact(artifact)
    checkpoint_state = trained.state_dict()
    restored = FrozenSemanticVAEEncoder.checkpoint_placeholder(
        **trained.architecture()
    )
    restored.load_state_dict(checkpoint_state, strict=True)

    tokens = torch.randn(2, 3 * 4 * 8, 16)
    torch.testing.assert_close(
        restored(tokens, grid_size=(3, 4, 8)),
        trained(tokens, grid_size=(3, 4, 8)),
    )
