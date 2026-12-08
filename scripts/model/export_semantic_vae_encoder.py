#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Export a frozen, normalized semantic-VAE encoder for policy training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from vr4wam.research.representation.semantic_vae import (
    FrozenSemanticVAEEncoder,
    SemanticFeatureVAE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_stats_frame_sampling(source_metadata: dict[str, Any]) -> str:
    """Derive the only valid latent-stat sampling contract for one checkpoint."""
    action_auxiliary = source_metadata.get("action_auxiliary")
    if action_auxiliary is not None and not isinstance(action_auxiliary, dict):
        raise TypeError("Semantic-VAE action-auxiliary metadata must be a mapping.")
    if isinstance(action_auxiliary, dict) and bool(
        action_auxiliary.get("reconstruct_future", True)
    ):
        return "current_and_future_transition_endpoints"
    return "current_frame"


def _load_source(path: Path) -> tuple[SemanticFeatureVAE, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("Semantic-VAE checkpoint must be a dictionary.")
    if payload.get("format") != "fastwam_semantic_feature_vae_v1":
        raise ValueError(
            f"Unsupported Semantic-VAE checkpoint format: {payload.get('format')!r}."
        )
    architecture = payload.get("architecture")
    state_dict = payload.get("state_dict")
    if not isinstance(architecture, dict) or not isinstance(state_dict, dict):
        raise TypeError("Semantic-VAE checkpoint lacks architecture/state_dict.")
    model = SemanticFeatureVAE(**architecture)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, payload


def _encoder_state(model: SemanticFeatureVAE) -> dict[str, torch.Tensor]:
    prefixes = (
        "encoder_input.",
        "encoder_blocks.",
        "encoder_norm.",
        "posterior.",
    )
    state = {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
        if name.startswith(prefixes)
    }
    expected = {
        name
        for name in FrozenSemanticVAEEncoder(
            input_dim=model.input_dim,
            latent_dim=model.latent_dim,
            model_dim=model.model_dim,
            num_layers=model.num_layers,
            num_heads=model.num_heads,
            intermediate_size=model.intermediate_size,
        ).state_dict()
        if name not in {"latent_mean", "latent_std"}
    }
    if set(state) != expected:
        raise ValueError(
            "Exported semantic encoder state is incomplete: "
            f"missing={sorted(expected - set(state))[:5]}, "
            f"unexpected={sorted(set(state) - expected)[:5]}."
        )
    return state


def export(
    *,
    source: Path,
    output: Path,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    sample_count: int,
    stats_frame_sampling: str | None = None,
    stats_source: Path | None = None,
) -> dict[str, Any]:
    model, source_payload = _load_source(source)
    encoder = FrozenSemanticVAEEncoder(
        input_dim=model.input_dim,
        latent_dim=model.latent_dim,
        model_dim=model.model_dim,
        num_layers=model.num_layers,
        num_heads=model.num_heads,
        intermediate_size=model.intermediate_size,
        num_views=2,
        view_layout="horizontal",
    )
    architecture = encoder.architecture()
    missing, unexpected = encoder.load_state_dict(_encoder_state(model), strict=False)
    if set(missing) != {"latent_mean", "latent_std"} or unexpected:
        raise ValueError(
            "Semantic encoder export mismatch: "
            f"missing={missing}, unexpected={unexpected}."
        )
    encoder.set_latent_stats(mean=latent_mean, std=latent_std)
    source_metadata = source_payload.get("metadata", {})
    if not isinstance(source_metadata, dict):
        raise TypeError("Semantic-VAE source metadata must be a mapping.")
    feature_layers = source_metadata.get("feature_layers", [11])
    action_auxiliary = source_metadata.get("action_auxiliary")
    normalization_frame_sampling = _expected_stats_frame_sampling(source_metadata)
    if action_auxiliary is not None and stats_frame_sampling is None:
        raise ValueError(
            "Action-aware semantic encoder export requires stats frame_sampling."
        )
    if (
        stats_frame_sampling is not None
        and str(stats_frame_sampling) != normalization_frame_sampling
    ):
        raise ValueError(
            "Semantic latent stats/checkpoint sampling mismatch: "
            f"{stats_frame_sampling!r} != {normalization_frame_sampling!r}."
        )
    stats_metadata: dict[str, Any] = {
        "normalization_frame_sampling": normalization_frame_sampling,
    }
    if stats_source is not None:
        stats_source = Path(stats_source)
        if not stats_source.is_file():
            raise FileNotFoundError(f"Semantic latent stats do not exist: {stats_source}")
        stats_metadata.update({"latent_stats_source": str(stats_source)})
    artifact = {
        "format": FrozenSemanticVAEEncoder.artifact_format,
        "architecture": architecture,
        "state_dict": {
            name: value.detach().cpu().contiguous()
            for name, value in encoder.state_dict().items()
            if name not in {"latent_mean", "latent_std"}
        },
        "stats": {
            "latent_mean": latent_mean.detach().float().cpu().contiguous(),
            "latent_std": latent_std.detach().float().cpu().contiguous(),
        },
        "metadata": {
            "source_checkpoint": str(source),
            "source_epoch": int(source_payload.get("epoch", -1)),
            "source_global_step": int(source_payload.get("global_step", -1)),
            "teacher": str(
                source_metadata.get("teacher", "dinov2_vitb14_reg_final")
            ),
            "teacher_width": int(source_metadata.get("teacher_width", model.input_dim)),
            "feature_layers": [int(layer) for layer in feature_layers],
            "feature_grid_per_view": [16, 16],
            "frame_contract": "independent_frames_and_views",
            "posterior_readout": "mean",
            "normalization": "per_channel_training_distribution_zscore",
            "stage1_action_auxiliary": dict(action_auxiliary or {}),
            "latent_stat_token_count": int(sample_count),
            **stats_metadata,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output)
    loaded = FrozenSemanticVAEEncoder.from_artifact(output)
    if loaded.architecture() != architecture:
        raise RuntimeError("Semantic encoder artifact failed architecture round-trip.")
    return {
        "artifact": str(output),
        "sha256": _sha256(output),
        "architecture": architecture,
        "metadata": artifact["metadata"],
        "latent_mean_abs": float(latent_mean.float().abs().mean().item()),
        "latent_std_mean": float(latent_std.float().mean().item()),
        "latent_std_min": float(latent_std.float().min().item()),
        "latent_std_max": float(latent_std.float().max().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    stats = torch.load(args.stats, map_location="cpu", weights_only=True)
    if not isinstance(stats, dict):
        raise TypeError("Latent statistics must be a dictionary.")
    frame_sampling = stats.get("frame_sampling")
    if frame_sampling is not None and not isinstance(frame_sampling, str):
        raise TypeError("Latent statistics frame_sampling must be a string when set.")
    summary = export(
        source=args.source,
        output=args.output,
        latent_mean=stats.get("latent_mean"),
        latent_std=stats.get("latent_std"),
        sample_count=int(stats.get("token_count", -1)),
        stats_frame_sampling=frame_sampling,
        stats_source=args.stats,
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
