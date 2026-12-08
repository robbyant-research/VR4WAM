# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vr4wam.research.representation.semantic_vae import SemanticFeatureVAE


def _tiny_codec() -> SemanticFeatureVAE:
    torch.manual_seed(7)
    return SemanticFeatureVAE(
        input_dim=24,
        latent_dim=6,
        num_layers=1,
        num_heads=4,
        intermediate_size=48,
    )


def test_semantic_feature_vae_shapes_and_eval_are_deterministic() -> None:
    codec = _tiny_codec()
    tokens = torch.randn(2, 9, 24)

    codec.eval()
    first = codec(tokens)
    second = codec(tokens)

    assert first.latents.shape == (2, 9, 6)
    assert first.reconstruction.shape == tokens.shape
    torch.testing.assert_close(first.latents, first.mean)
    torch.testing.assert_close(first.latents, second.latents)
    assert "model_dim" not in codec.architecture()


def test_semantic_feature_vae_keeps_transformer_width_fixed_for_wide_inputs() -> None:
    codec = SemanticFeatureVAE(
        input_dim=24,
        latent_dim=6,
        model_dim=16,
        num_layers=1,
        num_heads=4,
        intermediate_size=32,
    ).eval()
    tokens = torch.randn(2, 9, 24)

    output = codec(tokens)

    assert output.latents.shape == (2, 9, 6)
    assert output.reconstruction.shape == tokens.shape
    assert codec.architecture()["model_dim"] == 16


def test_semantic_feature_vae_sampling_uses_local_generator() -> None:
    codec = _tiny_codec().train()
    tokens = torch.randn(2, 9, 24)
    state = torch.random.get_rng_state()

    first = codec(
        tokens,
        generator=torch.Generator().manual_seed(101),
    )
    second = codec(
        tokens,
        generator=torch.Generator().manual_seed(101),
    )

    assert torch.equal(torch.random.get_rng_state(), state)
    torch.testing.assert_close(first.latents, second.latents, rtol=0.0, atol=0.0)


def test_semantic_feature_vae_losses_are_finite_and_differentiable() -> None:
    codec = _tiny_codec().train()
    tokens = torch.randn(2, 9, 24)
    output = codec(tokens)
    losses = codec.reconstruction_losses(
        output,
        tokens,
        cosine_weight=1.0,
        spectral_weight=0.01,
    )
    total = losses["reconstruction"] + 1e-4 * losses["kl"]
    total.backward()

    assert all(torch.isfinite(value) for value in losses.values())
    assert any(parameter.grad is not None for parameter in codec.parameters())


def test_semantic_feature_vae_rejects_invalid_head_count() -> None:
    with pytest.raises(ValueError, match="divisible"):
        SemanticFeatureVAE(input_dim=24, latent_dim=6, num_heads=5)
