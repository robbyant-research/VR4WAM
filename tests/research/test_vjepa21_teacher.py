# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU-only contracts for the V-JEPA 2.1 teacher integration."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vr4wam.research.injection.teachers._vjepa21_encoder import (
    VJEPA21VisionTransformer,
    clean_vjepa21_target_encoder_state_dict,
)
from vr4wam.research.injection.teachers.vjepa21 import VJEPA21Teacher

_TINY = {
    "out_dim": 24,
    "embed_dim": 24,
    "num_layers": 12,
    "num_heads": 2,
    "mlp_ratio": 4.0,
    "input_size": 32,
    "patch_size": 16,
    "patch_t": 2,
    "pretrain_frames": 4,
    "compute_dtype": "float32",
    "cache_grid_size": (2, 4, 4),
    "cache_model_fingerprint": "tiny-vjepa21-target:v1",
}


def _tiny_encoder() -> VJEPA21VisionTransformer:
    return VJEPA21VisionTransformer(
        img_size=(_TINY["input_size"], _TINY["input_size"]),
        patch_size=_TINY["patch_size"],
        num_frames=_TINY["pretrain_frames"],
        tubelet_size=_TINY["patch_t"],
        embed_dim=_TINY["embed_dim"],
        depth=_TINY["num_layers"],
        num_heads=_TINY["num_heads"],
        mlp_ratio=_TINY["mlp_ratio"],
        n_output_distillation=4,
    )


def _teacher(**overrides) -> VJEPA21Teacher:
    return VJEPA21Teacher(**{**_TINY, **overrides})


def test_vjepa21_encoder_returns_final_normalized_video_tokens() -> None:
    encoder = _tiny_encoder().eval()
    clip = torch.randn(1, 3, 4, 32, 32)
    output = encoder(clip)
    assert output.shape == (1, 8, 24)
    assert torch.isfinite(output).all()

    with torch.no_grad():
        encoder.norms_block[-1].weight.zero_()
        encoder.norms_block[-1].bias.zero_()
    assert torch.equal(encoder(clip), torch.zeros_like(output))


def test_vjepa21_hierarchical_output_is_not_the_default_contract() -> None:
    encoder = _tiny_encoder().eval()
    clip = torch.randn(1, 3, 4, 32, 32)
    final = encoder(clip)
    hierarchical = encoder(clip, return_hierarchical=True)
    assert final.shape == (1, 8, 24)
    assert hierarchical.shape == (1, 8, 4 * 24)


def test_vjepa21_teacher_strictly_loads_provenance_wrapper(tmp_path: Path) -> None:
    state_dict = _tiny_encoder().state_dict()
    checkpoint = tmp_path / "vjepa21.pt"
    torch.save(
        {
            "format": "vjepa21_slim/v1",
            "source_key": "target_encoder",
            "model_name": "vjepa2_1_vit_giant_384",
            "state_dict": state_dict,
        },
        checkpoint,
    )
    teacher = _teacher(model_id=str(checkpoint))
    teacher.load()
    assert teacher.backbone is not None
    loaded = teacher.backbone.state_dict()
    assert all(torch.equal(loaded[key], value) for key, value in state_dict.items())


def test_vjepa21_teacher_refuses_old_or_unprovenanced_weights(tmp_path: Path) -> None:
    old = tmp_path / "old.pt"
    torch.save(
        {
            "format": "vjepa2_slim/v1",
            "source_key": "target_encoder",
            "state_dict": _tiny_encoder().state_dict(),
        },
        old,
    )
    with pytest.raises(ValueError, match="format tag"):
        _teacher(model_id=str(old)).load()

    bare = tmp_path / "bare.pt"
    torch.save(_tiny_encoder().state_dict(), bare)
    with pytest.raises(ValueError, match="Bare"):
        _teacher(model_id=str(bare)).load()


def test_vjepa21_state_cleanup_preserves_new_architecture_keys() -> None:
    cleaned = clean_vjepa21_target_encoder_state_dict(
        {
            "module.backbone.video_mod_embed": torch.zeros(1, 1, 4),
            "module.backbone.norms_block.3.weight": torch.ones(4),
            "module.backbone.patch_embed_img.proj.weight": torch.zeros(4, 3, 1, 2, 2),
        }
    )
    assert set(cleaned) == {
        "video_mod_embed",
        "norms_block.3.weight",
        "patch_embed_img.proj.weight",
    }


def test_vjepa21_default_fingerprint_pins_the_staged_artifact() -> None:
    teacher = VJEPA21Teacher()
    assert teacher.cache_model_fingerprint == (
        "vjepa2.1-vitg384-target-encoder:bytes=4053232079:crc64=16587699390991423270"
    )
