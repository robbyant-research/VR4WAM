# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Frozen V-JEPA 2.1 ViT-g/16 teacher for matched vision-space studies."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import torch

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.d4rt_clip_cache import (
    clip_target_cache_signature,
)
from vr4wam.research.injection.teachers.vjepa2 import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    VJEPA2Teacher,
)
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


def _unpack_vjepa21_state_dict(payload: Any) -> dict:
    """Return only a provenance-proven V-JEPA 2.1 target encoder."""

    if isinstance(payload, dict):
        target = payload.get("target_encoder")
        if isinstance(target, dict):
            return target
        state_dict = payload.get("state_dict")
        if isinstance(state_dict, dict):
            if payload.get("format") != "vjepa21_slim/v1":
                raise ValueError(
                    "V-JEPA 2.1 slim checkpoint has an unsupported or missing format tag."
                )
            if payload.get("source_key") != "target_encoder":
                raise ValueError(
                    "V-JEPA 2.1 slim checkpoint must declare source_key='target_encoder'."
                )
            if payload.get("model_name") != "vjepa2_1_vit_giant_384":
                raise ValueError(
                    "V-JEPA 2.1 slim checkpoint model_name is not "
                    "'vjepa2_1_vit_giant_384'."
                )
            return state_dict
        if payload and all(torch.is_tensor(value) for value in payload.values()):
            raise ValueError(
                "Bare V-JEPA 2.1 tensor dictionaries are refused because they do not "
                "prove target_encoder lineage."
            )
    raise ValueError(
        "Expected a V-JEPA 2.1 full checkpoint with target_encoder or a "
        "vjepa21_slim/v1 artifact."
    )


@register_teacher("vjepa21")
class VJEPA21Teacher(VJEPA2Teacher):
    """V-JEPA 2.1 ViT-g/16 384 teacher with final normalized dense tokens."""

    def __init__(
        self,
        model_id: str = "checkpoints/vjepa21_vitg384_target_encoder.pt",
        out_dim: int = 1408,
        embed_dim: int = 1408,
        num_layers: int = 40,
        num_heads: int = 22,
        mlp_ratio: float = 48.0 / 11.0,
        input_size: int = 384,
        patch_size: int = 16,
        patch_t: int = 2,
        pretrain_frames: int = 64,
        video_key: str = "video",
        compute_dtype: str = "bfloat16",
        cache_grid_size: Sequence[int] = (3, 7, 14),
        cache_model_fingerprint: str = (
            "vjepa2.1-vitg384-target-encoder:bytes=4053232079:"
            "crc64=16587699390991423270"
        ),
        image_mean: Sequence[float] = _IMAGENET_MEAN,
        image_std: Sequence[float] = _IMAGENET_STD,
        **kwargs,
    ) -> None:
        super().__init__(
            model_id=model_id,
            out_dim=out_dim,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            input_size=input_size,
            patch_size=patch_size,
            patch_t=patch_t,
            pretrain_frames=pretrain_frames,
            video_key=video_key,
            compute_dtype=compute_dtype,
            cache_grid_size=cache_grid_size,
            cache_model_fingerprint=cache_model_fingerprint,
            image_mean=image_mean,
            image_std=image_std,
            **kwargs,
        )

    def _clip_cache_signature(self) -> dict[str, object]:
        return clip_target_cache_signature(
            self,
            teacher_specific={
                "model_family": "vjepa2.1",
                "official_model_name": "vjepa2_1_vit_giant_384",
                "checkpoint_lineage": "target_encoder",
                "feature_readout": "final_norms_block",
                "pretrain_frames": self.pretrain_frames,
            },
        )

    def load(self) -> None:
        """Build the vendored 2.1 encoder and strictly load official weights."""

        if self.backbone is not None:
            return
        from vr4wam.research.injection.teachers._vjepa21_encoder import (
            VJEPA21VisionTransformer,
            clean_vjepa21_target_encoder_state_dict,
        )

        encoder = VJEPA21VisionTransformer(
            img_size=(self.input_size, self.input_size),
            patch_size=self.patch_size,
            num_frames=self.pretrain_frames,
            tubelet_size=self.patch_t,
            embed_dim=self.embed_dim,
            depth=self.num_layers,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            n_output_distillation=4,
        )
        try:
            payload = torch.load(self.model_id, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read staged V-JEPA 2.1 checkpoint {self.model_id!r}."
            ) from exc
        state_dict = clean_vjepa21_target_encoder_state_dict(
            _unpack_vjepa21_state_dict(payload)
        )
        try:
            encoder.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "V-JEPA 2.1 target_encoder does not strictly match the official "
                "ViT-g/16 384 architecture."
            ) from exc

        encoder.eval().requires_grad_(False)
        encoder = encoder.to(
            device=self._effective_device(), dtype=self._effective_dtype()
        )
        self.backbone = encoder
        if os.environ.get("VR4WAM_TEACHER_COMPILE", "0") == "1" and torch.cuda.is_available():
            self._compiled_backbone = torch.compile(encoder, dynamic=False)
        logger.info(
            "Loaded frozen V-JEPA 2.1 ViT-g/16 teacher '%s' "
            "(out_dim=%d, input_size=%d, layers=%d).",
            self.model_id,
            self.out_dim,
            self.input_size,
            self.num_layers,
        )
