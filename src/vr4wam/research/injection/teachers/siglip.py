# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""SigLIP (/ SigLIP-2) frozen teacher ``Φ`` for the REPA / injection scaffold.

:class:`SiglipTeacher` is the second semantic-family teacher (after DINOv2). It
reuses **all** of :class:`~vr4wam.research.injection.teachers.dinov2.DINOv2Teacher`'s
backbone-agnostic geometry — the 1+4k VAE frame selection, the per-frame patch
grid → latent ``(f h w)`` resample/flatten, the ``whole``/``per_camera`` multicam
handling, and the ``[-1,1]→[0,1]→normalize`` preprocessing — and only swaps the
three things that actually differ between a SigLIP vision tower and a DINOv2 ViT:

1. **No CLS / register prefix.** SigLIP's vision transformer emits ``last_hidden_state``
   that is *already* just the patch tokens (pooling is a separate attention head),
   so we drop **0** prefix tokens, vs DINOv2's ``1 + num_register_tokens``.
2. **Normalization = mean/std 0.5** (SigLIP's processor maps ``[0,1] → [-1,1]``),
   vs DINOv2's ImageNet stats. Set via the inherited ``image_mean``/``image_std``
   buffers, so the inherited ``_preprocess_frame`` is reused unchanged.
3. **Fixed resolution.** SigLIP/SigLIP-2 fixed-variant position embeddings are
   **not** interpolated, so ``input_size`` MUST equal the checkpoint's native
   resolution (e.g. ``siglip2-large-patch16-256`` → 256). DINOv2 interpolates and
   is size-flexible; SigLIP is not, hence the explicit token-count check.

Like DINOv2, SigLIP/SigLIP-2 ship in the repo-pinned ``transformers==4.49.0`` and
are **not** gated, so loading needs **no dependency bump** (base env / Docker image
untouched). Weights load **lazily** on the first encode (never at import). The
backbone is the vision tower only (``SiglipModel.vision_model``), run with
``pixel_values`` alone — no text branch.

On a machine without internet access, pass a **locally staged path** for
``model_id`` (``config.json`` + ``model.safetensors`` + ``preprocessor_config.json``).
"""

from __future__ import annotations

from typing import Sequence

import torch
from einops import rearrange

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.dinov2 import DINOv2Teacher
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

# SigLIP normalization: the SigLIP image processor uses mean = std = 0.5, i.e.
# (x - 0.5) / 0.5 maps [0, 1] -> [-1, 1] (SigLIP's expected pixel range).
_SIGLIP_MEAN = (0.5, 0.5, 0.5)
_SIGLIP_STD = (0.5, 0.5, 0.5)


@register_teacher("siglip")
class SiglipTeacher(DINOv2Teacher):
    """Frozen SigLIP / SigLIP-2 vision teacher producing per-latent patch features.

    Subclasses :class:`DINOv2Teacher` to reuse its (backbone-agnostic) frame
    selection / patch-grid resample / multicam geometry; overrides only the
    backbone load and the per-frame patch-grid extraction (no CLS prefix).

    Args:
        model_id: HuggingFace id OR a local staged dir of a SigLIP / SigLIP-2
            checkpoint. Defaults to SigLIP-2 large. SigLIP is **not** gated; on an
            offline node pass a local path (a bare HF id triggers a hub download
            that fails without internet).
        out_dim: Vision hidden width ``d`` (validated against the backbone config on
            :meth:`load`). ``siglip2-large`` / ``siglip-large`` → 1024.
        input_size: Square side fed to the backbone. **Must equal the checkpoint's
            native resolution** (SigLIP position embeddings are not interpolated):
            ``...-patch16-256`` → 256, ``...-patch16-384`` → 384.
        patch_size: ViT patch size (SigLIP/-2 → 16).
        image_mean / image_std: pixel normalization (SigLIP → 0.5 / 0.5).
        Remaining kwargs (``multicam``, ``num_cameras``, ``camera_layout``,
        ``input_range``, ``device``, ``dtype``) are forwarded to
        :class:`DINOv2Teacher` unchanged.
    """

    def __init__(
        self,
        model_id: str = "google/siglip2-large-patch16-256",
        out_dim: int = 1024,
        input_size: int = 256,
        patch_size: int = 16,
        image_mean: Sequence[float] = _SIGLIP_MEAN,
        image_std: Sequence[float] = _SIGLIP_STD,
        **kwargs,
    ):
        super().__init__(
            model_id=model_id,
            out_dim=out_dim,
            input_size=input_size,
            patch_size=patch_size,
            image_mean=image_mean,
            image_std=image_std,
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    # Lazy frozen-backbone loading (vision tower only)                   #
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Lazily load and freeze the SigLIP **vision tower** (idempotent)."""
        if self.backbone is not None:
            return
        try:
            from transformers import AutoModel
        except Exception as exc:  # pragma: no cover - import-time env issue
            raise ImportError(
                "Could not import `transformers.AutoModel` to load SigLIP."
            ) from exc

        try:
            full = AutoModel.from_pretrained(self.model_id)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SigLIP backbone '{self.model_id}'. SigLIP/SigLIP-2 "
                "are NOT gated and ship in transformers==4.49.0, so this is almost "
                "always a missing-weights/offline issue: on a machine without internet "
                "access, a HuggingFace id triggers a hub download that fails. "
                "Stage the checkpoint (config.json + model.safetensors + "
                "preprocessor_config.json) to a local dir and pass that path as "
                "`model_id`. Original error above."
            ) from exc

        # Use the vision tower only (SiglipModel.vision_model); if a vision-only
        # model was loaded directly it has no `.vision_model`, so use it as-is.
        backbone = getattr(full, "vision_model", None)
        if backbone is None:
            backbone = full

        backbone.eval()
        backbone.requires_grad_(False)
        backbone = backbone.to(device=self._effective_device(), dtype=self._effective_dtype())
        self.backbone = backbone

        # Validate the teacher width against the vision config (hidden_size lives on
        # the vision config directly, or under `.vision_config` for the full model).
        cfg = getattr(backbone, "config", None)
        hidden_size = getattr(cfg, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(getattr(cfg, "vision_config", None), "hidden_size", None)
        selected_width = (
            int(hidden_size) * len(self.intermediate_layers)
            if hidden_size is not None and self.intermediate_layers
            else hidden_size
        )
        if selected_width is not None and int(selected_width) != int(self.out_dim):
            raise ValueError(
                f"SigLIP selected hidden width={selected_width} != configured out_dim="
                f"{self.out_dim}; set out_dim to hidden_size times the number of "
                "selected blocks."
            )
        num_hidden_layers = getattr(cfg, "num_hidden_layers", None)
        if (
            num_hidden_layers is not None
            and self.intermediate_layers
            and self.intermediate_layers[-1] >= int(num_hidden_layers)
        ):
            raise ValueError(
                "SigLIP intermediate layer index is outside the backbone: "
                f"layers={self.intermediate_layers}, depth={num_hidden_layers}."
            )
        # SigLIP has no CLS / register tokens — nothing to drop before the patch grid.
        self.num_register_tokens = 0
        logger.info(
            "Loaded frozen SigLIP teacher '%s' (out_dim=%d, input_size=%d, "
            "patch_size=%d, multicam=%s).",
            self.model_id,
            self.out_dim,
            self.input_size,
            self.patch_size,
            self.multicam,
        )

    # ------------------------------------------------------------------ #
    # Backbone-bound per-frame feature extraction (no CLS prefix)        #
    # ------------------------------------------------------------------ #
    def _backbone_patch_grid(self, frame: torch.Tensor) -> torch.Tensor:
        """Frozen SigLIP vision tower on one frame -> patch grid ``[B, d, ph, pw]``.

        Unlike DINOv2, SigLIP's ``last_hidden_state`` is already the patch tokens
        (no CLS / register prefix), so **no** prefix is dropped.
        """
        self._ensure_loaded()
        proc = self._preprocess_frame(frame)
        proc = proc.to(device=self._effective_device(), dtype=self._effective_dtype())

        if self.intermediate_layers:
            out = self.backbone(pixel_values=proc, output_hidden_states=True)
            hidden_states = getattr(out, "hidden_states", None)
            if hidden_states is None:
                raise TypeError(
                    "SigLIP intermediate-layer readout requires hidden_states output."
                )
            post_layernorm = getattr(self.backbone, "post_layernorm", None)
            if not callable(post_layernorm):
                raise TypeError(
                    "SigLIP intermediate-layer readout requires backbone.post_layernorm."
                )
            # hidden_states[0] is the patch embedding output, so block i is i + 1.
            selected = [
                post_layernorm(hidden_states[layer + 1])
                for layer in self.intermediate_layers
            ]
            hidden = torch.cat(selected, dim=-1)
        else:
            out = self.backbone(pixel_values=proc)
            hidden = getattr(out, "last_hidden_state", out)

        ph = pw = self.input_size // self.patch_size
        expected = ph * pw
        if hidden.shape[1] != expected:
            raise ValueError(
                f"SigLIP returned {hidden.shape[1]} tokens but expected {expected} "
                f"(={ph}x{pw}) for input_size={self.input_size} / patch_size={self.patch_size}. "
                "SigLIP has no CLS token, and fixed-resolution variants do NOT interpolate "
                "position embeddings — `input_size` must equal the checkpoint's native "
                "resolution (e.g. siglip2-large-patch16-256 -> input_size=256)."
            )
        if hidden.shape[-1] != self.out_dim:
            raise ValueError(
                f"SigLIP token dim {hidden.shape[-1]} != out_dim {self.out_dim}."
            )
        # [B, ph*pw, d] -> [B, d, ph, pw]
        return rearrange(hidden, "b (ph pw) d -> b d ph pw", ph=ph, pw=pw)
