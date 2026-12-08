# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""V-JEPA-2 (Meta) frozen teacher ``Φ`` — the semantic family's video-SSL member.

Semantic-family video-SSL teacher alongside DINOv3 and SigLIP-2, and the
second **per-clip** teacher (after D4RT): V-JEPA-2 (`facebookresearch/vjepa2`, arXiv
2506.09985) is a video-masked-prediction SSL ViT — the family's "image vs video
pretraining" sub-structure contrast (proposal §3.1). Default checkpoint = **ViT-g/16
fpc64-256** (1408-d / 40 layers / 22 heads, 64-frame 256px pretrain): the encoder the
V-JEPA-2 paper's own robot line (V-JEPA 2-AC) builds on, and the strongest released
variant (picked by benchmark metrics, not by family-scale matching).

Integration notes (deltas vs the siblings):

1. **Per-clip, not per-frame** — reuses :class:`D4RTTeacher`'s per-clip machinery
   verbatim (camera split → one encoder pass per camera clip → trilinear
   ``(tp,hp,wp)->(f,h,w)`` resample → camera assembly → ``(f h w)`` flatten), and
   inherits its *deliberate* deviation from the 1+4k frame map (feed ALL ``T``
   frames, uniformly resample the temporal axis). Same tubelet_size=2 ⟹ same
   ``tp=(T-2)//2+1`` arithmetic (T=9 → 4 temporal tokens; the 9th frame falls off the
   stride-2 Conv3d exactly as it does for D4RT). The 33-frame arm is available via
   ``video_key='video_full'`` (+ ``data.train.emit_full_video=true``), mirroring
   ``repa_d4rt_33f``. Note the pretrain clip length is 64 frames, so a 9-frame clip is
   short-clip OOD for the teacher — same situation as D4RT (48-frame pretrain), where
   the 33f ablation showed no gain; RoPE positions are computed at runtime so any
   ``T >= 2`` is mechanically fine. The parent's ``temporal_context={"clip","causal"}``
   knob (future-frame audit) is inherited and COMPOSES: the causal path
   dispatches per-prefix through this class's ``_encoder_volume`` override, so
   ``causal`` gives past-only z_Φ targets for V-JEPA-2 too (pinned by a test).
2. **Vendored encoder** (MIT — unlike DINOv3's non-Apache license) in
   :mod:`._vjepa2_encoder`: V-JEPA-2 is NOT in the pinned ``transformers==4.49.0``
   (``VJEPA2Model`` needs >=4.53) and the upstream repo is a flat un-installable
   ``src.*`` package (the same reason D4RT was vendored). No new pip dep.
3. **Weights = the ``target_encoder``** (EMA) sub-dict of the released pretrain
   ``.pt`` — the key the official hub loads (NOT ``'encoder'``, the context encoder),
   with ``module.``/``backbone.`` prefixes stripped and the RoPE-unused ``pos_embed``
   dropped (:func:`clean_target_encoder_state_dict`). Load the **provenance-wrapped**
   slim subset (for V-JEPA 2.1: ``scripts/model/stage_vjepa21_target_encoder.sh``); bare tensor
   dicts are refused — they cannot prove they came from ``target_encoder`` and not ``encoder``.
4. **Post-LN for free**: the encoder applies its final LayerNorm before returning
   (kept in the vendored forward) — the correctly-normalized REPA target, same
   convention as HF ``last_hidden_state`` / D4RT ``final_norm`` (no VGGT-style fix
   needed).
5. **Preprocessing = ImageNet** mean/std on ``[0,1]`` pixels (the official
   ``VJEPA2VideoProcessor`` stats), native 256px input — the inherited
   ``_preprocess_frame`` handles ``[-1,1]→[0,1]``, the 224→256 square resize, and the
   normalization unchanged.
6. **fp32 default** (start fp32, watch the step time; ViT-g
   per-clip ≈ the D4RT-9f cost class, where fp32 was ~1.3× bf16). Switch a run to
   ``compute_dtype=bfloat16`` in the teacher config if the teacher is the bottleneck.
7. **Complete-clip cache**: the per-frame semantic grid cache is invalid, but the
   content-addressed D4RT cache boundary is reusable because both teachers consume
   the complete ordered post-dataset clip and emit the final ``(f,h,w)`` REPA target.
"""

from __future__ import annotations

import os
import re
from typing import Any, Sequence

import torch
from einops import rearrange

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.d4rt import D4RTTeacher
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

# V-JEPA-2 preprocessing = ImageNet-1k stats on [0,1] pixels (VJEPA2VideoProcessor).
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def vjepa2_clip_cache_signature(teacher) -> dict[str, object]:
    """Build the strict complete-clip cache signature for V-JEPA-2."""

    from vr4wam.research.injection.teachers.d4rt_clip_cache import (
        clip_target_cache_signature,
    )

    return clip_target_cache_signature(
        teacher,
        teacher_specific={
            "checkpoint_lineage": "ema_target_encoder",
            "pretrain_frames": teacher.pretrain_frames,
        },
    )


def _unpack_vjepa2_state_dict(payload: Any) -> dict:
    """Pull the (cleanable) encoder weights out of a staged V-JEPA-2 ``.pt``.

    Accepts exactly two forms:

    * the extraction script's **provenance-wrapped slim file**
      (``{"state_dict": …, "source_key": "target_encoder", …}`` — the recommended
      staging; the extraction script itself is not part of this release);
    * the **full released pretrain checkpoint** (weights under ``'target_encoder'``
      — the EMA encoder the official hub loads; ``'encoder'`` is the context
      encoder and is NOT the eval convention).

    A **bare tensor dict is refused**: the EMA
    ``target_encoder`` and the non-EMA ``encoder`` share IDENTICAL key names and
    shapes, so a bare dict extracted from the wrong key would load silently — the
    wrapper makes the wrong-key mistake structurally impossible.
    """
    if isinstance(payload, dict):
        te = payload.get("target_encoder")
        if isinstance(te, dict):
            return te
        inner = payload.get("state_dict")
        if isinstance(inner, dict):  # the extraction script's provenance wrapper
            src = payload.get("source_key")
            if src != "target_encoder":
                raise ValueError(
                    f"Staged V-JEPA-2 slim file declares source_key={src!r}, expected "
                    "'target_encoder' (the EMA encoder the official hub loads) — "
                    "re-extract the 'target_encoder' sub-dict with that wrapper."
                )
            return inner
        if payload and all(torch.is_tensor(v) for v in payload.values()):
            raise ValueError(
                "Bare tensor-dict checkpoints are refused for V-JEPA-2: the EMA "
                "'target_encoder' and the non-EMA 'encoder' have IDENTICAL key names/"
                "shapes, so a bare dict cannot prove which one it came from. "
                "Re-extract it with a provenance wrapper "
                "(wraps the weights with source_key='target_encoder'), or stage the "
                "full pretrain checkpoint."
            )
    raise ValueError(
        "Could not find V-JEPA-2 encoder weights in the checkpoint (expected the "
        "extraction script's wrapped slim file, or a full pretrain ckpt with a "
        "'target_encoder' sub-dict)."
    )


@register_teacher("vjepa2")
class VJEPA2Teacher(D4RTTeacher):
    """Frozen V-JEPA-2 video-ViT teacher producing per-latent spatiotemporal features.

    Subclasses :class:`D4RTTeacher` for its per-clip machinery (camera split /
    trilinear ``(tp,hp,wp)->(f,h,w)`` resample / camera assembly / ``_encode``) and
    overrides only the backbone: :meth:`load` builds the vendored V-JEPA-2 ViT and
    :meth:`_encoder_volume` runs one ``[B,3,T,H,W]`` clip through it (no aspect
    token — that is a D4RT-ism).

    Args:
        model_id: local path to the staged ``.pt`` (slim ``target_encoder`` subset,
            or the full pretrain ckpt of https://github.com/facebookresearch/vjepa2).
        out_dim / embed_dim: teacher feature width (ViT-g = 1408); must match.
        num_layers / num_heads / mlp_ratio: encoder dims (ViT-g: 40 / 22 / 48÷11).
            ``mlp_ratio`` defaults to the exact upstream double ``48/11`` — do NOT
            round-trip it through a config decimal (``int(1408*ratio)`` sits on the
            6144 boundary; a truncated decimal builds a 6143-wide MLP and the ckpt
            load fails).
        input_size: square side per frame (256 = the fpc64-256 pretrain resolution).
        patch_size / patch_t: Conv3d tubelet (16, 2).
        pretrain_frames: construction-time ``num_frames`` (64, the fpc64 pretrain);
            runtime clips may be any ``T >= patch_t`` (RoPE positions are runtime).
        video_key: ``'video'`` (9 subsampled frames, default) or ``'video_full'``
            (the 33-frame window; needs ``data.train.emit_full_video=true``).
        compute_dtype: ``float32`` default (watch the step
            time); ``bfloat16`` re-enables autocast around the backbone if too slow.
        image_mean / image_std: ImageNet stats (the V-JEPA-2 processor convention).
    """

    def __init__(
        self,
        model_id: str = "checkpoints/vjepa2_vitg_target_encoder.pt",
        out_dim: int = 1408,
        embed_dim: int = 1408,
        num_layers: int = 40,
        num_heads: int = 22,
        mlp_ratio: float = 48.0 / 11.0,
        input_size: int = 256,
        patch_size: int = 16,
        patch_t: int = 2,
        pretrain_frames: int = 64,
        video_key: str = "video",
        compute_dtype: str = "float32",
        cache_grid_size: Sequence[int] = (3, 7, 14),
        cache_model_fingerprint: str = (
            "vjepa2-vitg-target-encoder:bytes=4048850581:"
            "crc64=9555598450509022039"
        ),
        image_mean: Sequence[float] = _IMAGENET_MEAN,
        image_std: Sequence[float] = _IMAGENET_STD,
        **kwargs,
    ):
        target = str(kwargs.pop("target", "feature")).lower()
        if target != "feature":
            raise ValueError(
                f"VJEPA2Teacher only supports target='feature' (got {target!r}); "
                "V-JEPA-2 has no dense geometry decoder — the predict row uses the "
                "3D-family teachers."
            )
        super().__init__(
            model_id=model_id,
            target="feature",
            out_dim=int(out_dim),
            embed_dim=int(embed_dim),
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            mlp_ratio=float(mlp_ratio),
            input_size=int(input_size),
            patch_size=int(patch_size),
            patch_t=int(patch_t),
            use_aspect_ratio_token=False,  # a D4RT-ism; V-JEPA-2 has no aspect token
            video_key=video_key,
            compute_dtype=compute_dtype,
            cache_grid_size=cache_grid_size,
            cache_model_fingerprint=cache_model_fingerprint,
            image_mean=image_mean,
            image_std=image_std,
            **kwargs,
        )
        self.pretrain_frames = int(pretrain_frames)
        if self.pretrain_frames <= 1:
            raise ValueError(
                f"pretrain_frames must be > 1 (video encoder), got {pretrain_frames}."
            )

    def _clip_cache_signature(self) -> dict[str, object]:
        """Pin V-JEPA-specific state omitted from the legacy D4RT signature."""

        return vjepa2_clip_cache_signature(self)

    def _build_grid_cache(self):
        """Open a finalized complete-clip cache without loading the ViT-g backbone."""

        from vr4wam.research.injection.teachers.d4rt_clip_cache import (
            ClipTargetCache,
        )

        return ClipTargetCache(
            self.cache_dir,
            expected_signature=self._clip_cache_signature(),
            require_complete=True,
            require_source_coverage=True,
        )

    # ------------------------------------------------------------------ #
    # Lazy frozen-backbone loading (vendored V-JEPA-2 ViT)               #
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Build the vendored V-JEPA-2 ViT and load the ``target_encoder`` weights."""
        if self.backbone is not None:
            return

        from vr4wam.research.injection.teachers._vjepa2_encoder import (
            VJEPA2VisionTransformer,
            clean_target_encoder_state_dict,
        )

        vit = VJEPA2VisionTransformer(
            img_size=(self.input_size, self.input_size),
            patch_size=self.patch_size,
            num_frames=self.pretrain_frames,
            tubelet_size=self.patch_t,
            embed_dim=self.embed_dim,
            depth=self.num_layers,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
        )
        expected_bytes = re.search(
            r"(?:^|:)bytes=(\d+)(?::|$)", self.cache_model_fingerprint
        )
        if expected_bytes is not None and os.path.isfile(self.model_id):
            actual_bytes = os.path.getsize(self.model_id)
            if actual_bytes != int(expected_bytes.group(1)):
                raise RuntimeError(
                    f"V-JEPA-2 checkpoint size {actual_bytes} does not match the "
                    f"declared cache fingerprint bytes={expected_bytes.group(1)}. "
                    "Refusing to build a cache under false weight provenance."
                )
        try:
            payload = torch.load(self.model_id, map_location="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read the V-JEPA-2 checkpoint '{self.model_id}'. Recommended: "
                "the provenance-wrapped slim target_encoder subset (for V-JEPA 2.1: "
                "scripts/model/stage_vjepa21_target_encoder.sh) "
                "rather than the full pretrain checkpoint. Original error above."
            ) from exc
        # Provenance / format validation errors propagate RAW — their messages are the
        # actionable instruction (bare-dict refusal, wrong source_key, missing weights).
        sd = clean_target_encoder_state_dict(_unpack_vjepa2_state_dict(payload))
        missing, unexpected = vit.load_state_dict(sd, strict=False)

        if missing:
            raise RuntimeError(
                f"{len(missing)} V-JEPA-2 encoder keys missing after load_state_dict "
                f"(e.g. {missing[:3]}) — checkpoint/config mismatch (wrong embed_dim/"
                "num_layers/num_heads/patch, the 'encoder' (non-EMA) sub-dict, or not "
                "a V-JEPA-2 ckpt). Never run a silently random-initialized teacher."
            )
        if unexpected:
            logger.warning(
                "V-JEPA-2 ckpt '%s' carries %d unexpected keys (e.g. %s) — ignored.",
                self.model_id,
                len(unexpected),
                unexpected[:3],
            )

        vit.eval()
        vit.requires_grad_(False)
        vit = vit.to(device=self._effective_device(), dtype=self._effective_dtype())
        self.backbone = vit
        logger.info(
            "Loaded frozen V-JEPA-2 teacher '%s' (out_dim=%d, input_size=%d, "
            "patch=(%d,%d,%d), layers=%d, heads=%d, multicam=%s).",
            self.model_id,
            self.out_dim,
            self.input_size,
            self.patch_t,
            self.patch_size,
            self.patch_size,
            self.num_layers,
            self.num_heads,
            self.multicam,
        )

    # ------------------------------------------------------------------ #
    # Per-clip encoder feature extraction                                #
    # ------------------------------------------------------------------ #
    def _encoder_volume(self, cam_video: torch.Tensor) -> torch.Tensor:
        """One camera clip ``[B,3,T,H,Wc]`` -> encoder grid ``[B, embed_dim, tp, hp, wp]``.

        Feeds all ``T`` frames as one ``[B,3,T,256,256]`` clip (channel-first video —
        the V-JEPA-2 convention), no prefix/aspect tokens to strip, and reshapes the
        dense post-final-norm tokens to the spatiotemporal patch grid.
        """
        return self._backbone_volume(self._clip(cam_video))

    def _clip(self, cam_video: torch.Tensor) -> torch.Tensor:
        """Preprocessed channel-first clip ``[B, 3, T, in, in]`` on the teacher device/dtype."""
        t = int(cam_video.shape[2])
        if t < self.patch_t:
            raise ValueError(
                f"V-JEPA-2 needs T >= patch_t to form a temporal patch; got T={t}, "
                f"patch_t={self.patch_t}."
            )
        # Per-frame preprocess (resize to input_size^2, [-1,1]->[0,1], ImageNet norm);
        # stack on the TEMPORAL dim -> channel-first clip [B, 3, T, in, in].
        frames = [self._preprocess_frame(cam_video[:, :, k]) for k in range(t)]
        clip = torch.stack(frames, dim=2)
        return clip.to(device=self._effective_device(), dtype=self._effective_dtype())

    def _backbone_forward(self, clip: torch.Tensor) -> torch.Tensor:
        """The frozen encoder; the torch.compile'd copy when enabled, eager if it fails."""
        compiled = getattr(self, "_compiled_backbone", None)
        if compiled is not None:
            try:
                return compiled(clip)
            except Exception as exc:  # noqa: BLE001 - a compile failure must not stop training
                logger.warning("Compiled V-JEPA teacher failed (%s); running eager.", str(exc)[:200])
                self._compiled_backbone = None
        return self.backbone(clip)

    def _backbone_volume(self, clip: torch.Tensor) -> torch.Tensor:
        t = int(clip.shape[2])
        # fp32 (the default) keeps autocast OFF -> a clean fp32 forward. A bf16/fp16
        # compute_dtype override re-enables it here (Teacher.encode disables autocast
        # globally for the fp32-teacher design, so the override must opt back in).
        dt = self._effective_dtype()
        use_ac = clip.is_cuda and dt in (torch.bfloat16, torch.float16)
        with torch.autocast(device_type=clip.device.type, dtype=dt, enabled=use_ac):
            enc = self._backbone_forward(clip)  # [B, tp*hp*wp, embed_dim], post final-norm

        tp = (t - self.patch_t) // self.patch_t + 1
        hp = wp = self.input_size // self.patch_size
        expected = tp * hp * wp
        if enc.shape[1] != expected:
            raise ValueError(
                f"V-JEPA-2 encoder returned {enc.shape[1]} tokens but expected "
                f"{expected} (={tp}x{hp}x{wp}) for T={t} / input_size={self.input_size}."
            )
        if enc.shape[-1] != self.embed_dim:
            raise ValueError(
                f"V-JEPA-2 encoder token dim {enc.shape[-1]} != embed_dim {self.embed_dim}."
            )
        return rearrange(enc, "b (tp hp wp) d -> b d tp hp wp", tp=tp, hp=hp, wp=wp)
