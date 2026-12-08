# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""D4RT (OpenD4RT) 4D-recon frozen teacher ``Φ`` for the REPA / injection scaffold.

Third **3D-family** teacher (alongside VGGT-Omega) and the **first temporally-aware
teacher**: DINOv2 / SigLIP are per-frame, VGGT is per-frame multi-view, but D4RT
ingests the whole video **clip** in one pass — its tokens already encode temporal
(dynamic) context. D4RT (`github.com/Lijiaxin0111/Open-d4rt`, the OpenD4RT ckpt)
is a feed-forward 4D-reconstruction model: a
VideoMAE2-init **ViT-g video encoder** (hidden 1408 / 40 layers / Conv3d patch
``(2,16,16)`` / interleaved local-global attention / post-``final_norm``) produces a
"global scene representation" that a queryable decoder reads to output depth /
point-maps / camera / tracking.

Two **target modes** (which Φ-readout the consuming coupling needs):

* ``target="feature"`` — **REPA, default, IMPLEMENTED**. ``z_Φ`` = the frozen
  **encoder** tokens (post ``final_norm``, 1408-d), one dense ``(tp,hp,wp)``
  spatiotemporal grid per clip, trilinearly **resampled to the Wan latent
  ``(f,h,w)``** grid. ``out_dim = encoder hidden = 1408``. The encoder output is
  already post-LayerNorm (like the HF DINOv2/SigLIP ``last_hidden_state``), so —
  unlike VGGT — **no extra parameter-free LayerNorm** is applied.
* ``target="geometry"`` — **predict (X-WAM/GEM-4D row), POSITION RESERVED**. ``z_Φ``
  would be the **decoder/heads dense point-map** on the ``(f h w)`` grid (out_dim =
  geometry width). This needs the decoder/query/heads (NOT vendored) + the
  not-yet-built ``predict`` coupling. :meth:`load` / :meth:`_encode`
  raise a precise :class:`NotImplementedError` documenting the exact wiring so it is
  a drop-in later with zero re-architecture (see :meth:`_encode_geometry`).

Differences from the other teachers (integration notes):

1. **Per-clip, not per-frame.** Overrides DINOv2's per-frame ``_encode`` with a
   single clip pass + a 3D ``(tp,hp,wp)->(f,h,w)`` resample (vs DINOv2's per-frame
   2D resample). Reuses the inherited camera split / frame preprocessing.
   **Temporal alignment — deliberate deviation from the base 1+4k contract:** the
   per-frame teachers pick the VAE-bin RGB frame (``select_rgb_frame_indices``;
   1+4k) so each latent frame maps to one RGB frame. D4RT instead feeds the WHOLE
   clip (all ``T`` frames — a video model wants the dense temporal extent it was
   trained on) and **uniformly** trilinearly resamples the ``tp`` temporal patches
   to ``f``, which does NOT honor the 1+4k non-uniform map (frame-0-special, then
   stride-4). This is intentional (REPA is a soft target; dense-clip is closer to
   D4RT's training distribution), but it is an open design choice. **Consequence
   (future-frame audit):** with the whole-clip pass, even latent
   frame 0's target embeds FUTURE-frame information — train-only (the REPA head is
   dropped at inference; eval feeds the obs only, so no eval-time leak), but it
   makes D4RT with REPA "same-time alignment + implicit future prediction" on
   the action-readable frame-0 channel, unlike the per-frame teachers. The
   ``temporal_context`` knob (``"clip"`` default = this behavior; ``"causal"`` =
   per-latent-frame 1+4k-prefix passes, past-only targets) makes this an explicit
   clip-vs-causal ABLATION instead of a fixed choice.
2. **Input = ``[0,1]`` RGB, no ImageNet norm** (``infer_track_3d`` feeds ``rgb/255``)
   — so ``image_mean=0 / image_std=1`` and ``input_range='minus_one_one'`` maps the
   VR4WAM VAE ``[-1,1]`` to ``[0,1]`` (the aggregator/encoder normalize nothing
   further; mirrors VGGT).
3. **Not a transformers model.** The encoder is **vendored** (Apache-2.0) in
   :mod:`._d4rt_encoder` (no ``references/`` import, no new pip dep). Weights are a
   single ``.pt`` (the released 13.95 GB train-ckpt, or a pre-extracted
   ``encoder.*`` subset — recommended), loaded via ``load_state_dict`` (not HF).
4. **Clip-level cacheable.** D4RT cannot use the per-frame DINO/SigLIP cache because
   its features are temporally entangled. The optional D4RT cache instead hashes the
   complete ordered post-dataset clip and stores the final ``(f,h,w)`` target. The
   default remains online; ``cache_mode='read'`` is an explicit REPA-only path.
5. **fp32** (matches the DINOv2/SigLIP teachers — a clean fp32 ``z_Φ`` for the
   controlled Φ axis; the extracted weights are fp32, loaded as-is). ViT-g ≈ 1B
   params fp32 is heavier next to the 5B video expert — set ``compute_dtype=bfloat16``
   if a node OOMs (the encode path re-enables autocast for a bf16/fp16 backbone).

Weights: the OpenD4RT checkpoint (https://github.com/Lijiaxin0111/Open-d4rt, Hugging Face
``Lijiaxin0111/OpenD4RT``, 48CLIP_9Mix). The teacher loads the full ``opend4rt.ckpt`` or its
``encoder.*`` + ``aspect_ratio_proj.*`` subset (1.01B params, fp32, 4.06 GB).
"""

from __future__ import annotations

from typing import Any, List, Sequence

import os

import torch
import torch.nn.functional as F
from einops import rearrange

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.dinov2 import DINOv2Teacher
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


def _batched_blocks_enabled() -> bool:
    """VR4WAM_TEACHER_BATCHED_BLOCKS=1 (used for pretraining) batches
    the independent vae_block clips; every other run keeps the per-camera path bit for bit."""
    return os.environ.get("VR4WAM_TEACHER_BATCHED_BLOCKS", "0") == "1"

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_TARGETS = ("feature", "geometry")

# Temporal context fed to the encoder per latent frame (the future-information knob):
# ``"clip"``  (default) — one whole-clip pass; every latent frame's z_Φ sees the FULL
#             temporal extent incl. future frames (global attention entangles time).
#             Frame-0's target therefore embeds future info — train-only supervision
#             (the REPA head is dropped at inference; eval never sees future frames),
#             but the target is future-informed ("privileged distillation" flavor).
# ``"causal"`` — one pass per latent frame on its 1+4k RGB *prefix* (frames ≤ r_k),
#             causal readout = the last temporal patch. Keeps D4RT's PAST dynamics,
#             cuts future access; latent frame k's target depends only on frames ≤ r_k.
#             Ablation pair for "does D4RT's future context in the target matter?".
_TEMPORAL_CONTEXTS = ("clip", "causal")
_TEMPORAL_TARGET_MODES = (
    "whole_window",
    "vae_block",
    "causal_prefix_block",
    "global_interp_padded",
    "global_block_pool",
)
_GLOBAL_TEMPORAL_TARGET_MODES = frozenset({"global_interp_padded", "global_block_pool"})
_PAYLOAD_MODES = ("latent_grid", "last_patch")


def _unpack_state_dict(payload: Any) -> dict:
    """Pull the model-weights sub-dict out of a (possibly training) checkpoint.

    Mirrors OpenD4RT's ``_unwrap_state_dict``: the released ``opend4rt.ckpt`` is a
    training checkpoint (model + optimizer + epoch), so the weights live under one
    of these container keys; a pre-extracted ``encoder.*`` file is already a raw
    state dict.
    """
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "module", "network", "net"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
        if payload and all(torch.is_tensor(v) for v in payload.values()):
            return payload
    raise ValueError(
        "Could not find a model state_dict in the D4RT checkpoint "
        "(looked for keys state_dict/model/module/network/net, or a raw tensor dict)."
    )


def _maybe_strip_prefix(sd: dict, want_prefix: str = "encoder.") -> dict:
    """Strip a leading ``module.`` / ``model.`` wrapper if it hides ``encoder.*``."""
    if any(k.startswith(want_prefix) for k in sd):
        return sd
    for prefix in ("module.", "model."):
        if any(k.startswith(prefix + want_prefix) for k in sd):
            return {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
    return sd


@register_teacher("d4rt")
class D4RTTeacher(DINOv2Teacher):
    """Frozen D4RT video-encoder teacher producing per-latent spatiotemporal features.

    Args:
        model_id: local path to the D4RT ``.pt`` (the full ``opend4rt.ckpt`` or a
            pre-extracted ``encoder.*`` + ``aspect_ratio_proj.*`` subset of Hugging Face
            ``Lijiaxin0111/OpenD4RT``).
        target: ``"feature"`` (REPA, default) or ``"geometry"`` (predict, reserved).
        out_dim: teacher feature width. ``feature`` -> must equal ``embed_dim`` (1408);
            ``geometry`` -> must equal ``geometry_dim``. Validated at construct/load.
        embed_dim: encoder hidden width (ViT-g -> 1408).
        num_layers / num_heads / mlp_ratio: encoder transformer dims (40 / 16 /
            6144/1408). ``patch_size`` (16) + ``patch_t`` (2) are the Conv3d patch.
        input_size: square side fed per frame (D4RT trained at 256; multiple of
            ``patch_size``). ``max_tokens`` (6144) is the encoder token cap.
        attention_pattern: ``interleaved_local_framewise_and_global`` (the 1B config).
        use_aspect_ratio_token: append D4RT's aspect-ratio token (loaded from ckpt).
        payload_mode: ``"latent_grid"`` (default — the REPA (f,h,w) encode) or
            ``"last_patch"`` (input-coupling past-window payload: consume the
            [B,3,K,H,W] causal history, emit only the last temporal patch on a
            (1,h,w) grid; see :meth:`_encode_last_patch`).
        past_frames: declared K of the causal past window (``last_patch`` only;
            9 = the protocol window, 1 = the single-frame ablation arm). The data
            knob / eval buffer must supply exactly this many frames.
        temporal_context: ``"clip"`` (default — whole-clip pass, temporally entangled
            targets incl. future frames) or ``"causal"`` (per-latent-frame 1+4k-prefix
            passes, past-only targets; ``video_key='video'`` only). The
            clip-vs-causal teacher-target ablation.
        geometry_dim: point-map width for ``target='geometry'`` (e.g. 3 = xyz).
        compute_dtype: backbone dtype (``float32``, matching DINOv2/SigLIP; ``bfloat16`` if OOM).
        image_mean / image_std / input_range / multicam / num_cameras /
            camera_layout: forwarded to :class:`DINOv2Teacher` (kept at 0 / 1 /
            ``minus_one_one`` so frames reach the encoder in ``[0,1]``).
    """

    def __init__(
        self,
        model_id: str = "checkpoints/d4rt_encoder_48clip.pt",
        target: str = "feature",
        out_dim: int = 1408,
        embed_dim: int = 1408,
        num_layers: int = 40,
        num_heads: int = 16,
        mlp_ratio: float = 6144.0 / 1408.0,
        input_size: int = 256,
        patch_size: int = 16,
        patch_t: int = 2,
        max_tokens: int = 6144,
        attention_pattern: str = "interleaved_local_framewise_and_global",
        use_aspect_ratio_token: bool = True,
        video_key: str = "video",
        temporal_context: str = "clip",
        payload_mode: str = "latent_grid",
        past_frames: int = 9,
        past_stride_steps: int = 5,
        geometry_dim: int = 3,
        compute_dtype: str = "bfloat16",
        cache_grid_size: Sequence[int] = (3, 7, 14),
        cache_model_fingerprint: str = (
            "d4rt-48clip9mix-encoder:bytes=4056799447:crc64=17534256168419655908"
        ),
        image_mean: Sequence[float] = (0.0, 0.0, 0.0),
        image_std: Sequence[float] = (1.0, 1.0, 1.0),
        temporal_target_mode: str = "whole_window",
        swap_future_blocks: bool = False,
        current_repeat_frames: int | None = None,
        **kwargs,
    ):
        target = str(target).lower()
        if target not in _TARGETS:
            raise ValueError(f"`target` must be one of {_TARGETS}, got {target!r}.")
        if compute_dtype not in _DTYPES:
            raise ValueError(
                f"compute_dtype must be one of {sorted(_DTYPES)}, got {compute_dtype!r}."
            )
        # Resolve the declared width per target and validate it.
        expected_out = int(embed_dim) if target == "feature" else int(geometry_dim)
        if int(out_dim) != expected_out:
            raise ValueError(
                f"out_dim={out_dim} != {expected_out} for target={target!r} "
                f"({'embed_dim' if target == 'feature' else 'geometry_dim'})."
            )
        kwargs.pop("dtype", None)  # compute_dtype owns the backbone dtype
        super().__init__(
            model_id=model_id,
            out_dim=int(out_dim),
            input_size=int(input_size),
            patch_size=int(patch_size),
            image_mean=image_mean,
            image_std=image_std,
            dtype=_DTYPES[compute_dtype],
            **kwargs,
        )
        self.target = target
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.patch_t = int(patch_t)
        if self.patch_t < 1:
            raise ValueError(
                f"patch_t must be >= 1 (the temporal Conv3d patch), got {patch_t}."
            )
        self.max_tokens = int(max_tokens)
        self.attention_pattern = str(attention_pattern)
        self.use_aspect_ratio_token = bool(use_aspect_ratio_token)
        # Which sample key holds the input clip. 'video' = the 9 subsampled video frames
        # (default); 'video_full' = the full 33-frame window (needs data.train.emit_full_video
        # = true). The 9-vs-33 input length is a D4RT teacher ablation (D4RT trained on long
        # clips, so 9 frames is far OOD); output still resamples to the f latent frames.
        self.video_key = str(video_key)
        temporal_context = str(temporal_context).lower()
        if temporal_context not in _TEMPORAL_CONTEXTS:
            raise ValueError(
                f"`temporal_context` must be one of {_TEMPORAL_CONTEXTS}, got {temporal_context!r}."
            )
        if temporal_context == "causal" and self.video_key != "video":
            # The causal prefixes end at select_rgb_frame_indices(f) — indices on the
            # 9-frame *subsampled* timeline. For video_full they would need rescaling
            # by the subsample stride s = (T_full-1)/(T_video-1) (e.g. [0,1,5] -> [0,4,20]
            # at 33f) — not wired; keep the knob orthogonal to the 33f ablation.
            raise ValueError(
                "temporal_context='causal' supports video_key='video' only; for "
                "'video_full' the 1+4k prefix ends must be rescaled by the subsample "
                "stride first (not implemented)."
            )
        self.temporal_context = temporal_context
        temporal_target_mode = str(temporal_target_mode).lower()
        if temporal_target_mode not in _TEMPORAL_TARGET_MODES:
            raise ValueError(
                f"`temporal_target_mode` must be one of {_TEMPORAL_TARGET_MODES}, "
                f"got {temporal_target_mode!r}."
            )
        if temporal_target_mode != "whole_window" and temporal_context != "clip":
            raise ValueError(
                "Non-legacy temporal targets cannot be combined with the legacy "
                "temporal_context='causal' path."
            )
        if temporal_target_mode != "whole_window" and self.video_key not in {
            "video",
            "teacher_video_native",
        }:
            raise ValueError(
                "Non-legacy temporal targets require video_key='video' or "
                "'teacher_video_native' so RGB indices match the Wan 1+4k VAE "
                "contract."
            )
        self.temporal_target_mode = temporal_target_mode
        self.swap_future_blocks = bool(swap_future_blocks)
        self.current_repeat_frames = (
            self.patch_t
            if current_repeat_frames is None
            else int(current_repeat_frames)
        )
        if self.current_repeat_frames < self.patch_t:
            raise ValueError(
                "current_repeat_frames must be at least patch_t; got "
                f"{self.current_repeat_frames} < {self.patch_t}."
            )
        if self.current_repeat_frames % self.patch_t:
            raise ValueError(
                "current_repeat_frames must be divisible by patch_t; got "
                f"{self.current_repeat_frames} and {self.patch_t}."
            )
        payload_mode = str(payload_mode).lower()
        if payload_mode not in _PAYLOAD_MODES:
            hint = (
                " ('all_patches' is a demoted ablation, not implemented)"
                if payload_mode == "all_patches"
                else ""
            )
            raise ValueError(
                f"`payload_mode` must be one of {_PAYLOAD_MODES}, got {payload_mode!r}.{hint}"
            )
        if payload_mode == "last_patch":
            if target != "feature":
                raise ValueError(
                    "payload_mode='last_patch' supports target='feature' only."
                )
            if self.video_key != "video":
                raise ValueError(
                    "payload_mode='last_patch' consumes the past window the payload builder "
                    "passes under 'video'; a custom video_key does not apply — drop it."
                )
        self.payload_mode = payload_mode
        if temporal_target_mode != "whole_window" and payload_mode != "latent_grid":
            raise ValueError(
                "Non-legacy temporal targets support payload_mode='latent_grid' only."
            )
        if self.swap_future_blocks and temporal_target_mode != "vae_block":
            raise ValueError(
                "swap_future_blocks is defined only for temporal_target_mode='vae_block'."
            )
        self.past_frames = int(past_frames)
        if self.past_frames < 1:
            raise ValueError(
                f"past_frames must be >= 1 (K=1 is the single-frame ablation arm), got {past_frames}."
            )
        self.past_stride_steps = int(past_stride_steps)
        if self.past_stride_steps < 1:
            raise ValueError(
                f"past_stride_steps must be >= 1, got {past_stride_steps}."
            )
        self.geometry_dim = int(geometry_dim)
        self.compute_dtype = str(compute_dtype)
        self.cache_grid_size = tuple(int(x) for x in cache_grid_size)
        self.cache_model_fingerprint = str(cache_model_fingerprint)
        if len(self.cache_grid_size) != 3 or any(x <= 0 for x in self.cache_grid_size):
            raise ValueError(
                "cache_grid_size must be three positive integers (f,h,w), got "
                f"{self.cache_grid_size}."
            )
        if self.cache_mode == "read":
            if self.target != "feature" or self.payload_mode != "latent_grid":
                raise ValueError(
                    "D4RT clip cache-read supports only target='feature' with "
                    "payload_mode='latent_grid' (REPA)."
                )
            if self.cache_allow_missing_teacher_specific:
                raise ValueError(
                    "D4RT clip cache uses a complete strict signature; "
                    "cache_allow_missing_teacher_specific must stay false."
                )
            if self.temporal_target_mode != "whole_window" or self.swap_future_blocks:
                raise ValueError(
                    "Non-legacy or swapped D4RT targets are online-only; the "
                    "existing clip cache stores whole-window targets."
                )
        self.num_register_tokens = (
            0  # conv3d patch embed -> no CLS/register prefix tokens
        )

    @property
    def wants_past_window(self) -> bool:
        """True when the input-coupling payload consumes the causal past window.

        Read by ``Injection.build_fusion_payload`` / ``build_expert_tokens`` (feed
        ``sample['past_video']`` instead of the current frame) and by the eval side
        (size the rolling observation buffer to ``past_frames``).
        """
        return self.payload_mode == "last_patch"

    # ------------------------------------------------------------------ #
    # Lazy frozen-backbone loading (vendored encoder only)               #
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Lazily build the vendored D4RT encoder bundle and load the ckpt subset."""
        if self.backbone is not None:
            return
        if self.target == "geometry":
            raise NotImplementedError(self._geometry_recipe())

        from vr4wam.research.injection.teachers._d4rt_encoder import D4RTEncoderBundle

        bundle = D4RTEncoderBundle(
            in_channels=3,
            hidden_dim=self.embed_dim,
            patch_size_t_h_w=(self.patch_t, self.patch_size, self.patch_size),
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            max_tokens=self.max_tokens,
            attention_pattern=self.attention_pattern,
            use_aspect_ratio_token=self.use_aspect_ratio_token,
        )
        try:
            payload = torch.load(self.model_id, map_location="cpu")
            sd = _maybe_strip_prefix(_unpack_state_dict(payload))
            missing, _unexpected = bundle.load_state_dict(sd, strict=False)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to build/load the D4RT encoder from '{self.model_id}'. Recommended: pre-extract the `encoder.*` (+ "
                "`aspect_ratio_proj.*`) subset from the 13.95 GB opend4rt.ckpt into a "
                "small file rather than staging the full training checkpoint. Original "
                "error above."
            ) from exc

        enc_missing = [k for k in missing if k.startswith("encoder.")]
        if enc_missing:
            raise RuntimeError(
                f"{len(enc_missing)} encoder keys missing after load_state_dict "
                f"(e.g. {enc_missing[:3]}) — checkpoint/config mismatch (wrong "
                "embed_dim/num_layers/patch, or not a D4RT ckpt)."
            )
        if self.use_aspect_ratio_token and any(
            k.startswith("aspect_ratio_proj.") for k in missing
        ):
            # The checkpoint lacks the aspect projector -> disable the token rather
            # than run a randomly-initialized head (which would corrupt z_Φ).
            logger.warning(
                "D4RT checkpoint '%s' has no aspect_ratio_proj.* — disabling the "
                "aspect-ratio token (was use_aspect_ratio_token=True).",
                self.model_id,
            )
            bundle.aspect_ratio_proj = None
            bundle.use_aspect_ratio_token = False
            self.use_aspect_ratio_token = False
        if int(self.embed_dim) != int(self.out_dim):
            raise ValueError(
                f"D4RT embed_dim={self.embed_dim} != out_dim={self.out_dim} for the "
                "feature target; set out_dim to the encoder hidden width."
            )

        bundle.eval()
        bundle.requires_grad_(False)
        bundle = bundle.to(
            device=self._effective_device(), dtype=self._effective_dtype()
        )
        self.backbone = bundle
        logger.info(
            "Loaded frozen D4RT teacher '%s' (target=feature, out_dim=%d, input_size=%d, "
            "patch=(%d,%d,%d), layers=%d, aspect_token=%s, multicam=%s).",
            self.model_id,
            self.out_dim,
            self.input_size,
            self.patch_t,
            self.patch_size,
            self.patch_size,
            self.num_layers,
            self.use_aspect_ratio_token,
            self.multicam,
        )

    # ------------------------------------------------------------------ #
    # Per-clip encoder feature extraction (the feature / REPA path)      #
    # ------------------------------------------------------------------ #
    def _build_grid_cache(self):
        """Open the finalized clip-target cache and validate its full contract."""

        from vr4wam.research.injection.teachers.d4rt_clip_cache import (
            D4RTClipCache,
            d4rt_clip_cache_signature,
        )

        return D4RTClipCache(
            self.cache_dir,
            expected_signature=d4rt_clip_cache_signature(self),
            require_complete=True,
            require_source_coverage=True,
        )

    def _split_video_cameras(self, video: torch.Tensor) -> List[torch.Tensor]:
        """Return independent ``[B,3,T,H,W]`` clips from mosaic or native RGB."""
        if video.ndim == 6:
            # RoboTwin's native-source path preserves decoded uint8 pixels as
            # [B,N,3,T,H,W]. Reuse DINO's validated pixel-range conversion, but
            # retain the complete policy timeline (T=9 for H65) rather than
            # requiring T to equal the smaller Wan latent-frame count.
            explicit = self._explicit_camera_video(video, int(video.shape[3]))
            return [explicit[:, camera] for camera in range(self.num_cameras)]
        if video.ndim != 5 or int(video.shape[1]) != 3:
            raise ValueError(
                "Per-clip teacher video must be [B,3,T,H,W] or "
                f"[B,N,3,T,H,W], got {tuple(video.shape)}."
            )
        if self.multicam == "whole":
            return [video]
        n = self.num_cameras
        if self.camera_layout == "horizontal":
            w = int(video.shape[-1])
            if w % n != 0:
                raise ValueError(f"video width {w} not divisible by num_cameras {n}.")
            wc = w // n
            return [video[..., i * wc : (i + 1) * wc] for i in range(n)]
        if self.camera_layout == "vertical":
            h = int(video.shape[-2])
            if h % n != 0:
                raise ValueError(f"video height {h} not divisible by num_cameras {n}.")
            hc = h // n
            return [video[..., i * hc : (i + 1) * hc, :] for i in range(n)]
        if self.camera_layout == "robotwin":
            cameras_by_time = [
                self._split_cameras(video[:, :, time_index])
                for time_index in range(int(video.shape[2]))
            ]
            return [
                torch.stack(
                    [cameras[camera_index] for cameras in cameras_by_time],
                    dim=2,
                )
                for camera_index in range(n)
            ]
        raise NotImplementedError(
            f"per_camera split for camera_layout={self.camera_layout!r} not implemented."
        )

    def _encoder_volume(self, cam_video: torch.Tensor) -> torch.Tensor:
        """One camera clip ``[B,3,T,H,Wc]`` -> encoder grid ``[B, embed_dim, tp, hp, wp]``.

        Feeds **all ``T`` frames** as one clip (D4RT is a video model — it wants the
        temporal extent), strips the trailing aspect token, and reshapes the dense
        video tokens to the spatiotemporal patch grid (post ``final_norm``).
        """
        t = int(cam_video.shape[2])
        if t < self.patch_t:
            raise ValueError(
                f"D4RT needs T >= patch_t to form a temporal patch; got T={t}, patch_t={self.patch_t}. "
                "sample['video'] must supply at least patch_t frames (else the Conv3d fails with a "
                "low-level kernel error and tp <= 0)."
            )
        # Per-frame preprocess (resize to input_size^2, map range -> [0,1]); stack -> clip.
        frames = [
            self._preprocess_frame(cam_video[:, :, k]) for k in range(t)
        ]  # each [B,3,in,in], [0,1]
        clip = torch.stack(frames, dim=1)  # [B, T, 3, in, in]
        clip = clip.to(device=self._effective_device(), dtype=self._effective_dtype())
        # Native aspect (W/H of the camera crop, pre-resize) -> D4RT's aspect token.
        aspect = torch.full(
            (int(cam_video.shape[0]), 1),
            float(cam_video.shape[-1]) / float(max(1, int(cam_video.shape[-2]))),
            device=clip.device,
            dtype=clip.dtype,
        )
        # fp32 (the default) keeps autocast OFF -> a clean fp32 forward. A bf16/fp16
        # compute_dtype override re-enables it here (Teacher.encode disables autocast
        # globally for the fp32-teacher design, so the override must opt back in).
        dt = self._effective_dtype()
        use_ac = clip.is_cuda and dt in (torch.bfloat16, torch.float16)
        with torch.autocast(device_type=clip.device.type, dtype=dt, enabled=use_ac):
            enc = self.backbone.encode_video(clip, aspect)  # [B, N(+aspect), embed_dim]

        tp = (t - self.patch_t) // self.patch_t + 1
        hp = wp = self.input_size // self.patch_size
        n_aspect = 1 if self.use_aspect_ratio_token else 0
        expected = tp * hp * wp + n_aspect
        if enc.shape[1] != expected:
            raise ValueError(
                f"D4RT encoder returned {enc.shape[1]} tokens but expected {expected} "
                f"(={tp}x{hp}x{wp}{' +1 aspect' if n_aspect else ''}) for T={t} / "
                f"input_size={self.input_size}. A mismatch usually means the token cap "
                f"({self.max_tokens}) pooled the spatial grid — feed fewer frames / lower "
                "resolution, or raise max_tokens (the pooled-grid regime is unsupported)."
            )
        if enc.shape[-1] != self.embed_dim:
            raise ValueError(
                f"D4RT encoder token dim {enc.shape[-1]} != embed_dim {self.embed_dim}."
            )
        vid = enc[:, : tp * hp * wp, :]  # drop the trailing aspect token(s)
        return rearrange(vid, "b (tp hp wp) d -> b d tp hp wp", tp=tp, hp=hp, wp=wp)

    def _causal_encoder_volume(self, cam_video: torch.Tensor, f: int) -> torch.Tensor:
        """One camera clip ``[B,3,T,H,Wc]`` -> causal grid ``[B, embed_dim, f, hp, wp]``.

        The ``temporal_context="causal"`` path: for each latent frame ``k`` (RGB index
        ``r_k`` per the 1+4k map), encode only the **prefix** ``frames[0..r_k]`` and
        take the LAST temporal patch — so frame ``k``'s features depend on frames
        ``<= r_k`` only (D4RT's past dynamics kept, future access cut). Prefixes
        shorter than the temporal patch (or off its stride) are LEFT-padded by
        repeating frame 0 — still past-only content, and it keeps the *trailing*
        (current) frame inside the last patch instead of the Conv3d dropping it.

        Cost: ``f`` encoder passes per camera (prefixes are shorter than the clip, so
        total compute ≈ the one whole-clip pass; wall-clock ~f smaller batches).
        Note the early frames get genuinely short temporal context (frame 0 sees a
        static 2-frame clip) — inherent to causality at the window start, and part of
        what the clip-vs-causal ablation measures.
        """
        t = int(cam_video.shape[2])
        idx = [int(i) for i in self.select_rgb_frame_indices(int(f))]
        if idx[-1] >= t:
            raise ValueError(
                f"temporal_context='causal' needs the clip to cover the 1+4k map: "
                f"latent frame {f - 1} maps to RGB index {idx[-1]} but the clip has T={t}."
            )
        slices = []
        for r in idx:
            prefix = cam_video[:, :, : r + 1]
            tpre = int(prefix.shape[2])
            # Left-pad (repeat frame 0) up to a multiple of patch_t, min patch_t.
            t_pad = max(
                self.patch_t, ((tpre + self.patch_t - 1) // self.patch_t) * self.patch_t
            )
            if t_pad != tpre:
                pad = prefix[:, :, :1].expand(-1, -1, t_pad - tpre, -1, -1)
                prefix = torch.cat([pad, prefix], dim=2)
            vol = self._encoder_volume(prefix)  # [B, d, tp', hp, wp]
            slices.append(vol[:, :, -1:])  # causal readout: last patch contains frame r
        return torch.cat(slices, dim=2)  # [B, d, f, hp, wp]

    @staticmethod
    def _vae_rgb_blocks(num_latent_frames: int) -> List[List[int]]:
        """Return ``I0`` and the four-frame RGB blocks behind each future latent."""
        f = int(num_latent_frames)
        if f <= 0:
            raise ValueError(f"num_latent_frames must be positive, got {f}.")
        return [[0]] + [
            list(range(1 + 4 * (latent_index - 1), 1 + 4 * latent_index))
            for latent_index in range(1, f)
        ]

    def target_rgb_groups(self, num_latent_frames: int) -> List[List[int]]:
        """RGB dependencies for padding-aware target masking."""
        if self.temporal_target_mode == "whole_window":
            # Preserve the original whole-window mode's anchor-based padding
            # mask, so its earlier results stay reproducible. New block-aligned modes
            # below use their exact dependencies; a corrected whole-window mask
            # must be introduced as an explicitly named mode.
            return super().target_rgb_groups(num_latent_frames)
        if self.temporal_target_mode in _GLOBAL_TEMPORAL_TARGET_MODES:
            groups = self._vae_rgb_blocks(num_latent_frames)
            all_frames = list(range(groups[-1][-1] + 1))
            # A single full-clip Transformer pass gives every temporal readout
            # access to the complete clip, even when its native tubelet is later
            # assigned to one exact Wan VAE block.
            return [all_frames[:] for _ in groups]
        groups = self._vae_rgb_blocks(num_latent_frames)
        if self.temporal_target_mode == "causal_prefix_block":
            groups = [list(range(group[-1] + 1)) for group in groups]
        if self.swap_future_blocks:
            if len(groups) != 3:
                raise ValueError(
                    "swap_future_blocks requires the standard three-latent target."
                )
            groups = [groups[0], groups[2], groups[1]]
        return groups

    def _batched_block_volumes(self, cameras, f: int) -> list[torch.Tensor]:
        """``_block_encoder_volume(..., causal_prefix=False)`` for every camera in ONE encoder call.

        Each Wan VAE block is encoded as an independent clip, so the current block and the
        future blocks of all cameras can share a batch: same per-clip math, one large call
        instead of cameras x blocks small ones (pretraining throughput).
        Falls back to the per-camera path when the blocks differ in length.
        """
        groups = self._vae_rgb_blocks(f)
        clips = []
        for cam_video in cameras:
            max_index = max(index for group in groups for index in group)
            if max_index >= int(cam_video.shape[2]):
                raise ValueError(
                    f"temporal_target_mode={self.temporal_target_mode!r} needs RGB "
                    f"index {max_index}, but the clip has T={cam_video.shape[2]}."
                )
            current = cam_video[:, :, :1].expand(-1, -1, self.current_repeat_frames, -1, -1)
            blocks = [current] + [cam_video[:, :, g[0]:g[-1] + 1] for g in groups[1:]]
            clips.extend(self._clip(block) for block in blocks)
        if len({tuple(clip.shape) for clip in clips}) != 1:
            return [self._block_encoder_volume(cv, f, causal_prefix=False) for cv in cameras]
        batch = int(clips[0].shape[0])
        volume = self._backbone_volume(torch.cat(clips, dim=0)).mean(dim=2, keepdim=True)
        parts = volume.split(batch, dim=0)
        per_camera = len(groups)
        result = []
        for index in range(len(cameras)):
            joined = torch.cat(parts[index * per_camera:(index + 1) * per_camera], dim=2)
            if self.swap_future_blocks:
                if f != 3:
                    raise ValueError("swap_future_blocks currently defines the standard three-latent control only")
                joined = joined[:, :, [0, 2, 1]]
            result.append(joined)
        return result

    def _block_encoder_volume(
        self, cam_video: torch.Tensor, f: int, *, causal_prefix: bool
    ) -> torch.Tensor:
        """Build one target slice per Wan VAE temporal block."""
        if 4 % self.patch_t != 0:
            raise ValueError(
                "VAE-block targets require patch_t to divide the four-frame Wan "
                f"block; got patch_t={self.patch_t}."
            )
        groups = self._vae_rgb_blocks(f)
        max_index = max(index for group in groups for index in group)
        if max_index >= int(cam_video.shape[2]):
            raise ValueError(
                f"temporal_target_mode={self.temporal_target_mode!r} needs RGB "
                f"index {max_index}, but the clip has T={cam_video.shape[2]}."
            )

        current = cam_video[:, :, :1].expand(
            -1, -1, self.current_repeat_frames, -1, -1
        )
        slices = [self._encoder_volume(current).mean(dim=2, keepdim=True)]
        for group in groups[1:]:
            start, end = group[0], group[-1] + 1
            if not causal_prefix:
                volume = self._encoder_volume(cam_video[:, :, start:end])
                slices.append(volume.mean(dim=2, keepdim=True))
                continue

            prefix = cam_video[:, :, :end]
            prefix_length = int(prefix.shape[2])
            padded_length = max(
                self.patch_t,
                ((prefix_length + self.patch_t - 1) // self.patch_t) * self.patch_t,
            )
            pad_count = padded_length - prefix_length
            if pad_count:
                pad = prefix[:, :, :1].expand(-1, -1, pad_count, -1, -1)
                prefix = torch.cat([pad, prefix], dim=2)
            padded_start, padded_end = pad_count + start, pad_count + end
            if padded_start % self.patch_t != 0 or padded_end % self.patch_t != 0:
                raise RuntimeError(
                    "Left padding did not align the Wan RGB block to D4RT tubelets."
                )
            volume = self._encoder_volume(prefix)
            patch_start = padded_start // self.patch_t
            patch_end = padded_end // self.patch_t
            slices.append(volume[:, :, patch_start:patch_end].mean(dim=2, keepdim=True))

        result = torch.cat(slices, dim=2)
        if self.swap_future_blocks:
            if f != 3:
                raise ValueError(
                    "swap_future_blocks currently defines the standard three-latent "
                    f"control only; got f={f}."
                )
            result = result[:, :, [0, 2, 1]]
        return result

    def _global_padded_encoder_volume(
        self, cam_video: torch.Tensor, f: int
    ) -> torch.Tensor:
        """Encode one globally contextualized clip on Wan-aligned tubelet boundaries."""
        if 4 % self.patch_t != 0:
            raise ValueError(
                "Global Wan-aligned targets require patch_t to divide the four-frame "
                f"Wan block; got patch_t={self.patch_t}."
            )
        groups = self._vae_rgb_blocks(f)
        expected_frames = groups[-1][-1] + 1
        if int(cam_video.shape[2]) != expected_frames:
            raise ValueError(
                f"temporal_target_mode={self.temporal_target_mode!r} requires exactly "
                f"{expected_frames} RGB frames for f={f}, but got T={cam_video.shape[2]}."
            )

        # Make the first native tubelet a static current-observation token. The
        # remaining tubelets then partition I1:I4, I5:I8, ... without crossing a
        # Wan VAE boundary. For patch_t=2 this is [I0,I0,I1,...,I8].
        pad_count = self.patch_t - 1
        if pad_count:
            current_pad = cam_video[:, :, :1].expand(-1, -1, pad_count, -1, -1)
            encoder_input = torch.cat([current_pad, cam_video], dim=2)
        else:
            encoder_input = cam_video

        volume = self._encoder_volume(encoder_input)
        tubelets_per_future = 4 // self.patch_t
        expected_tubelets = 1 + (int(f) - 1) * tubelets_per_future
        if int(volume.shape[2]) != expected_tubelets:
            raise RuntimeError(
                "The globally padded D4RT clip returned the wrong temporal grid: "
                f"expected {expected_tubelets}, got {volume.shape[2]}."
            )
        return volume

    def _global_block_pool_encoder_volume(
        self, cam_video: torch.Tensor, f: int
    ) -> torch.Tensor:
        """Pool globally contextualized native tubelets into exact Wan VAE blocks."""
        volume = self._global_padded_encoder_volume(cam_video, f)
        tubelets_per_future = 4 // self.patch_t
        slices = [volume[:, :, :1]]
        for latent_index in range(1, int(f)):
            start = 1 + (latent_index - 1) * tubelets_per_future
            end = start + tubelets_per_future
            slices.append(volume[:, :, start:end].mean(dim=2, keepdim=True))
        return torch.cat(slices, dim=2)

    def _volume_to_tokens(
        self,
        cam_volumes: Sequence[torch.Tensor],
        f: int,
        h: int,
        w: int,
        *,
        resample_temporal: bool = True,
    ) -> torch.Tensor:
        """Resample per-camera ``[B,d,tp,hp,wp]`` volumes to ``(f,h,w)`` and flatten ``(f h w)``.

        Trilinearly resamples each camera's spatiotemporal grid to the latent
        ``(f, h, w_cam)`` (or ``(f, h_cam, w)``), assembles the cameras onto the
        latent grid (matching the video latent's camera concat — horizontal 2-cam ->
        cam0 cols ``[0:w/2]``), and flattens over ``(f h w)`` to match the video
        expert's ``rearrange(x, "b c f h w -> b (f h w) c")``. Pure geometry (no
        backbone) — unit-testable with mock volumes.
        """
        if len(cam_volumes) == 0:
            raise ValueError("`cam_volumes` must be non-empty.")
        for vol in cam_volumes:
            if vol.ndim != 5:
                raise ValueError(
                    f"each camera volume must be [B,d,tp,hp,wp]; got {tuple(vol.shape)}."
                )

        def _resize(vol: torch.Tensor, size) -> torch.Tensor:
            target_f, target_h, target_w = (int(value) for value in size)
            if resample_temporal:
                return F.interpolate(
                    vol.float(),
                    size=(target_f, target_h, target_w),
                    mode="trilinear",
                    align_corners=False,
                ).to(vol.dtype)
            if int(vol.shape[2]) != target_f:
                raise ValueError(
                    "Spatial-only D4RT target resize requires an already aligned "
                    f"temporal grid of length {target_f}, got {vol.shape[2]}."
                )
            frames = rearrange(vol.float(), "b d f h w -> (b f) d h w")
            frames = F.interpolate(
                frames,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            )
            return rearrange(frames, "(b f) d h w -> b d f h w", f=target_f).to(
                vol.dtype
            )

        n = len(cam_volumes)
        if self.multicam == "whole" or n == 1:
            full = _resize(cam_volumes[0], (int(f), int(h), int(w)))
        elif self.camera_layout == "robotwin":
            if n != 3:
                raise ValueError(
                    "camera_layout='robotwin' requires exactly three camera "
                    f"volumes (got {n})."
                )
            if h % 3 != 0 or w % 2 != 0:
                raise ValueError(
                    "RoboTwin latent grid must preserve the 2:1 vertical and 1:1 "
                    f"wrist layout; got h={h}, w={w}."
                )
            top_h = 2 * h // 3
            bottom_h = h - top_h
            half_w = w // 2
            top = _resize(cam_volumes[0], (int(f), int(top_h), int(w)))
            wrists = [
                _resize(volume, (int(f), int(bottom_h), int(half_w)))
                for volume in cam_volumes[1:]
            ]
            full = torch.cat([top, torch.cat(wrists, dim=-1)], dim=-2)
        elif self.camera_layout == "horizontal":
            if w % n != 0:
                raise ValueError(
                    f"latent grid width {w} not divisible by num_cameras {n}."
                )
            w_cam = w // n
            parts = [_resize(v, (int(f), int(h), int(w_cam))) for v in cam_volumes]
            full = torch.cat(parts, dim=-1)  # cameras left-to-right
        else:  # vertical
            if h % n != 0:
                raise ValueError(
                    f"latent grid height {h} not divisible by num_cameras {n}."
                )
            h_cam = h // n
            parts = [_resize(v, (int(f), int(h_cam), int(w))) for v in cam_volumes]
            full = torch.cat(parts, dim=-2)  # cameras top-to-bottom
        return rearrange(full, "b d f h w -> b (f h w) d").contiguous()

    @torch.no_grad()
    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        """D4RT ``z_Φ`` ``[B, f*h*w, out_dim]`` in ``(f h w)`` order.

        The historical ``whole_window`` mode uses one clip pass per camera and
        trilinear ``(tp,hp,wp)->(f,h,w)`` resampling. The global modes first
        left-pad the current frame so native tubelets respect Wan's temporal
        blocks, then either interpolate them or pool each future block exactly.
        Block-local and causal-prefix modes use separate passes per Wan block.
        Geometry targets remain reserved and raise with the implementation recipe.
        """
        video = sample.get(self.video_key)
        if video is None:
            raise KeyError(
                f"D4RTTeacher.video_key={self.video_key!r} not in sample (have {sorted(sample)}). "
                "For 'video_full' set data.train.emit_full_video=true so the dataset emits the full window."
            )
        if video.ndim == 5:
            valid_shape = int(video.shape[1]) == 3
        elif video.ndim == 6:
            valid_shape = (
                int(video.shape[1]) == self.num_cameras and int(video.shape[2]) == 3
            )
        else:
            valid_shape = False
        if not valid_shape:
            raise ValueError(
                f"sample[{self.video_key!r}] must be [B,3,T,H,W] or "
                f"[B,N,3,T,H,W]; got {tuple(video.shape)}."
            )
        if self.target == "geometry":
            return self._encode_geometry(sample, video_meta)
        f, h, w = (int(x) for x in video_meta["grid_size"])
        if self.cache_mode == "read":
            return self._encode_from_clip_cache(video, f, h, w)
        self._ensure_loaded()
        if self.payload_mode == "last_patch":
            return self._encode_last_patch(video, video_meta)
        resample_temporal = True
        if self.temporal_target_mode == "global_interp_padded":
            cam_volumes = [
                self._global_padded_encoder_volume(cv, f)
                for cv in self._split_video_cameras(video)
            ]
        elif self.temporal_target_mode == "global_block_pool":
            cam_volumes = [
                self._global_block_pool_encoder_volume(cv, f)
                for cv in self._split_video_cameras(video)
            ]
            resample_temporal = False
        elif self.temporal_target_mode == "vae_block":
            cameras = self._split_video_cameras(video)
            if _batched_blocks_enabled() and hasattr(self, "_clip"):
                cam_volumes = self._batched_block_volumes(cameras, f)
            else:
                cam_volumes = [
                    self._block_encoder_volume(cv, f, causal_prefix=False)
                    for cv in cameras
                ]
        elif self.temporal_target_mode == "causal_prefix_block":
            cam_volumes = [
                self._block_encoder_volume(cv, f, causal_prefix=True)
                for cv in self._split_video_cameras(video)
            ]
        elif self.temporal_context == "causal":
            cam_volumes = [
                self._causal_encoder_volume(cv, f)
                for cv in self._split_video_cameras(video)
            ]
        else:
            cam_volumes = [
                self._encoder_volume(cv) for cv in self._split_video_cameras(video)
            ]
        return self._volume_to_tokens(
            cam_volumes,
            f,
            h,
            w,
            resample_temporal=resample_temporal,
        )

    @torch.no_grad()
    def encode_current_state(
        self,
        input_image: torch.Tensor,
        video_meta: dict,
    ) -> torch.Tensor:
        """Encode a static current clip under the configured block contract."""
        if input_image.ndim != 4 or int(input_image.shape[1]) != 3:
            raise ValueError(
                "Current clip-teacher input must be [B,3,H,W], got "
                f"{tuple(input_image.shape)}."
            )
        repeated = input_image.unsqueeze(2).expand(
            -1, -1, self.current_repeat_frames, -1, -1
        )
        return self.encode({self.video_key: repeated}, video_meta)

    def _encode_from_clip_cache(
        self, video: torch.Tensor, f: int, h: int, w: int
    ) -> torch.Tensor:
        """Gather complete D4RT targets by full ordered-clip content hash."""

        from vr4wam.research.injection.teachers.d4rt_clip_cache import clip_sha256

        if (int(f), int(h), int(w)) != self.cache_grid_size:
            raise ValueError(
                "D4RT cache was built for DiT token grid "
                f"{self.cache_grid_size}, got {(f, h, w)}."
            )
        cache = self._ensure_grid_cache()
        rows = []
        for batch_index in range(int(video.shape[0])):
            key = clip_sha256(video[batch_index])
            target = cache.get(key)
            if target is None:
                raise KeyError(
                    "D4RT clip cache miss for "
                    f"key={key} at batch={batch_index}. Cache misses are fatal; "
                    "the cache is incomplete or the dataset transform drifted."
                )
            rows.append(target)
        return torch.stack(rows, dim=0).to(device=self._effective_device())

    def _encode_last_patch(
        self, window: torch.Tensor, video_meta: dict
    ) -> torch.Tensor:
        """Causal past-window payload ``[B, h*w, out_dim]``.

        ``window`` is the causal history ``[B, 3, K, H, W]``, oldest → NOW (the last
        frame IS the current observation; K = ``past_frames``, frames 1 replan apart).
        Per camera: LEFT-pad by repeating frame 0 up to a multiple of ``patch_t``
        (min ``patch_t`` — same arithmetic as the causal-REPA path; for K=9 and
        patch_t=2 one frame is padded), one encoder pass, keep ONLY the last
        temporal patch, which carries the history-conditioned
        NOW. Then the standard camera assembly on
        the ``(1, h, w)`` latent grid, so the payload is isomorphic to a per-frame
        teacher's current-frame features.

        The K=1 window (a repeat-padded static pseudo-clip) is the deliberate
        single-frame ablation, not an error.
        """
        f, h, w = (int(x) for x in video_meta["grid_size"])
        if f != 1:
            raise ValueError(
                f"payload_mode='last_patch' emits ONE temporal slot; video_meta grid must be "
                f"(1, h, w), got {(f, h, w)}."
            )
        k = int(window.shape[2])
        if k != self.past_frames:
            raise ValueError(
                f"past window has K={k} frames but the teacher declares past_frames={self.past_frames} "
                "— the data knob (data.train.past_video_frames), the eval history buffer, and "
                "injection.teacher.past_frames must all agree."
            )
        t_pad = max(
            self.patch_t, ((k + self.patch_t - 1) // self.patch_t) * self.patch_t
        )
        if t_pad != k:
            pad = window[:, :, :1].expand(-1, -1, t_pad - k, -1, -1)
            window = torch.cat([pad, window], dim=2)
        cam_volumes = [
            self._encoder_volume(cv)[:, :, -1:]
            for cv in self._split_video_cameras(window)
        ]  # each [B, d, 1, hp, wp] — the history-conditioned NOW slot
        return self._volume_to_tokens(cam_volumes, 1, h, w)

    # ------------------------------------------------------------------ #
    # geometry / predict — RESERVED POSITION (drop-in when predict lands) #
    # ------------------------------------------------------------------ #
    def _encode_geometry(self, sample: dict, video_meta: dict) -> torch.Tensor:
        raise NotImplementedError(self._geometry_recipe())

    @staticmethod
    def _geometry_recipe() -> str:
        """The exact wiring for ``(D4RT, predict)`` — left so it is a drop-in later."""
        return (
            "D4RT target='geometry' is not implemented in this release; use target='feature'."
        )
