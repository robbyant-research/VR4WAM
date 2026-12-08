# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""VGGT-Omega 3D-geometry frozen teacher ``Φ`` for the REPA / injection scaffold.

First **3D-family** teacher. VGGT-Omega (``facebookresearch/vggt-omega``) is a
feed-forward multi-view geometry transformer (cameras / depth / point maps). For
REPA we use it as a patch-feature extractor: per latent frame, feed the cameras
as VGGT **views** (multi-view, S = num_cameras) in ONE aggregator pass so the
cross-view global attention does real 3D, take the deepest cached layer's patch
tokens, split per camera and resample to the latent ``(f h w)`` grid — reusing
:class:`~vr4wam.research.injection.teachers.dinov2.DINOv2Teacher`'s
backbone-agnostic geometry (1+4k frame select / resample / multicam).

Differences from the semantic teachers (DINOv2 / SigLIP):

1. **Not a transformers model.** Needs the ``vggt_omega`` package (clone
   ``facebookresearch/vggt-omega`` + ``pip install -e .``). Lazy-imported in
   :meth:`load`, so importing this module / registering the teacher is safe even
   when the package is absent (the base env / Docker image stay untouched until
   you add it to the training image). Weights are a single ``.pt`` checkpoint
   (``vggt_omega_1b_512.pt``), loaded via ``load_state_dict`` (not HF).
2. **Aggregator normalizes internally** (ImageNet stats), so we feed ``[0,1]``
   RGB — set ``image_mean=0 / image_std=1`` so the inherited ``_preprocess_frame``
   yields ``[0,1]`` (the aggregator then applies its own ImageNet norm).
3. **Feature width = 2*embed_dim = 2048** (the cached layer concatenates the
   per-frame and global token streams), not ``embed_dim``.
4. **camera + register tokens prefix the patch tokens**; the aggregator returns
   ``patch_token_start`` marking where patch tokens begin (used per-call, not a
   fixed ``num_register_tokens``).
5. **RoPE-based, size-flexible**; the ``1b_512`` checkpoint is trained at 512px
   (patch 16 → 32×32 = 1024 patch tokens per view).
6. **Aggregator caches PRE-norm tokens.** Unlike the HF DINOv2 / SigLIP teachers
   (whose ``last_hidden_state`` is already post-LayerNorm), VGGT-Omega's aggregator
   returns the raw residual-stream concat — every omega head (DenseHead / CameraHead
   / TextAlignmentHead) upcasts to fp32 and LayerNorms it before use. So
   :meth:`_aggregator_grids` LayerNorm-normalizes the REPA target over the feature
   dim, giving all three teachers ONE normalization convention (the controlled Φ
   axis). Aligning to the raw concat (the original bug) lets the coupling cosine be
   dominated by the [frame|inter_frame] stream-scale imbalance + residual DC/outlier
   channels instead of the geometry.

Note (memory/dtype): VGGT-Omega-1B is large and its reference inference runs in
bf16 (autocast). The injection builder currently keeps the teacher fp32 (fine for
DINOv2/SigLIP); for VGGT consider a bf16 teacher to avoid OOM alongside the 5B
video expert. The checkpoint (``vggt_omega_1b_512.pt``) comes from the VGGT-Omega release
(https://github.com/facebookresearch/vggt-omega).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from einops import rearrange

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.dinov2 import (
    _IMAGENET_MEAN,
    DINOv2Teacher,
)
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

_TEMPORAL_MODES = (
    "per_frame",
    "per_clip",
    "whole_window",
    "vae_block",
    "causal_prefix_block",
    "static_block_last",
)
_INDEPENDENT_TEMPORAL_MODES = {
    "whole_window",
    "vae_block",
    "causal_prefix_block",
    "static_block_last",
}
_WHOLE_WINDOW_READOUTS = ("interpolate", "block_mean", "block_first")
_FEATURE_STREAMS = ("both", "frame", "global")
# Stream readout is a post-cache transform. Canonicalize its output to the
# production layer-cache dtype so cache and online paths remain identical.
_STREAM_READOUT_DTYPE = torch.float16


@register_teacher("vggt")
class VGGTOmegaTeacher(DINOv2Teacher):
    """Frozen VGGT-Omega aggregator teacher producing per-latent patch features.

    Args:
        model_id: local path to the VGGT-Omega ``.pt`` checkpoint (``vggt_omega_1b_512.pt``
            of the VGGT-Omega release).
        out_dim: teacher feature width = ``2 * embed_dim`` (frame+global concat) =
            2048 for the 1B model. Validated against the token width at encode.
        input_size: square side fed per frame (1b_512 → 512). RoPE makes the
            aggregator size-flexible, but match the checkpoint's training res.
        patch_size: ViT patch size (16) → patch grid ``input_size/patch_size``.
        embed_dim: aggregator hidden width (1024 for 1B); token width = 2*embed_dim.
        feature_stream: select ``both`` concatenated Omega streams, or retain only
            the ``frame``-attention / ``global``-attention half in a fixed-width
            zero embedding. The complete layer cache is shared by all settings.
        image_mean / image_std: kept at 0 / 1 so ``_preprocess_frame`` yields
            ``[0,1]`` (the aggregator ImageNet-normalizes internally — do not
            double-normalize here).
        Remaining kwargs (``multicam``, ``num_cameras``, ``camera_layout``,
        ``input_range``, ``device``, ``dtype``) forward to :class:`DINOv2Teacher`.
    """

    _supports_native_balanced = True
    _supports_non_video_cache_source = True

    def __init__(
        self,
        model_id: str = "checkpoints/vggt_omega_1b_512.pt",
        out_dim: int = 2048,
        input_size: int = 512,
        patch_size: int = 16,
        embed_dim: int = 1024,
        feature_layers: Sequence[int] = (23,),
        available_feature_layers: Sequence[int] = (4, 11, 17, 23),
        feature_stream: str = "both",
        temporal_mode: str = "per_frame",
        temporal_readout: str = "interpolate",
        early_exit_after_last_feature: bool = True,
        compact_padded_batch_rows: bool = False,
        temporal_camera_chunk_size: int = 0,
        current_repeat_views: int = 1,
        cache_grid_size: Sequence[int] = (7, 14),
        cache_model_fingerprint: str = (
            "vggt-omega-1b-512:bytes=4576706117:crc64=6732578741757448938"
        ),
        normalize_target: bool = True,  # True (default/fix) = LayerNorm the REPA target (VGGT caches PRE-norm
        # tokens). False = the PRE-NORM ablation arm (align to the raw concat).
        compute_dtype: str = "bfloat16",
        image_mean: Sequence[float] = (0.0, 0.0, 0.0),
        image_std: Sequence[float] = (1.0, 1.0, 1.0),
        letterbox_value: Sequence[float] = _IMAGENET_MEAN,
        **kwargs,
    ):
        # VGGT-Omega-1B runs in bf16 (the model's reference inference + Spatial-Forcing both
        # autocast bf16; rope is fp32 internally regardless). fp32 would be ~4.6GB of weights
        # + activations alongside the 5B video expert -> OOM. So this teacher overrides the
        # baseline "fp32 teacher" policy via `_target_dtype` (set from `compute_dtype`); the
        # backbone is cast to it in `load()`, and `_aggregator_grids` re-enables autocast.
        _DTYPES = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if compute_dtype not in _DTYPES:
            raise ValueError(
                f"compute_dtype must be one of {sorted(_DTYPES)}, got {compute_dtype!r}."
            )
        kwargs.pop("dtype", None)  # compute_dtype owns the backbone dtype
        super().__init__(
            model_id=model_id,
            out_dim=out_dim,
            input_size=input_size,
            patch_size=patch_size,
            image_mean=image_mean,
            image_std=image_std,
            letterbox_value=letterbox_value,
            dtype=_DTYPES[compute_dtype],
            **kwargs,
        )
        self.embed_dim = int(embed_dim)
        self.base_feature_dim = 2 * self.embed_dim
        self.available_feature_layers = tuple(int(x) for x in available_feature_layers)
        self.feature_layers = tuple(int(x) for x in feature_layers)
        self.feature_stream = str(feature_stream)
        self.temporal_mode = str(temporal_mode)
        self.temporal_readout = str(temporal_readout)
        self.early_exit_after_last_feature = bool(early_exit_after_last_feature)
        self.compact_padded_batch_rows = bool(compact_padded_batch_rows)
        if isinstance(temporal_camera_chunk_size, bool) or not isinstance(
            temporal_camera_chunk_size, int
        ):
            raise TypeError(
                "temporal_camera_chunk_size must be a non-negative integer; "
                f"got {temporal_camera_chunk_size!r}."
            )
        self.temporal_camera_chunk_size = int(temporal_camera_chunk_size)
        if self.temporal_camera_chunk_size < 0:
            raise ValueError(
                "temporal_camera_chunk_size must be non-negative; "
                f"got {self.temporal_camera_chunk_size}."
            )
        self.current_repeat_views = int(current_repeat_views)
        if self.current_repeat_views <= 0:
            raise ValueError("current_repeat_views must be positive.")
        self.cache_grid_size = tuple(int(x) for x in cache_grid_size)
        self.cache_model_fingerprint = str(cache_model_fingerprint)
        self.normalize_target = bool(normalize_target)
        self.compute_dtype = str(compute_dtype)
        from vr4wam.research.injection.teachers.vggt_native_target_cache import (
            PREFETCHED_TARGET_KEY,
        )

        self.prefetched_target_key = PREFETCHED_TARGET_KEY
        if self.temporal_mode not in _TEMPORAL_MODES:
            raise ValueError(
                f"temporal_mode must be one of {_TEMPORAL_MODES}, got "
                f"{self.temporal_mode!r}."
            )
        if self.temporal_readout not in _WHOLE_WINDOW_READOUTS:
            raise ValueError(
                "temporal_readout must be one of "
                f"{_WHOLE_WINDOW_READOUTS}, got {self.temporal_readout!r}."
            )
        if (
            self.temporal_mode != "whole_window"
            and self.temporal_readout != "interpolate"
        ):
            raise ValueError(
                "Non-default temporal_readout is only defined for "
                "temporal_mode='whole_window'."
            )
        if self.frame_target_mode != "block_first":
            if self.temporal_mode != "per_frame":
                raise ValueError(
                    "VGGT frame_target_mode is only defined for "
                    "temporal_mode='per_frame'."
                )
            if self.frame_target_mode not in {"block_last", "block_mean"}:
                raise ValueError(
                    "VGGT per-frame targets support block_first, block_last, or "
                    "block_mean; "
                    f"got {self.frame_target_mode!r}."
                )
        if (
            self.temporal_mode in _INDEPENDENT_TEMPORAL_MODES
            and self.multicam != "per_camera"
        ):
            raise ValueError(
                "VGGT temporal block modes require multicam='per_camera': each "
                "camera is an independent temporal Omega view set."
            )
        if (
            self.temporal_mode in _INDEPENDENT_TEMPORAL_MODES
            and self.video_key not in {"video", "teacher_video_native"}
        ):
            raise ValueError(
                "VGGT temporal block modes require video_key='video' for the "
                "Wan RGB timeline or video_key='teacher_video_native' for an "
                "explicit per-camera policy-frame timeline."
            )
        if not self.available_feature_layers or len(
            set(self.available_feature_layers)
        ) != len(self.available_feature_layers):
            raise ValueError(
                "available_feature_layers must be unique and non-empty; got "
                f"{self.available_feature_layers}."
            )
        if not self.feature_layers:
            raise ValueError("feature_layers must be non-empty.")
        if self.feature_stream not in _FEATURE_STREAMS:
            raise ValueError(
                f"feature_stream must be one of {_FEATURE_STREAMS}, got "
                f"{self.feature_stream!r}."
            )
        unknown = sorted(set(self.feature_layers) - set(self.available_feature_layers))
        if unknown:
            raise ValueError(
                f"feature_layers contains uncached Omega layer(s) {unknown}; "
                f"available={self.available_feature_layers}."
            )
        expected_out_dim = self.base_feature_dim * len(self.feature_layers)
        if int(self.out_dim) != expected_out_dim:
            raise ValueError(
                f"out_dim={self.out_dim} but feature_layers={self.feature_layers} require "
                f"{self.base_feature_dim} * {len(self.feature_layers)} = {expected_out_dim}."
            )
        if len(self.cache_grid_size) != 2 or any(x <= 0 for x in self.cache_grid_size):
            raise ValueError(
                f"cache_grid_size must be two positive integers, got {self.cache_grid_size}."
            )
        if self.cache_mode == "read" and self.multicam != "per_camera":
            raise ValueError(
                "VGGT cache-read requires multicam='per_camera': cache keys represent ordered "
                "multi-view frame groups, not a squashed single-view frame."
            )
        if self.cache_mode == "read" and self.temporal_mode != "per_frame":
            raise ValueError(
                "Non-per-frame VGGT temporal modes are online-only: the existing cache stores "
                "independent per-frame multi-view outputs, whose features are not equivalent "
                "to a temporally joint aggregator pass."
            )
        if self.cache_mode == "read" and self.compute_dtype != "bfloat16":
            raise ValueError(
                "VGGT layer cache is built from the production bf16-backbone path; "
                "cache-read requires compute_dtype='bfloat16'."
            )
        if self.compact_padded_batch_rows:
            if self.temporal_mode != "per_frame":
                raise ValueError(
                    "VGGT padded-row compaction requires temporal_mode='per_frame': "
                    "temporally joint targets cannot drop individual batch rows."
                )
            if self.cache_mode != "off":
                raise ValueError(
                    "VGGT padded-row compaction is an online-teacher optimization "
                    "and requires cache_mode='off'."
                )
            if self.video_key != "teacher_video_native":
                raise ValueError(
                    "VGGT padded-row compaction requires the latent-aligned "
                    "teacher_video_native source and its matching padding tensor."
                )

    def supports_latent_frame_subset(self) -> bool:
        """Per-frame Omega calls are independent; a joint clip pass is not."""
        return self.temporal_mode == "per_frame"

    # ------------------------------------------------------------------ #
    # Lazy frozen-backbone loading (aggregator only)                     #
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Lazily build VGGT-Omega (aggregator only) and load the ``.pt`` (idempotent)."""
        if self.backbone is not None:
            return
        try:
            from vggt_omega.models import VGGTOmega
        except Exception as exc:  # pragma: no cover - optional heavy dep
            raise ImportError(
                "Could not import `vggt_omega` (the VGGT-Omega package). It is NOT in "
                "the pinned env — clone facebookresearch/vggt-omega and `pip install -e .` "
                "in the training image (lazy-imported here so registration stays safe)."
            ) from exc

        try:
            # Aggregator only — we never use the camera/depth/alignment heads.
            model = VGGTOmega(
                patch_size=self.patch_size,
                embed_dim=self.embed_dim,
                enable_camera=False,
                enable_depth=False,
                enable_alignment=False,
            )
            self._configure_aggregator_cached_layers(model.aggregator)
            sd = torch.load(self.model_id, map_location="cpu")
            if isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            elif isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            missing, _unexpected = model.load_state_dict(sd, strict=False)
            agg_missing = [k for k in missing if k.startswith("aggregator")]
            if agg_missing:
                raise RuntimeError(
                    f"{len(agg_missing)} aggregator keys missing after load_state_dict "
                    f"(e.g. {agg_missing[:3]}) — checkpoint/config mismatch."
                )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to build/load VGGT-Omega from '{self.model_id}'. It needs the "
                "vggt_omega_1b_512.pt checkpoint and the vggt_omega package "
                "(https://github.com/facebookresearch/vggt-omega). "
                "Original error above."
            ) from exc

        model.eval()
        model.requires_grad_(False)
        model = model.to(device=self._effective_device(), dtype=self._effective_dtype())
        self.backbone = model
        self.num_register_tokens = (
            0  # unused — patch_token_start is read per-call from the aggregator
        )
        logger.info(
            "Loaded frozen VGGT-Omega teacher '%s' (base_dim=%d, feature_layers=%s, "
            "feature_stream=%s, out_dim=%d, input_size=%d, patch_size=%d, multicam=%s, "
            "temporal_mode=%s, early_exit_after_last_feature=%s, "
            "compact_padded_batch_rows=%s, temporal_camera_chunk_size=%d).",
            self.model_id,
            self.base_feature_dim,
            self.feature_layers,
            self.feature_stream,
            self.out_dim,
            self.input_size,
            self.patch_size,
            self.multicam,
            self.temporal_mode,
            self.early_exit_after_last_feature,
            self.compact_padded_batch_rows,
            self.temporal_camera_chunk_size,
        )

    def _configure_aggregator_cached_layers(self, aggregator) -> None:
        """Retain exactly the Omega block states required by this cache contract.

        VGGT-Omega computes all 24 blocks but its released aggregator returns
        tensors only for ``cached_layer_indices`` and fills every other list
        entry with ``None``. The default set ``{4, 11, 17, 23}`` comes from its
        dense head, not from a model limitation. Updating this runtime-only set
        changes which already-computed residual states are returned; it does
        not modify weights or block execution.
        """

        if not hasattr(aggregator, "cached_layer_indices"):
            raise RuntimeError(
                "VGGT-Omega aggregator does not expose cached_layer_indices; "
                "the installed package is incompatible with feature-depth ablations."
            )
        depth = int(getattr(aggregator, "depth", 0))
        if depth <= 0:
            raise RuntimeError("VGGT-Omega aggregator exposes no valid depth.")
        invalid = [
            layer
            for layer in self.available_feature_layers
            if layer < 0 or layer >= depth
        ]
        if invalid:
            raise ValueError(
                f"VGGT feature layer(s) {invalid} outside zero-based range "
                f"[0,{depth - 1}]."
            )
        aggregator.cached_layer_indices = set(self.available_feature_layers)
        logger.info(
            "Configured VGGT-Omega retained aggregator layers=%s (depth=%d).",
            self.available_feature_layers,
            depth,
        )

    # ------------------------------------------------------------------ #
    # Multi-view aggregator feature extraction                           #
    # ------------------------------------------------------------------ #
    def _run_aggregator(self, proc_images: torch.Tensor, requested: Sequence[int]):
        """Run Omega only through the deepest requested block when enabled.

        Omega's released aggregator always executes all ``depth`` blocks even
        when the caller consumes an earlier cached state. Later blocks cannot
        change an already-materialized cached tensor, so temporarily shortening
        the loop is mathematically identical for the requested states. Keeping
        the original ``cached_layer_indices`` unchanged also preserves every
        operation performed before the deepest requested block.
        """

        aggregator = self.backbone.aggregator
        if not self.early_exit_after_last_feature:
            return aggregator(proc_images)

        full_depth = int(getattr(aggregator, "depth", 0))
        if full_depth <= 0:
            # Lightweight test/custom adapters may expose ``aggregator`` as a
            # plain callable. The real Omega module is depth-validated in
            # ``_configure_aggregator_cached_layers``; adapters safely keep the
            # established full-forward behavior.
            return aggregator(proc_images)
        stop_depth = max(int(layer) for layer in requested) + 1
        if stop_depth > full_depth:
            raise ValueError(
                f"VGGT early-exit depth {stop_depth} exceeds aggregator depth "
                f"{full_depth}."
            )
        if stop_depth == full_depth:
            return aggregator(proc_images)

        aggregator.depth = stop_depth
        try:
            return aggregator(proc_images)
        finally:
            aggregator.depth = full_depth

    def _aggregator_layer_grids(
        self, proc_images: torch.Tensor, layers: Sequence[int]
    ) -> dict[int, torch.Tensor]:
        """Frozen aggregator -> one post-LN patch grid per requested Omega layer.

        ``proc_images``: ``[B, S, 3, H, W]`` already in ``[0,1]`` (the
        aggregator ImageNet-normalizes internally). Each returned value is
        ``[B,S,2*embed_dim,ph,pw]``. LayerNorm is applied
        independently to every layer, matching Omega's own dense head.
        """
        requested = tuple(dict.fromkeys(int(x) for x in layers))
        unknown = sorted(set(requested) - set(self.available_feature_layers))
        if unknown:
            raise ValueError(
                f"Requested VGGT layer(s) {unknown}; available={self.available_feature_layers}."
            )
        proc_images = proc_images.to(
            device=self._effective_device(), dtype=self._effective_dtype()
        )
        # Re-enable autocast for the aggregator: Teacher.encode runs with autocast DISABLED
        # (for the fp32-teacher design), but VGGT-Omega is meant to run bf16 (matches its own
        # wrapper + Spatial-Forcing); with bf16 weights this keeps GEMMs bf16 while autocast
        # still promotes the fp32-list ops (norm/softmax) for stability.
        dt = self._effective_dtype()
        use_ac = proc_images.is_cuda and dt in (torch.bfloat16, torch.float16)
        with torch.autocast(
            device_type=proc_images.device.type, dtype=dt, enabled=use_ac
        ):
            tokens_list, patch_start = self._run_aggregator(proc_images, requested)
        ph, pw = self._processed_patch_grid_shape(proc_images)
        result = {}
        for layer in requested:
            if layer >= len(tokens_list) or tokens_list[layer] is None:
                raise RuntimeError(
                    f"VGGT-Omega aggregator did not cache requested layer {layer}; "
                    f"returned list length={len(tokens_list)}."
                )
            patch = tokens_list[layer][:, :, int(patch_start) :, :]
            if patch.shape[2] != ph * pw:
                raise ValueError(
                    f"VGGT-Omega layer {layer} returned {patch.shape[2]} patch tokens but "
                    f"expected {ph * pw} (={ph}x{pw})."
                )
            if patch.shape[-1] != self.base_feature_dim:
                raise ValueError(
                    f"VGGT-Omega layer {layer} dim {patch.shape[-1]} != base feature dim "
                    f"{self.base_feature_dim}."
                )
            if self.normalize_target:
                patch = F.layer_norm(patch.float(), (self.base_feature_dim,)).to(
                    patch.dtype
                )
            result[layer] = rearrange(
                patch, "b s (ph pw) d -> b s d ph pw", ph=ph, pw=pw
            )
        return result

    def _merge_layer_bank(
        self, bank: dict[int, torch.Tensor], dim: int
    ) -> torch.Tensor:
        merged = torch.cat([bank[layer] for layer in self.feature_layers], dim=dim)
        if int(merged.shape[dim]) != self.out_dim:
            raise ValueError(
                f"Merged VGGT feature width {merged.shape[dim]} != out_dim {self.out_dim}."
            )
        return self._select_feature_stream(merged, dim=dim)

    def _select_feature_stream(
        self, features: torch.Tensor, *, dim: int
    ) -> torch.Tensor:
        """Keep only Omega's frame- or global-attention half at fixed width.

        Omega concatenates one ``embed_dim`` frame stream and one ``embed_dim``
        global stream at every selected layer. Stream ablations retain the
        established ``out_dim`` and REPA projector by embedding the selected
        half into its original coordinates and zeroing the other half. When
        targets are normalized, the selected half is normalized independently;
        this removes the other stream's mean/scale from cache-read targets.

        This is intentionally a post-cache readout: the shared layer cache keeps
        the complete Omega state and can serve all three stream settings.
        """

        if self.feature_stream == "both":
            return features

        moved = features.movedim(dim, -1)
        if int(moved.shape[-1]) != self.out_dim:
            raise ValueError(
                f"VGGT stream selection expected width {self.out_dim}, got "
                f"{moved.shape[-1]}."
            )
        chunks = moved.split(self.base_feature_dim, dim=-1)
        if len(chunks) != len(self.feature_layers):
            raise ValueError(
                "VGGT stream selection expected one base feature chunk per "
                f"selected layer, got {len(chunks)} chunks for "
                f"{len(self.feature_layers)} layers."
            )

        selected_chunks = []
        for chunk in chunks:
            frame, global_ = chunk.split(self.embed_dim, dim=-1)
            selected = frame if self.feature_stream == "frame" else global_
            if self.normalize_target:
                selected = F.layer_norm(selected.float(), (self.embed_dim,)).to(
                    _STREAM_READOUT_DTYPE
                )
            zeros = torch.zeros_like(selected)
            if self.feature_stream == "frame":
                selected_chunks.append(torch.cat([selected, zeros], dim=-1))
            else:
                selected_chunks.append(torch.cat([zeros, selected], dim=-1))
        return torch.cat(selected_chunks, dim=-1).movedim(-1, dim)

    def _aggregator_grids(self, proc_images: torch.Tensor) -> torch.Tensor:
        """Compatibility wrapper returning the configured layer selection/concat."""

        bank = self._aggregator_layer_grids(proc_images, self.feature_layers)
        return self._merge_layer_bank(bank, dim=2)

    def _build_grid_cache(self):
        if self.video_key == "teacher_video_native":
            from vr4wam.research.injection.teachers.vggt_native_target_cache import (
                NativeVGGTTargetCache,
                native_vggt_teacher_signature,
            )

            cache = NativeVGGTTargetCache(
                self.cache_dir,
                require_complete=True,
            )
            expected_teacher = native_vggt_teacher_signature(self)
            if cache.signature.get("teacher") != expected_teacher:
                raise ValueError(
                    "Native VGGT target cache teacher signature mismatch; refusing "
                    "targets from a different model/preprocess/layer contract."
                )
            return cache
        from vr4wam.research.injection.teachers.vggt_layer_cache import (
            VGGTOmegaLayerCache,
            vggt_layer_cache_signature,
        )

        return VGGTOmegaLayerCache(
            self.cache_dir,
            expected_signature=vggt_layer_cache_signature(self),
            require_complete=True,
        )

    @torch.no_grad()
    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        """VGGT ``z_Φ`` ``[B, f*h*w, 2*embed_dim]`` in ``(f h w)`` order.

        Overrides the DINOv2 encode: VGGT does NOT follow the single-frame backbone
        contract (no ``frame_to_grid`` callable) — per latent frame it runs its own
        multi-view aggregator pass (see :meth:`_frame_patch_grid`). Reuses the
        inherited 1+4k frame selection + ``(f h w)`` token flatten.
        """
        reads_native_target_cache = (
            self.cache_mode == "read" and self.video_key == "teacher_video_native"
        )
        has_native_target_cache_payload = (
            self.prefetched_target_key in sample
            or "video_latent_cache_index" in sample
        )
        if reads_native_target_cache and has_native_target_cache_payload:
            return self._encode_from_native_target_cache(sample, video_meta)

        video = sample.get(self.video_key)
        if video is None:
            raise KeyError(
                f"VGGT teacher video_key={self.video_key!r} is missing from "
                f"sample keys {sorted(sample)}."
            )
        f, h, w = (int(x) for x in video_meta["grid_size"])
        selected = self._latent_frame_indices(video_meta, f)
        if self.temporal_mode in _INDEPENDENT_TEMPORAL_MODES:
            if selected != tuple(range(f)):
                raise ValueError(
                    "VGGT temporal block modes require all latent-frame targets."
                )
            if video.ndim == 5 and int(video.shape[1]) != 3:
                raise ValueError(
                    "VGGT temporal block mosaic video must be [B,3,T,H,W]; "
                    f"got {tuple(video.shape)}."
                )
            if video.ndim not in {5, 6}:
                raise ValueError(
                    "VGGT temporal block modes require mosaic [B,3,T,H,W] or "
                    "explicit cameras [B,N,3,T,H,W]; "
                    f"got {tuple(video.shape)}."
                )
            if self.cache_mode == "read":
                raise ValueError("VGGT temporal block modes are online-only.")
            self._ensure_loaded()
            return self._encode_independent_temporal(video, f, h, w)
        if self.temporal_mode == "per_frame" and self.frame_target_mode == "block_mean":
            if selected != tuple(range(f)):
                raise ValueError(
                    "VGGT block-mean geometry targets require all latent slots."
                )
            if video.ndim != 5 or int(video.shape[1]) != 3:
                raise ValueError(
                    "VGGT block-mean geometry targets require mosaic video "
                    f"[B,3,T,H,W], got {tuple(video.shape)}."
                )
            if self.cache_mode == "read":
                raise ValueError("VGGT block-mean geometry targets are online-only.")
            self._ensure_loaded()
            return self._encode_per_frame_block_mean(video, f, h, w)
        if selected != tuple(range(f)) and self.temporal_mode != "per_frame":
            raise ValueError(
                "VGGT latent-frame subsets require temporal_mode='per_frame'; "
                "per_clip features are temporally entangled."
            )
        if video.ndim == 5:
            if int(video.shape[1]) != 3:
                raise ValueError(
                    f"sample[{self.video_key!r}] must have C=3, got "
                    f"{tuple(video.shape)}."
                )
            frames = self._select_per_frame_rgb_targets(video, f)
            time_dim = 2
        elif video.ndim == 6:
            if self.frame_target_mode != "block_first":
                raise ValueError(
                    "Explicit per-camera VGGT sources are already latent-aligned "
                    "and do not support frame_target_mode overrides."
                )
            frames = self._explicit_camera_video(video, f)  # [B, N, 3, f, H, W]
            time_dim = 3
            if self.temporal_mode != "per_frame":
                raise ValueError(
                    "Explicit per-camera VGGT source currently supports "
                    "temporal_mode='per_frame' only."
                )
        else:
            raise ValueError(
                f"sample[{self.video_key!r}] must be [B,3,T,H,W] or "
                f"[B,N,3,f,H,W]; got {tuple(video.shape)}."
            )
        if selected != tuple(range(f)):
            index = torch.as_tensor(selected, device=frames.device, dtype=torch.long)
            frames = frames.index_select(dim=time_dim, index=index)
        if self.cache_mode == "read" and not reads_native_target_cache:
            compact = self._encode_from_layer_cache(frames, h, w)
            return self._restore_latent_frame_tokens(compact, selected, f, h, w)
        self._ensure_loaded()
        if self.compact_padded_batch_rows:
            return self._encode_compacted_native_per_frame(
                sample=sample,
                frames=frames,
                selected=selected,
                num_latent_frames=f,
                h=h,
                w=w,
            )
        if self.temporal_mode == "per_clip":
            return self._encode_per_clip(frames, h, w)
        grids = []
        for t in range(int(frames.shape[time_dim])):
            frame = frames[:, :, t] if time_dim == 2 else frames[:, :, :, t]
            grids.append(self._frame_patch_grid(frame, h, w))
        compact = self._grids_to_tokens(grids, h, w)
        return self._restore_latent_frame_tokens(compact, selected, f, h, w)

    def _encode_from_native_target_cache(
        self, sample: dict, video_meta: dict
    ) -> torch.Tensor:
        """Restore exact indexed fp32 targets without running Omega."""

        from vr4wam.research.injection.teachers.vggt_native_target_cache import (
            STORAGE_DTYPE,
            NativeVGGTTargetCache,
        )
        from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

        f, h, w = (int(value) for value in video_meta["grid_size"])
        selected = tuple(
            int(value)
            for value in video_meta.get(
                "_teacher_latent_frame_indices", tuple(range(f))
            )
        )
        cache = self._ensure_grid_cache()
        if not isinstance(cache, NativeVGGTTargetCache):
            raise TypeError(
                f"Native VGGT cache path opened {type(cache).__name__}, expected "
                "NativeVGGTTargetCache."
            )
        if selected != cache.selected_latent_frames:
            raise ValueError(
                "Native VGGT cache selected-frame mismatch: "
                f"runtime={selected}, cache={cache.selected_latent_frames}."
            )
        if (h, w) != tuple(cache.target_shape[-2:]) or int(
            cache.target_shape[0]
        ) != self.out_dim:
            raise ValueError(
                "Native VGGT cache target shape mismatch: "
                f"runtime={(self.out_dim, h, w)}, cache={cache.target_shape}."
            )

        targets = sample.get(self.prefetched_target_key)
        if targets is None:
            indices = sample.get(CACHE_INDEX_KEY)
            if indices is None:
                raise KeyError(
                    "Native VGGT cache-read needs worker-prefetched targets or "
                    f"sample[{CACHE_INDEX_KEY!r}]."
                )
            targets = cache.get_batch(
                indices,
                device=self._effective_device(),
            )
        if not isinstance(targets, torch.Tensor):
            raise TypeError(f"sample[{self.prefetched_target_key!r}] must be a tensor.")
        expected = (
            int(video_meta["batch_size"]),
            len(selected),
            self.out_dim,
            h,
            w,
        )
        if tuple(targets.shape) != expected or targets.dtype is not STORAGE_DTYPE:
            raise ValueError(
                "Native VGGT prefetched target mismatch: "
                f"got {targets.dtype}/{tuple(targets.shape)}, expected "
                f"{STORAGE_DTYPE}/{expected}."
            )
        targets = targets.to(device=self._effective_device(), non_blocking=True)
        targets = self._select_feature_stream(targets, dim=2)
        compact = self._grids_to_tokens(
            [targets[:, index] for index in range(len(selected))], h, w
        )
        return self._restore_latent_frame_tokens(compact, selected, f, h, w)

    def _encode_compacted_native_per_frame(
        self,
        *,
        sample: dict,
        frames: torch.Tensor,
        selected: Sequence[int],
        num_latent_frames: int,
        h: int,
        w: int,
    ) -> torch.Tensor:
        """Skip native future rows whose REPA targets are loss-masked.

        ``frames`` is already restricted to ``selected`` latent targets and has
        shape ``[B,N,3,K,H,W]``.  Flattening ``K`` into the batch dimension is
        safe for ``per_frame`` Omega: attention remains within each row's camera
        view set.  Invalid rows are restored as exact zeros before the ordinary
        sparse-frame restoration; the injection validity mask excludes those
        tokens from both the loss and its gradients.

        This path is intentionally opt-in and native-source-only.  It changes no
        target that contributes to training, but avoids evaluating duplicated
        end-of-episode padding frames in long-horizon RoboTwin batches.
        """

        if frames.ndim != 6:
            raise ValueError(
                "VGGT padded-row compaction requires explicit native cameras "
                f"[B,N,3,K,H,W], got {tuple(frames.shape)}."
            )
        selected = tuple(int(index) for index in selected)
        batch_size = int(frames.shape[0])
        selected_count = len(selected)
        if int(frames.shape[3]) != selected_count:
            raise ValueError(
                "Selected native-frame count does not match the compact input: "
                f"K={frames.shape[3]} versus selected={selected}."
            )

        pad_key = f"{self.video_key}_is_pad"
        pad = sample.get(pad_key)
        expected_pad_shape = (batch_size, int(num_latent_frames))
        if not isinstance(pad, torch.Tensor) or tuple(pad.shape) != expected_pad_shape:
            raise ValueError(
                f"sample[{pad_key!r}] must be {expected_pad_shape}, got "
                f"{None if not isinstance(pad, torch.Tensor) else tuple(pad.shape)}."
            )
        selected_index = torch.as_tensor(
            selected, device=frames.device, dtype=torch.long
        )
        selected_pad = (
            pad.to(device=frames.device).index_select(1, selected_index).bool()
        )

        # Time-major order preserves the established frame loop: all B rows for
        # the nearer target, then all B rows for the farther target.
        cameras, channels = (int(value) for value in frames.shape[1:3])
        flat_frames = (
            frames.permute(3, 0, 1, 2, 4, 5)
            .contiguous()
            .reshape(
                selected_count * batch_size,
                cameras,
                channels,
                *frames.shape[-2:],
            )
        )
        flat_valid = (~selected_pad.transpose(0, 1)).contiguous().reshape(-1)
        valid_count = int(flat_valid.sum().item())

        if valid_count:
            valid_grids = self._frame_patch_grid(flat_frames[flat_valid], h, w)
            if tuple(valid_grids.shape[1:]) != (self.out_dim, int(h), int(w)):
                raise ValueError(
                    "Compacted VGGT grids must be [B_valid,out_dim,h,w], got "
                    f"{tuple(valid_grids.shape)}."
                )
            flat_grids = valid_grids.new_zeros(
                selected_count * batch_size, self.out_dim, int(h), int(w)
            )
            flat_grids[flat_valid] = valid_grids
        else:
            flat_grids = torch.zeros(
                selected_count * batch_size,
                self.out_dim,
                int(h),
                int(w),
                dtype=self._effective_dtype(),
                device=frames.device,
            )

        compact_grids = flat_grids.reshape(
            selected_count, batch_size, self.out_dim, int(h), int(w)
        )
        compact = self._grids_to_tokens(
            [compact_grids[index] for index in range(selected_count)], h, w
        )
        return self._restore_latent_frame_tokens(
            compact, selected, num_latent_frames, h, w
        )

    def _select_per_frame_rgb_targets(
        self, video: torch.Tensor, num_latent_frames: int
    ) -> torch.Tensor:
        """Select one independent Omega input for each Wan latent target."""
        if self.temporal_mode != "per_frame" or self.frame_target_mode == "block_first":
            return self._select_rgb_frames(video, num_latent_frames)

        groups = self._frame_target_groups(num_latent_frames)
        if any(
            len(group) != 1 for group in groups
        ):  # pragma: no cover - constructor gate
            raise ValueError(
                "VGGT per-frame targets require exactly one RGB frame per Wan latent."
            )
        indices = [group[0] for group in groups]
        if max(indices) >= int(video.shape[2]):
            raise ValueError(
                f"frame_target_mode={self.frame_target_mode!r} needs RGB index "
                f"{max(indices)}, but the clip has T={video.shape[2]}."
            )
        index = torch.as_tensor(indices, device=video.device, dtype=torch.long)
        return video.index_select(dim=2, index=index)

    @staticmethod
    def _vae_rgb_blocks(num_latent_frames: int) -> list[list[int]]:
        f = int(num_latent_frames)
        if f <= 0:
            raise ValueError(f"num_latent_frames must be positive, got {f}.")
        return [[0]] + [
            list(range(1 + 4 * (latent_index - 1), 1 + 4 * latent_index))
            for latent_index in range(1, f)
        ]

    def target_rgb_groups(self, num_latent_frames: int) -> list[list[int]]:
        """RGB dependencies for padding-aware target masking."""
        if self.temporal_mode not in _INDEPENDENT_TEMPORAL_MODES:
            return super().target_rgb_groups(num_latent_frames)
        groups = self._vae_rgb_blocks(num_latent_frames)
        if self.temporal_mode == "whole_window":
            all_frames = list(range(groups[-1][-1] + 1))
            return [all_frames[:] for _ in groups]
        if self.temporal_mode == "causal_prefix_block":
            return [list(range(group[-1] + 1)) for group in groups]
        if self.temporal_mode == "static_block_last":
            return [[group[-1]] for group in groups]
        return groups

    def _split_temporal_cameras(self, video: torch.Tensor) -> list[torch.Tensor]:
        """Convert a camera mosaic into independent ``[B,3,T,H,Wc]`` streams."""
        cameras_by_time = [
            self._split_cameras(video[:, :, time_index])
            for time_index in range(int(video.shape[2]))
        ]
        camera_count = len(cameras_by_time[0])
        return [
            torch.stack([cameras[camera_index] for cameras in cameras_by_time], dim=2)
            for camera_index in range(camera_count)
        ]

    def _temporal_camera_streams(self, video: torch.Tensor) -> list[torch.Tensor]:
        """Return independent camera timelines from mosaic or native uint8 RGB."""
        if video.ndim == 5:
            if int(video.shape[1]) != 3:
                raise ValueError(
                    "VGGT temporal mosaic must have C=3, got "
                    f"{tuple(video.shape)}."
                )
            return self._split_temporal_cameras(video)
        if video.ndim != 6:
            raise ValueError(
                "VGGT temporal cameras must be [B,3,T,H,W] or "
                f"[B,N,3,T,H,W], got {tuple(video.shape)}."
            )
        # Reuse the validated native-camera conversion, passing the supplied
        # policy-frame count rather than the smaller Wan latent-frame count.
        explicit = self._explicit_camera_video(video, int(video.shape[3]))
        return [explicit[:, camera] for camera in range(self.num_cameras)]

    def _independent_camera_views(
        self, camera_videos: Sequence[torch.Tensor], rgb_indices: Sequence[int]
    ) -> list[torch.Tensor]:
        """Run identical temporal view sets independently, optionally in chunks.

        Cameras occupy only Omega's batch dimension, so chunking changes peak
        memory without changing any camera's temporal attention set or target
        order.  ``0`` preserves the established all-cameras-at-once path.
        """
        indices = tuple(int(index) for index in rgb_indices)
        if not indices:
            raise ValueError("VGGT temporal view selection must be non-empty.")
        if not camera_videos:
            raise ValueError("VGGT temporal encoding requires at least one camera.")
        batch_size = int(camera_videos[0].shape[0])
        camera_chunk_size = self.temporal_camera_chunk_size or len(camera_videos)
        outputs: list[torch.Tensor] = []
        for start in range(0, len(camera_videos), camera_chunk_size):
            camera_chunk = camera_videos[start : start + camera_chunk_size]
            processed = [
                torch.stack(
                    [
                        self._preprocess_frame(camera_video[:, :, index])
                        for index in indices
                    ],
                    dim=1,
                )
                for camera_video in camera_chunk
            ]
            proc = torch.cat(processed, dim=0)
            bank = self._aggregator_layer_grids(proc, self.feature_layers)
            merged = self._merge_layer_bank(bank, dim=2)
            outputs.extend(
                torch.split(
                    merged,
                    [batch_size] * len(camera_chunk),
                    dim=0,
                )
            )
        return outputs

    def _encode_independent_temporal(
        self, video: torch.Tensor, f: int, h: int, w: int
    ) -> torch.Tensor:
        """Treat time as Omega views while keeping the two cameras independent."""
        groups = self._vae_rgb_blocks(f)
        max_index = max(index for group in groups for index in group)
        camera_videos = self._temporal_camera_streams(video)
        supplied_frames = int(camera_videos[0].shape[2])
        if max_index >= supplied_frames:
            raise ValueError(
                f"temporal_mode={self.temporal_mode!r} needs RGB index {max_index}, "
                f"but the clip has T={supplied_frames}."
            )
        per_camera_targets: list[list[torch.Tensor]] = [[] for _ in camera_videos]

        if self.temporal_mode == "whole_window":
            view_features = self._independent_camera_views(
                camera_videos, range(max_index + 1)
            )
            for camera_index, views in enumerate(view_features):
                per_camera_targets[camera_index] = self._whole_window_readout(
                    views, groups
                )
        else:
            current = self._independent_camera_views(
                camera_videos,
                [0] * self.current_repeat_views,
            )
            for camera_index, views in enumerate(current):
                per_camera_targets[camera_index].append(views.mean(dim=1))
            for group in groups[1:]:
                if self.temporal_mode == "vae_block":
                    rgb_indices = group
                    selected_slice = slice(None)
                elif self.temporal_mode == "static_block_last":
                    # The block's last frame alone, repeated exactly like slot 0: a static clip.
                    rgb_indices = [group[-1]] * self.current_repeat_views
                    selected_slice = slice(None)
                else:
                    rgb_indices = range(group[-1] + 1)
                    selected_slice = slice(group[0], group[-1] + 1)
                view_features = self._independent_camera_views(
                    camera_videos, rgb_indices
                )
                for camera_index, views in enumerate(view_features):
                    per_camera_targets[camera_index].append(
                        views[:, selected_slice].mean(dim=1)
                    )

        frame_grids = [
            self._assemble_cameras(
                [
                    per_camera_targets[camera_index][latent_index]
                    for camera_index in range(len(camera_videos))
                ],
                h,
                w,
            )
            for latent_index in range(f)
        ]
        return self._grids_to_tokens(frame_grids, h, w)

    def _encode_per_frame_block_mean(
        self,
        video: torch.Tensor,
        f: int,
        h: int,
        w: int,
    ) -> torch.Tensor:
        """Average independent multi-camera Omega targets inside each Wan block."""
        groups = self._vae_rgb_blocks(f)
        max_index = max(index for group in groups for index in group)
        if max_index >= int(video.shape[2]):
            raise ValueError(
                f"VGGT block-mean targets need RGB index {max_index}, but the "
                f"clip has T={video.shape[2]}."
            )
        frame_grids = []
        for group in groups:
            grids = [
                self._frame_patch_grid(video[:, :, rgb_index], h, w)
                for rgb_index in group
            ]
            frame_grids.append(torch.stack(grids, dim=0).mean(dim=0))
        return self._grids_to_tokens(frame_grids, h, w)

    @torch.no_grad()
    def encode_current_state(
        self,
        input_image: torch.Tensor,
        video_meta: dict,
    ) -> torch.Tensor:
        """Encode slot 0 with the same geometry or temporal view contract."""
        if input_image.ndim != 4 or int(input_image.shape[1]) != 3:
            raise ValueError(
                "Current VGGT input must be [B,3,H,W], got "
                f"{tuple(input_image.shape)}."
            )
        repeats = (
            self.current_repeat_views
            if self.temporal_mode in _INDEPENDENT_TEMPORAL_MODES
            else 1
        )
        video = input_image.unsqueeze(2).expand(-1, -1, repeats, -1, -1)
        return self.encode({self.video_key: video}, video_meta)

    def _whole_window_readout(
        self, views: torch.Tensor, groups: Sequence[Sequence[int]]
    ) -> list[torch.Tensor]:
        """Reduce globally contextualized RGB-view grids to Wan latent slots."""
        if views.ndim != 5:
            raise ValueError(
                "VGGT whole-window views must be [B,T,D,H,W], got "
                f"{tuple(views.shape)}."
            )
        if not groups:
            raise ValueError("VGGT whole-window readout requires latent groups.")
        max_index = max(int(index) for group in groups for index in group)
        if max_index >= int(views.shape[1]):
            raise ValueError(
                f"VGGT whole-window readout needs view {max_index}, but only "
                f"{views.shape[1]} views are available."
            )

        if self.temporal_readout == "block_first":
            return [views[:, int(group[0])] for group in groups]
        if self.temporal_readout == "block_mean":
            return [
                views[:, [int(index) for index in group]].mean(dim=1)
                for group in groups
            ]

        volume = rearrange(views, "b t d h w -> b d t h w")
        resized = F.interpolate(
            volume.float(),
            size=(len(groups), int(volume.shape[-2]), int(volume.shape[-1])),
            mode="trilinear",
            align_corners=False,
        ).to(volume.dtype)
        return [resized[:, :, latent_index] for latent_index in range(len(groups))]

    def _encode_per_clip(self, frames: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Run one temporally joint Omega pass and restore ``(f,h,w)`` tokens.

        Time is folded into Omega's view axis in time-major, camera-minor order:
        ``[t0_cam0, t0_cam1, ..., t1_cam0, ...]``. Omega therefore retains its
        ordinary multi-view processing while gaining cross-frame interaction.
        The returned view features are assembled back into one latent grid per
        time step before the standard ``(f h w)`` flatten.
        """

        if frames.ndim != 5:
            raise ValueError(
                f"VGGT per-clip frames must be [B,3,F,H,W], got {tuple(frames.shape)}."
            )
        f = int(frames.shape[2])
        if f <= 0:
            raise ValueError("VGGT per-clip mode requires at least one frame.")

        if self.multicam == "whole":
            proc = torch.stack(
                [self._preprocess_frame(frames[:, :, t]) for t in range(f)],
                dim=1,
            )
            layer_views = self._aggregator_layer_grids(proc, self.feature_layers)
            layer_grids = {
                layer: torch.stack(
                    [
                        F.interpolate(
                            views[:, t].float(),
                            size=(int(h), int(w)),
                            mode="bilinear",
                            align_corners=False,
                        ).to(views.dtype)
                        for t in range(f)
                    ],
                    dim=1,
                )
                for layer, views in layer_views.items()
            }
        else:
            cameras_by_time = [self._split_cameras(frames[:, :, t]) for t in range(f)]
            num_cameras = len(cameras_by_time[0])
            if any(len(cameras) != num_cameras for cameras in cameras_by_time):
                raise RuntimeError(
                    "VGGT per-clip camera count changed across time steps."
                )
            proc = torch.stack(
                [
                    self._preprocess_frame(camera)
                    for cameras in cameras_by_time
                    for camera in cameras
                ],
                dim=1,
            )
            layer_views = self._aggregator_layer_grids(proc, self.feature_layers)
            layer_grids = {
                layer: torch.stack(
                    [
                        self._assemble_cameras(
                            [
                                views[:, t * num_cameras + camera_idx]
                                for camera_idx in range(num_cameras)
                            ],
                            h,
                            w,
                        )
                        for t in range(f)
                    ],
                    dim=1,
                )
                for layer, views in layer_views.items()
            }

        merged = self._merge_layer_bank(layer_grids, dim=2)
        return self._grids_to_tokens([merged[:, t] for t in range(f)], h, w)

    def _encode_from_layer_cache(
        self, frames: torch.Tensor, h: int, w: int
    ) -> torch.Tensor:
        from vr4wam.research.injection.teachers.vggt_layer_cache import (
            frame_group_sha256,
        )

        if (int(h), int(w)) != self.cache_grid_size:
            raise ValueError(
                f"VGGT cache was built for DiT token grid {self.cache_grid_size}, got {(h, w)}."
            )
        cache = self._ensure_grid_cache()
        unique_layers = tuple(dict.fromkeys(self.feature_layers))
        frame_grids = []
        for t in range(int(frames.shape[2])):
            rows = {layer: [] for layer in unique_layers}
            for b in range(int(frames.shape[0])):
                key = frame_group_sha256(frames[b, :, t])
                bank = cache.get(key, unique_layers)
                if bank is None:
                    raise KeyError(
                        f"VGGT layer cache miss for frame-group key={key} at batch={b}, "
                        f"latent_frame={t}. Cache misses are fatal; rebuild the cache."
                    )
                for layer in unique_layers:
                    rows[layer].append(bank[layer])
            bank_device = {
                # Preserve the fp16 cache value on device. The REPA coupling
                # converts z_phi to fp32 for cosine; casting through the bf16
                # backbone dtype here would throw away fp16's extra mantissa.
                layer: torch.stack(rows[layer], dim=0).to(
                    device=self._effective_device()
                )
                for layer in unique_layers
            }
            frame_grids.append(self._merge_layer_bank(bank_device, dim=1))
        return self._grids_to_tokens(frame_grids, h, w)

    def _frame_layer_bank(
        self, frame: torch.Tensor, h: int, w: int, layers: Sequence[int]
    ) -> dict[int, torch.Tensor]:
        """Run one multi-view frame group and return aligned grids by layer."""

        self._ensure_loaded()
        requested = tuple(dict.fromkeys(int(x) for x in layers))
        if self.multicam == "whole":
            bank = self._aggregator_layer_grids(
                self._preprocess_frame(frame).unsqueeze(1), requested
            )
            return {layer: bank[layer][:, 0] for layer in requested}

        if frame.ndim == 4:
            cams = self._split_cameras(frame)
        elif frame.ndim == 5:
            if int(frame.shape[1]) != self.num_cameras or int(frame.shape[2]) != 3:
                raise ValueError(
                    "Explicit VGGT camera frame must be [B,N,3,H,W] with "
                    f"N={self.num_cameras}; got {tuple(frame.shape)}."
                )
            cams = [frame[:, camera] for camera in range(self.num_cameras)]
        else:
            raise ValueError(
                "VGGT frame must be a mosaic [B,3,H,W] or explicit cameras "
                f"[B,N,3,H,W], got {tuple(frame.shape)}."
            )
        n = len(cams)
        proc = torch.stack([self._preprocess_frame(c) for c in cams], dim=1)
        view_bank = self._aggregator_layer_grids(proc, requested)
        return {
            layer: self._assemble_cameras(
                [grids[:, camera_idx] for camera_idx in range(n)], h, w
            )
            for layer, grids in view_bank.items()
        }

    def _frame_patch_grid(self, frame, h, w):
        """One latent-frame's (concat) image -> ``[B, 2*embed_dim, h, w]``.

        Feed the cameras as VGGT **views** (S) in ONE aggregator pass so cross-view
        global attention does real 3D, then assemble per-camera onto the latent grid.

        - ``multicam='per_camera'`` (recommended for VGGT): split the concat into
          the cameras → S views in one pass → interp each view to its latent slice.
          NOTE this differs from DINOv2/SigLIP per_camera (independent single-view
          passes) — for VGGT the cameras ARE the multi-view set.
        - ``multicam='whole'``: single-view (S=1) on the concat (degenerate for
          VGGT — no cross-view); the caller resamples ``(ph,pw) -> (h,w)``.
        """
        bank = self._frame_layer_bank(frame, h, w, self.feature_layers)
        return self._merge_layer_bank(bank, dim=1)
