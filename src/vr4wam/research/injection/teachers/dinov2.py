# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""DINOv2 frozen teacher ``Φ`` for the REPA / injection scaffold.

:class:`DINOv2Teacher` wraps a frozen `DINOv2 <https://github.com/facebookresearch/dinov2>`_
ViT and turns the raw RGB ``sample['video']`` ``[B, 3, T, H, W]`` into per-latent
patch features ``z_Φ`` ``[B, f*h*w, out_dim]`` aligned with the MoT video tokens
(``(f h w)`` flattened order).

DINOv2 is the validated semantic teacher in AGRA (DINOv2 > SigLIP); its model
classes already ship in the repo-pinned ``transformers==4.49.0``
(``Dinov2Model``), so loading it needs **no dependency bump**: the pinned
environment and the Docker training image stay unchanged.

The established REPA path remains frozen and runs under ``torch.no_grad``.  The
explicit action-representation variant can opt into ``trainable=True`` and use
``encode_trainable`` for the current-frame route; cached features are disabled in
that mode.

Pipeline:

1. **Frame selection** (pure geometry, no backbone) — pick, for each of the ``f``
   latent frames, the *first* RGB frame in its VAE temporal bin
   (1+4k: ``idx(0)=0``; ``idx(t)=1+4*(t-1)`` for ``t>=1``) -> ``[B, 3, f, H, W]``.
2. **Backbone** — resize each selected frame to ``input_size`` and run frozen
   DINOv2, take the patch tokens (dropping CLS / register tokens), and reshape to
   the ViT patch grid ``[B, d, ph, pw]``.
3. **Resample + flatten** (pure geometry, no backbone) — bilinearly interpolate
   each per-frame patch grid to the latent ``(h, w)`` and flatten over
   ``(f h w)`` -> ``[B, f*h*w, out_dim]``.

The pure-geometry steps (1 and 3) are factored into :meth:`select_rgb_frame_indices`
/ :meth:`_select_rgb_frames` and :meth:`_grids_to_tokens`, and the whole pipeline
is driven through :meth:`_encode_with_backbone` which takes the per-frame backbone
as a *callable* — so the frame mapping, interpolation, and ``(f h w)`` ordering
are unit-testable with a mock backbone (no DINOv2 weights needed).

``multicam="whole"`` runs DINOv2 once on the full concatenated multi-camera frame.
``multicam="per_camera"`` splits the concatenated frame into the individual
cameras (by ``num_cameras`` + ``camera_layout``), preprocesses each crop
independently, and re-assembles the per-camera patch grids onto the latent grid —
matching the video latent's camera layout
(a horizontal 2-cam concat -> cam0 on grid cols ``[0:w/2]``, cam1 ``[w/2:w]``).
RoboTwin's non-uniform 3-cam layout is represented as one top camera over two
half-width wrist cameras. Because those crops have different spatial sizes, the
teacher batches them by crop shape before restoring frame/camera order.

The default ``resize_mode="stretch"`` preserves the historical square-resize
contract exactly. ``resize_mode="letterbox"`` is an explicit ablation that keeps
each camera crop's aspect ratio, scales its long edge to ``input_size``, and
center-pads the short edge with the teacher's normalization mean.
``resize_mode="native_balanced"`` instead resizes directly to a rectangular,
patch-aligned canvas with approximately the same token budget as the historical
square input. It preserves image geometry without padding away teacher capacity.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.base import Teacher
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

# ImageNet-1k normalization (DINOv2's default preprocessing statistics).
_IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
_FRAME_TARGET_MODES = ("block_first", "block_last", "block_mean")


@register_teacher("dinov2")
class DINOv2Teacher(Teacher):
    """DINOv2 ViT feature encoder, frozen by default.

    Args:
        model_id: HuggingFace model id OR a local directory of the DINOv2
            checkpoint (config.json + model.safetensors). DINOv2 is **not** gated.
            On an offline node (no internet), pass a *local staged path*: a HF id
            triggers a hub download that will fail without network.
        out_dim: Teacher feature width ``d`` (DINOv2 ViT-L/14 hidden size = 1024).
            Validated against the backbone hidden size on :meth:`load`.
        input_size: Square side the concatenated frame is resized to before the
            backbone (must be a multiple of the ViT patch size, here 14).
        multicam: ``"whole"`` runs DINOv2 once on the full concatenated frame
            (squished to a square). ``"per_camera"`` splits into ``num_cameras``
            cameras (by ``camera_layout``), applies ``resize_mode`` independently,
            and re-assembles the patch grids onto the latent grid.
        num_cameras: number of cameras concatenated in ``sample['video']`` (only
            used for ``per_camera``; LIBERO 2cam horizontal -> 2).
        camera_layout: how cameras are concatenated — ``"horizontal"`` (split
            width), ``"vertical"`` (split height), or ``"robotwin"`` (one
            top camera over two half-width wrist cameras).
        image_mean / image_std: Per-channel normalization applied to the
            ``[0, 1]`` RGB before the backbone (defaults to ImageNet-1k stats).
        resize_mode: ``"stretch"`` (historical behavior) directly resizes each
            crop to a square. ``"letterbox"`` preserves aspect ratio and
            center-pads to a square. ``"native_balanced"`` directly resizes to
            a patch-aligned rectangle that preserves aspect ratio while keeping
            the square input's approximate patch-token budget.
        letterbox_value: Pixel-space RGB fill used by ``"letterbox"``. ``None``
            uses ``image_mean``, making the normalized border exactly zero.
        input_range: range of ``sample['video']`` — ``"minus_one_one"`` (``[-1, 1]``,
            the VR4WAM/VAE dataset range, the default) or ``"zero_one"`` (``[0, 1]``).
            The frame is mapped to ``[0, 1]`` before ImageNet normalization. The
            VR4WAM dataset normalizes video with ``Normalize(mean=0.5, std=0.5)``
            → ``[-1, 1]``, so the default is correct for training; a HF image
            processor pipeline that yields ``[0, 1]`` would use ``"zero_one"``.
        num_register_tokens: Number of register tokens dropped (alongside the CLS
            token) before reshaping to the patch grid. ``None`` (default) infers
            it from the backbone config (standard DINOv2 -> 0; -with-registers -> 4).
        video_key: Sample key supplying RGB. The default ``"video"`` keeps the
            historical mosaic contract. An opt-in six-dimensional payload must
            be uint8 ``[B,N,3,f,H,W]`` with one already-latent-aligned stream per
            camera; it is accepted only with ``multicam="per_camera"``.
        patch_size: ViT patch size (DINOv2 ViT-*/14 -> 14). Used to derive the
            patch grid and validate ``input_size``.
        device / dtype: Target device / dtype for the backbone and features.
    """

    _supports_native_balanced = False
    _supports_non_video_cache_source = False

    def __init__(
        self,
        model_id: str = "facebook/dinov2-large",
        out_dim: int = 1024,
        input_size: int = 224,
        multicam: str = "whole",
        num_cameras: int = 1,
        camera_layout: str = "horizontal",
        image_mean: Sequence[float] = _IMAGENET_MEAN,
        image_std: Sequence[float] = _IMAGENET_STD,
        resize_mode: str = "stretch",
        letterbox_value: Optional[Sequence[float]] = None,
        input_range: str = "minus_one_one",
        num_register_tokens: Optional[int] = None,
        video_key: str = "video",
        patch_size: int = 14,
        cache_dir: Optional[str] = None,
        cache_mode: str = "off",
        cache_strict: bool = False,
        cache_allow_missing_teacher_specific: bool = False,
        frame_target_mode: str = "block_first",
        intermediate_layers: Optional[Sequence[int]] = None,
        trainable: bool = False,
        gradient_checkpointing: bool = False,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__(out_dim=out_dim)
        if multicam not in ("whole", "per_camera"):
            raise ValueError(
                f"`multicam` must be 'whole' or 'per_camera', got {multicam!r}."
            )
        if multicam == "per_camera":
            if int(num_cameras) < 2:
                raise ValueError(
                    "multicam='per_camera' requires num_cameras>=2 (got "
                    f"{num_cameras}); use 'whole' for a single concatenated frame."
                )
            if camera_layout not in ("horizontal", "vertical", "robotwin"):
                raise NotImplementedError(
                    f"per_camera camera_layout={camera_layout!r} not implemented "
                    "(expected 'horizontal', 'vertical', or 'robotwin')."
                )
            if camera_layout == "robotwin" and int(num_cameras) != 3:
                raise ValueError(
                    "camera_layout='robotwin' requires num_cameras=3 "
                    f"(got {num_cameras})."
                )
        if input_size % patch_size != 0:
            raise ValueError(
                f"`input_size`={input_size} must be a multiple of patch_size={patch_size}."
            )
        if input_range not in ("minus_one_one", "zero_one"):
            raise ValueError(
                f"`input_range` must be 'minus_one_one' or 'zero_one', got {input_range!r}."
            )
        if resize_mode not in ("stretch", "letterbox", "native_balanced"):
            raise ValueError(
                "`resize_mode` must be 'stretch', 'letterbox', or "
                f"'native_balanced', got {resize_mode!r}."
            )
        if resize_mode == "native_balanced" and not self._supports_native_balanced:
            raise ValueError(
                f"{type(self).__name__} does not support resize_mode='native_balanced'; "
                "the rectangular path is validated only for DINOv3 and VGGT-Omega."
            )
        if len(image_mean) != 3 or len(image_std) != 3:
            raise ValueError("`image_mean` and `image_std` must each contain 3 values.")
        if letterbox_value is None:
            letterbox_value = image_mean
        if len(letterbox_value) != 3:
            raise ValueError("`letterbox_value` must contain 3 RGB values.")
        if any(
            not math.isfinite(float(value)) or float(value) < 0.0 or float(value) > 1.0
            for value in letterbox_value
        ):
            raise ValueError(
                "`letterbox_value` must contain finite pixel-space values in [0, 1]."
            )
        if cache_mode not in ("off", "read"):
            raise ValueError(
                f"`cache_mode` must be 'off' or 'read', got {cache_mode!r}."
            )
        if cache_mode == "read" and not cache_dir:
            raise ValueError(
                "`cache_mode='read'` requires `cache_dir` (the precomputed teacher grid "
                "a prebuilt teacher cache; the released configs encode online)."
            )
        if cache_strict and cache_mode != "read":
            raise ValueError("`cache_strict=true` requires `cache_mode='read'`.")
        if cache_allow_missing_teacher_specific and cache_mode != "read":
            raise ValueError(
                "`cache_allow_missing_teacher_specific=true` requires "
                "`cache_mode='read'`."
            )
        if trainable and cache_mode != "off":
            raise ValueError("A trainable DINOv2 backbone requires cache_mode='off'.")
        if gradient_checkpointing and not trainable:
            raise ValueError(
                "DINOv2 gradient checkpointing is only valid for a trainable backbone."
            )
        frame_target_mode = str(frame_target_mode).lower()
        if frame_target_mode not in _FRAME_TARGET_MODES:
            raise ValueError(
                f"`frame_target_mode` must be one of {_FRAME_TARGET_MODES}, "
                f"got {frame_target_mode!r}."
            )
        video_key = str(video_key)
        if not video_key:
            raise ValueError("`video_key` must be a non-empty sample key.")
        if video_key not in {"video", "teacher_video_native"}:
            raise ValueError(
                "DINO video_key='video' is required for a 5D Wan RGB timeline; "
                "'teacher_video_native' is the only other validated source and must "
                "be 6D latent-aligned camera RGB. "
                f"Got {video_key!r}; a custom 5D timeline needs an explicit raw-index "
                "mapping and cannot reuse the Wan [0,1,5,...] anchors."
            )
        if frame_target_mode != "block_first" and video_key != "video":
            raise ValueError(
                "Non-default DINO frame targets require video_key='video' so RGB "
                "indices follow the Wan 1+4k temporal contract."
            )
        if (
            cache_mode == "read"
            and video_key != "video"
            and not self._supports_non_video_cache_source
        ):
            raise ValueError(
                "DINO grid-cache read supports only video_key='video'; the existing "
                "cache is keyed from transformed Wan video crops, not native-camera RGB."
            )

        self.model_id = str(model_id)
        self.video_key = video_key
        self.input_range = str(input_range)
        self.input_size = int(input_size)
        self.resize_mode = str(resize_mode)
        self.multicam = str(multicam)
        self.num_cameras = int(num_cameras)
        self.camera_layout = str(camera_layout)
        self.patch_size = int(patch_size)
        self.num_register_tokens = num_register_tokens
        # Content-addressed grid cache (REPA precompute → train memoization). When
        # cache_mode='read', `_encode` gathers per-crop grids from `cache_dir` instead
        # of running the backbone (built lazily; see `grid_cache.py`).
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.cache_mode = str(cache_mode)
        self.cache_strict = bool(cache_strict)
        self.cache_allow_missing_teacher_specific = bool(
            cache_allow_missing_teacher_specific
        )
        self.frame_target_mode = frame_target_mode
        if intermediate_layers is None:
            self.intermediate_layers: tuple[int, ...] = ()
        else:
            self.intermediate_layers = tuple(int(layer) for layer in intermediate_layers)
            if (
                not self.intermediate_layers
                or any(layer < 0 for layer in self.intermediate_layers)
                or tuple(sorted(set(self.intermediate_layers)))
                != self.intermediate_layers
            ):
                raise ValueError(
                    "DINOv2 intermediate_layers must be non-empty, unique, "
                    "non-negative, and strictly increasing."
                )
        self.trainable = bool(trainable)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self._grid_cache = None  # type: ignore[assignment]  # GridCache, lazily built

        # Normalization buffers, registered so .to(device/dtype) moves them with
        # the module. Shape [1, 3, 1, 1] for broadcasting over [N, 3, H, W].
        self.register_buffer(
            "image_mean",
            torch.tensor(list(image_mean), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor(list(image_std), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "letterbox_value",
            torch.tensor(list(letterbox_value), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        # Resolve target device/dtype but DO NOT load weights here — loading is
        # lazy (first encode or explicit .load()) so importing this module never
        # downloads DINOv2.
        self._target_device = torch.device(device) if device is not None else None
        self._target_dtype = dtype
        self.backbone: Optional[nn.Module] = None

    # ------------------------------------------------------------------ #
    # Lazy backbone loading                                              #
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Lazily load the DINOv2 backbone (idempotent).

        DINOv2 ships in the pinned ``transformers==4.49.0`` (``Dinov2Model``) and is
        not gated, so the usual failure mode on an offline machine is simply that the
        weights are not staged locally (no internet access) — the
        error below points at passing a local staged path for ``model_id``.
        """
        if self.backbone is not None:
            return
        try:
            from transformers import AutoModel
        except Exception as exc:  # pragma: no cover - import-time env issue
            raise ImportError(
                "Could not import `transformers.AutoModel` to load DINOv2."
            ) from exc

        try:
            backbone = AutoModel.from_pretrained(self.model_id)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load DINOv2 backbone '{self.model_id}'. DINOv2 is NOT "
                "gated and ships in transformers==4.49.0, so this is almost always a "
                "missing-weights/offline issue: on a machine without internet "
                "access, a HuggingFace id triggers a hub download that fails. "
                "Stage the checkpoint (config.json + model.safetensors + "
                "preprocessor_config.json) to a local dir and pass that path as "
                "`model_id`. Original error above."
            ) from exc

        # The established teacher path remains frozen by default. The explicit
        # action-representation variant fine-tunes the same online backbone;
        # VR4WAMFutureState switches that variant to train mode so HuggingFace
        # gradient checkpointing is active during the joint update.
        backbone.eval()
        backbone.requires_grad_(self.trainable)
        if self.gradient_checkpointing:
            enable_checkpointing = getattr(
                backbone, "gradient_checkpointing_enable", None
            )
            if not callable(enable_checkpointing):
                raise TypeError(
                    "The selected DINOv2 backbone does not support gradient "
                    "checkpointing."
                )
            enable_checkpointing()
        # Place the backbone where this module currently lives. `build_injection`
        # calls `injection.to(model.device, model.torch_dtype)` *before* the lazy
        # load, so the registered buffers already reflect the target placement;
        # fall back to those when no explicit device/dtype was configured.
        backbone = backbone.to(
            device=self._effective_device(), dtype=self._effective_dtype()
        )
        self.backbone = backbone

        # Validate / infer the teacher width and register-token count once.
        cfg = getattr(backbone, "config", None)
        hidden_size = getattr(cfg, "hidden_size", None)
        expected_width = (
            int(hidden_size) * len(self.intermediate_layers)
            if hidden_size is not None and self.intermediate_layers
            else hidden_size
        )
        if expected_width is not None and int(expected_width) != int(self.out_dim):
            raise ValueError(
                f"DINOv2 selected hidden width={expected_width} != configured out_dim="
                f"{self.out_dim}; set the coupling/teacher out_dim to match."
            )
        num_hidden_layers = getattr(cfg, "num_hidden_layers", None)
        if (
            num_hidden_layers is not None
            and self.intermediate_layers
            and self.intermediate_layers[-1] >= int(num_hidden_layers)
        ):
            raise ValueError(
                "DINOv2 intermediate layer index is outside the backbone: "
                f"layers={self.intermediate_layers}, depth={num_hidden_layers}."
            )
        if self.num_register_tokens is None:
            self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0) or 0)
        logger.info(
            "Loaded %s DINOv2 teacher '%s' (out_dim=%d, input_size=%d, "
            "patch_size=%d, register_tokens=%d, multicam=%s).",
            "trainable" if self.trainable else "frozen",
            self.model_id,
            self.out_dim,
            self.input_size,
            self.patch_size,
            int(self.num_register_tokens),
            self.multicam,
        )

    def _ensure_loaded(self) -> None:
        if self.backbone is None:
            self.load()

    def _effective_device(self) -> torch.device:
        """Device the backbone should live on: explicit override else buffer device."""
        if self._target_device is not None:
            return self._target_device
        return self.image_mean.device

    def _effective_dtype(self) -> torch.dtype:
        """Compute dtype for the backbone: explicit override else buffer dtype."""
        if self._target_dtype is not None:
            return self._target_dtype
        return self.image_mean.dtype

    # ------------------------------------------------------------------ #
    # Pure geometry (no backbone) — unit-testable                        #
    # ------------------------------------------------------------------ #
    @staticmethod
    def select_rgb_frame_indices(num_latent_frames: int) -> List[int]:
        """RGB indices of the *first* frame in each VAE latent bin (1+4k mapping).

        Latent frame 0 <- RGB index 0; latent frame ``t>=1`` <- RGB ``1+4*(t-1)``.
        Pure function — no tensors, no backbone — so the temporal mapping is
        directly unit-testable.
        """
        if num_latent_frames <= 0:
            raise ValueError(
                f"`num_latent_frames` must be > 0, got {num_latent_frames}."
            )
        return [0 if t == 0 else 1 + 4 * (t - 1) for t in range(int(num_latent_frames))]

    def _select_rgb_frames(
        self, video: torch.Tensor, num_latent_frames: int
    ) -> torch.Tensor:
        """Gather the per-latent-bin first RGB frame: ``[B,3,T,H,W] -> [B,3,f,H,W]``."""
        idx = self.select_rgb_frame_indices(num_latent_frames)
        num_rgb = video.shape[2]
        max_idx = max(idx)
        if max_idx >= num_rgb:
            raise ValueError(
                f"Latent grid has f={num_latent_frames} frames needing RGB index "
                f"{max_idx}, but sample['video'] only has T={num_rgb} frames "
                f"(needs T >= {max_idx + 1}; the released pipeline supplies the full "
                "1 + 4*(f-1) frames)."
            )
        index = torch.as_tensor(idx, device=video.device, dtype=torch.long)
        return video.index_select(dim=2, index=index)

    @staticmethod
    def _latent_frame_indices(
        video_meta: dict, num_latent_frames: int
    ) -> Tuple[int, ...]:
        """Validate an internal request for a subset of independent frame targets."""
        requested = video_meta.get("_teacher_latent_frame_indices")
        if requested is None:
            return tuple(range(num_latent_frames))
        try:
            selected = tuple(int(index) for index in requested)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "_teacher_latent_frame_indices must be an iterable of integers."
            ) from exc
        if not selected:
            raise ValueError("_teacher_latent_frame_indices must be non-empty.")
        if tuple(sorted(set(selected))) != selected:
            raise ValueError(
                "_teacher_latent_frame_indices must be unique and strictly increasing."
            )
        if selected[0] < 0 or selected[-1] >= num_latent_frames:
            raise ValueError(
                "_teacher_latent_frame_indices contains an index outside "
                f"[0,{num_latent_frames - 1}]: {selected}."
            )
        return selected

    @staticmethod
    def _restore_latent_frame_tokens(
        compact_tokens: torch.Tensor,
        selected: Sequence[int],
        num_latent_frames: int,
        h: int,
        w: int,
    ) -> torch.Tensor:
        """Restore sparse frame targets to the full ``(f h w)`` token layout."""
        selected = tuple(int(index) for index in selected)
        tokens_per_frame = int(h) * int(w)
        expected_tokens = len(selected) * tokens_per_frame
        if compact_tokens.ndim != 3 or int(compact_tokens.shape[1]) != expected_tokens:
            raise ValueError(
                "Sparse teacher tokens have an incompatible shape: expected "
                f"[B,{expected_tokens},D], got {tuple(compact_tokens.shape)}."
            )
        if selected == tuple(range(num_latent_frames)):
            return compact_tokens
        compact = compact_tokens.reshape(
            compact_tokens.shape[0],
            len(selected),
            tokens_per_frame,
            compact_tokens.shape[2],
        )
        restored = compact_tokens.new_zeros(
            compact_tokens.shape[0],
            int(num_latent_frames),
            tokens_per_frame,
            compact_tokens.shape[2],
        )
        restored[:, list(selected)] = compact
        return restored.reshape(
            compact_tokens.shape[0],
            int(num_latent_frames) * tokens_per_frame,
            compact_tokens.shape[2],
        ).contiguous()

    def _grids_to_tokens(
        self, per_frame_grids: Sequence[torch.Tensor], h: int, w: int
    ) -> torch.Tensor:
        """Resample per-frame patch grids to ``(h, w)`` and flatten over ``(f h w)``.

        Args:
            per_frame_grids: length-``f`` sequence of patch-grid feature maps,
                each ``[B, d, ph, pw]`` (the DINOv2 patch grid for one frame).
            h, w: target latent grid height / width.

        Returns:
            ``z_Φ`` of shape ``[B, f*h*w, d]`` in ``(f h w)`` flattened order.

        Pure geometry: no backbone call, so the interpolation + ``(f h w)``
        ordering is unit-testable with mock grids.
        """
        if len(per_frame_grids) == 0:
            raise ValueError("`per_frame_grids` must be non-empty.")
        resampled = []
        for grid in per_frame_grids:
            if grid.ndim != 4:
                raise ValueError(
                    f"Each per-frame grid must be [B, d, ph, pw]; got {tuple(grid.shape)}."
                )
            # bilinear interp from the ViT patch grid (ph, pw) to the latent (h, w).
            grid_hw = F.interpolate(
                grid.float(),
                size=(int(h), int(w)),
                mode="bilinear",
                align_corners=False,
            ).to(grid.dtype)
            resampled.append(grid_hw)
        # [B, d, f, h, w] -> [B, (f h w), d] so token order is (f h w) flattened,
        # matching the video expert's `rearrange(x, "b c f h w -> b (f h w) c")`.
        stacked = torch.stack(resampled, dim=2)
        return rearrange(stacked, "b d f h w -> b (f h w) d").contiguous()

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        """Return a no-resize patch canvas for per-camera feature compression.

        This contract is intentionally limited to layouts where equal-sized ViT
        patch grids tile without interpolation. RoboTwin's asymmetric 3-camera
        mosaic needs an explicit per-view payload and therefore fails closed.
        """
        num_frames = int(num_frames)
        if num_frames <= 0:
            raise ValueError("num_frames must be positive.")
        if self.resize_mode not in {"stretch", "letterbox"}:
            raise ValueError(
                "DINOv2 native feature compression currently supports only "
                "square stretch/letterbox preprocessing."
            )
        patch_h = self.input_size // self.patch_size
        patch_w = self.input_size // self.patch_size
        if self.multicam == "whole":
            return num_frames, patch_h, patch_w
        if self.camera_layout == "horizontal":
            return num_frames, patch_h, patch_w * self.num_cameras
        if self.camera_layout == "vertical":
            return num_frames, patch_h * self.num_cameras, patch_w
        raise NotImplementedError(
            "Native-grid feature compression does not support the asymmetric "
            "RoboTwin camera canvas."
        )

    @torch.no_grad()
    def encode_current_state(
        self,
        input_image: torch.Tensor,
        video_meta: dict,
    ) -> torch.Tensor:
        """Encode the policy observation with the same target contract as slot 0.

        Per-frame teachers need only the current RGB frame. Clip teachers override
        this method when their current-state contract repeats the frame into a
        static clip. Keeping the entry point on the teacher prevents policy
        training and policy inference from silently constructing different slot-0
        targets.
        """
        if input_image.ndim != 4 or int(input_image.shape[1]) != 3:
            raise ValueError(
                "Current teacher input must be [B,3,H,W], got "
                f"{tuple(input_image.shape)}."
            )
        return self.encode(
            {self.video_key: input_image.unsqueeze(2)},
            video_meta,
        )

    def _encode_with_backbone(
        self,
        video: torch.Tensor,
        video_meta: dict,
        frames_to_grids: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Run the full pipeline with a *batched* backbone over all frames (+cameras).

        ``frames_to_grids`` maps a STACK of same-size selected frames/cameras
        ``[N, 3, H, W]`` (raw RGB, pre-normalization) to their patch grids
        ``[N, d, ph, pw]``. Inputs are grouped by crop shape, so uniform layouts
        use one backbone call while RoboTwin uses one call for top views and one
        for wrist views instead of a per-frame Python loop.
        A ViT forward is independent across the batch (no BatchNorm; attention is
        within-image; the frozen backbone is in ``.eval()`` so no dropout), so the
        per-frame/per-camera features are numerically identical to looping — just
        far faster (1 large-batch launch vs ``f*num_cameras`` tiny launches). The
        backbone is factored out as a callable so frame selection / interpolation /
        ``(f h w)`` flatten stay pure and testable with a mock.
        """
        f, h, w = (int(x) for x in video_meta["grid_size"])
        if self.frame_target_mode != "block_first":
            return self._encode_grouped_frame_targets(video, f, h, w, frames_to_grids)

        # 1) Collect every per-backbone-call input, in a fixed (frame, then camera)
        #    order — `whole`: f frames; `per_camera`: f*num_cameras camera crops.
        if video.ndim == 5:
            if int(video.shape[1]) != 3:
                raise ValueError(
                    f"sample[{self.video_key!r}] must have C=3, got "
                    f"{tuple(video.shape)}."
                )
            frames = self._select_rgb_frames(video, f)  # [B, 3, f, H, W]
            if self.multicam == "whole":
                per_call = [frames[:, :, t] for t in range(f)]
                cams_per_frame = 1
            else:
                per_call = []
                for t in range(f):
                    per_call.extend(self._split_cameras(frames[:, :, t]))
                cams_per_frame = self.num_cameras
        elif video.ndim == 6:
            cameras = self._explicit_camera_video(video, f)
            per_call = [
                cameras[:, camera, :, t]
                for t in range(f)
                for camera in range(self.num_cameras)
            ]
            cams_per_frame = self.num_cameras
        else:
            raise ValueError(
                f"sample[{self.video_key!r}] must be [B,3,T,H,W] or "
                f"[B,N,3,f,H,W]; got {tuple(video.shape)}."
            )

        # 2) Batch crops by spatial shape. Uniform layouts retain the established single-call
        # path; RoboTwin needs two calls because its top and wrist crops have different sizes.
        shape_groups: dict[tuple[int, int], List[int]] = {}
        for idx, crop in enumerate(per_call):
            shape_groups.setdefault(tuple(int(x) for x in crop.shape[-2:]), []).append(
                idx
            )
        grids: List[Optional[torch.Tensor]] = [None] * len(per_call)
        for indices in shape_groups.values():
            batch_sizes = [int(per_call[idx].shape[0]) for idx in indices]
            grids_flat = frames_to_grids(
                torch.cat([per_call[idx] for idx in indices], dim=0)
            )
            expected_rows = sum(batch_sizes)
            if int(grids_flat.shape[0]) != expected_rows:
                raise ValueError(
                    "Teacher backbone returned an incompatible batch dimension: "
                    f"got {grids_flat.shape[0]} rows for {expected_rows} inputs."
                )
            chunks = torch.split(grids_flat, batch_sizes, dim=0)
            for idx, grid in zip(indices, chunks):
                grids[idx] = grid
        if any(grid is None for grid in grids):  # pragma: no cover - defensive
            raise RuntimeError(
                "Teacher crop batching failed to restore every camera grid."
            )

        # 3) Assemble per-frame grids (whole: 1 grid/frame; per_camera: cameras tiled).
        frame_grids: List[torch.Tensor] = []
        for t in range(f):
            if self.multicam == "whole":
                frame_grids.append(grids[t])  # type: ignore[arg-type]
            else:
                cam_grids = grids[t * cams_per_frame : (t + 1) * cams_per_frame]
                frame_grids.append(
                    self._assemble_cameras(cam_grids, h, w)  # type: ignore[arg-type]
                )
        return self._grids_to_tokens(frame_grids, h, w)

    def _frame_target_groups(self, num_latent_frames: int) -> List[List[int]]:
        """Map each Wan latent to the RGB frames used by a DINO target."""
        f = int(num_latent_frames)
        if f <= 0:
            raise ValueError(f"num_latent_frames must be positive, got {f}.")
        if self.frame_target_mode == "block_first":
            return [[int(index)] for index in self.select_rgb_frame_indices(f)]
        if self.frame_target_mode == "block_last":
            return [[0]] + [[4 * latent_index] for latent_index in range(1, f)]
        return [[0]] + [
            list(range(1 + 4 * (latent_index - 1), 1 + 4 * latent_index))
            for latent_index in range(1, f)
        ]

    def target_rgb_groups(self, num_latent_frames: int) -> List[List[int]]:
        """RGB dependencies for padding-aware target masking."""
        return self._frame_target_groups(num_latent_frames)

    def _encode_grouped_frame_targets(
        self,
        video: torch.Tensor,
        f: int,
        h: int,
        w: int,
        frames_to_grids: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Encode block-last or block-mean targets without changing the default path."""
        if video.ndim != 5 or int(video.shape[1]) != 3:
            raise ValueError(
                "Grouped DINO frame targets require mosaic video [B,3,T,H,W]; "
                f"got {tuple(video.shape)}."
            )
        groups = self._frame_target_groups(f)
        max_index = max(index for group in groups for index in group)
        if max_index >= int(video.shape[2]):
            raise ValueError(
                f"frame_target_mode={self.frame_target_mode!r} needs RGB index "
                f"{max_index}, but the clip has T={video.shape[2]}."
            )

        entries: List[tuple[int, int, torch.Tensor]] = []
        cameras_per_frame = 1 if self.multicam == "whole" else self.num_cameras
        for group_index, rgb_indices in enumerate(groups):
            for rgb_index in rgb_indices:
                frame = video[:, :, rgb_index]
                cameras = (
                    [frame] if self.multicam == "whole" else self._split_cameras(frame)
                )
                entries.extend(
                    (group_index, camera_index, camera)
                    for camera_index, camera in enumerate(cameras)
                )

        shape_groups: dict[tuple[int, int], List[int]] = {}
        for entry_index, (_, _, crop) in enumerate(entries):
            shape_groups.setdefault(tuple(int(x) for x in crop.shape[-2:]), []).append(
                entry_index
            )
        grids: List[Optional[torch.Tensor]] = [None] * len(entries)
        for indices in shape_groups.values():
            batch_sizes = [int(entries[index][2].shape[0]) for index in indices]
            grids_flat = frames_to_grids(
                torch.cat([entries[index][2] for index in indices], dim=0)
            )
            if int(grids_flat.shape[0]) != sum(batch_sizes):
                raise ValueError(
                    "Teacher backbone returned an incompatible batch dimension for "
                    "grouped frame targets."
                )
            for index, grid in zip(
                indices, torch.split(grids_flat, batch_sizes, dim=0)
            ):
                grids[index] = grid

        frame_grids: List[torch.Tensor] = []
        for group_index in range(f):
            camera_grids = []
            for camera_index in range(cameras_per_frame):
                selected = [
                    grid
                    for entry, grid in zip(entries, grids)
                    if entry[0] == group_index and entry[1] == camera_index
                ]
                if not selected or any(grid is None for grid in selected):
                    raise RuntimeError(
                        "Grouped DINO target construction lost a frame/camera grid."
                    )
                camera_grids.append(
                    torch.stack(selected, dim=0).mean(dim=0)  # type: ignore[arg-type]
                )
            frame_grids.append(
                camera_grids[0]
                if self.multicam == "whole"
                else self._assemble_cameras(camera_grids, h, w)
            )
        return self._grids_to_tokens(frame_grids, h, w)

    def _assemble_cameras(
        self, cam_grids: Sequence[torch.Tensor], h: int, w: int
    ) -> torch.Tensor:
        """Tile per-camera patch grids onto the latent grid -> one frame grid ``[B,d,h,w]``.

        ``cam_grids``: the ``num_cameras`` patch grids ``[B,d,ph,pw]`` for one frame, in
        left-to-right (horizontal) / top-to-bottom (vertical) order (already produced by
        the single batched backbone forward). Each is interpolated to its slice of the
        latent grid and concatenated — matching the video latent's camera layout (a
        horizontal 2-cam concat -> cam0 occupies grid cols ``[0:w/2]``, cam1 ``[w/2:w]``),
        so per-camera features land on the corresponding tokens. Pure geometry —
        unit-testable with mock grids.
        """
        n = len(cam_grids)
        if self.camera_layout == "robotwin":
            if n != 3:
                raise ValueError(
                    "camera_layout='robotwin' requires exactly three camera grids "
                    f"(got {n})."
                )
            if h % 3 != 0 or w % 2 != 0:
                raise ValueError(
                    "RoboTwin latent grid must preserve the 2:1 vertical and 1:1 "
                    f"wrist layout; got h={h}, w={w}."
                )
            top_h = 2 * h // 3
            bottom_h = h - top_h
            half_w = w // 2
            top = F.interpolate(
                cam_grids[0].float(),
                size=(int(top_h), int(w)),
                mode="bilinear",
                align_corners=False,
            ).to(cam_grids[0].dtype)
            wrists = [
                F.interpolate(
                    grid.float(),
                    size=(int(bottom_h), int(half_w)),
                    mode="bilinear",
                    align_corners=False,
                ).to(grid.dtype)
                for grid in cam_grids[1:]
            ]
            return torch.cat([top, torch.cat(wrists, dim=-1)], dim=-2)

        if self.camera_layout == "horizontal":
            if w % n != 0:
                raise ValueError(
                    f"latent grid width {w} not divisible by num_cameras {n} "
                    "for horizontal per_camera assembly."
                )
            w_cam = w // n
            parts = [
                F.interpolate(
                    g.float(),
                    size=(int(h), int(w_cam)),
                    mode="bilinear",
                    align_corners=False,
                ).to(g.dtype)
                for g in cam_grids
            ]
            return torch.cat(parts, dim=-1)  # [B,d,h,w], cameras left-to-right

        # vertical
        if h % n != 0:
            raise ValueError(
                f"latent grid height {h} not divisible by num_cameras {n} "
                "for vertical per_camera assembly."
            )
        h_cam = h // n
        parts = [
            F.interpolate(
                g.float(),
                size=(int(h_cam), int(w)),
                mode="bilinear",
                align_corners=False,
            ).to(g.dtype)
            for g in cam_grids
        ]
        return torch.cat(parts, dim=-2)  # [B,d,h,w], cameras top-to-bottom

    def _split_cameras(self, frame: torch.Tensor) -> List[torch.Tensor]:
        """Split a concatenated multi-camera frame ``[B,3,H,W]`` into the cameras."""
        n = self.num_cameras
        if self.camera_layout == "horizontal":
            width = int(frame.shape[-1])
            if width % n != 0:
                raise ValueError(
                    f"frame width {width} not divisible by num_cameras {n} for horizontal split."
                )
            wc = width // n
            return [frame[..., i * wc : (i + 1) * wc] for i in range(n)]
        if self.camera_layout == "vertical":
            height = int(frame.shape[-2])
            if height % n != 0:
                raise ValueError(
                    f"frame height {height} not divisible by num_cameras {n} for vertical split."
                )
            hc = height // n
            return [frame[..., i * hc : (i + 1) * hc, :] for i in range(n)]
        if self.camera_layout == "robotwin":
            if n != 3:
                raise ValueError(
                    f"camera_layout='robotwin' requires num_cameras=3 (got {n})."
                )
            height, width = (int(frame.shape[-2]), int(frame.shape[-1]))
            if height % 3 != 0 or width % 2 != 0:
                raise ValueError(
                    "RoboTwin frame must preserve the 2:1 vertical and 1:1 wrist "
                    f"layout; got H={height}, W={width}."
                )
            top_h = 2 * height // 3
            half_w = width // 2
            return [
                frame[..., :top_h, :],
                frame[..., top_h:, :half_w],
                frame[..., top_h:, half_w:],
            ]
        raise NotImplementedError(
            f"per_camera split for camera_layout={self.camera_layout!r} not implemented."
        )

    def _explicit_camera_video(
        self, video: torch.Tensor, num_latent_frames: int
    ) -> torch.Tensor:
        """Validate raw camera RGB and map uint8 pixels to the configured range."""
        if self.multicam != "per_camera":
            raise ValueError(
                "Explicit per-camera teacher video requires multicam='per_camera'."
            )
        if video.ndim != 6:
            raise ValueError(
                "Explicit per-camera teacher video must be [B,N,3,f,H,W], got "
                f"{tuple(video.shape)}."
            )
        if int(video.shape[1]) != self.num_cameras or int(video.shape[2]) != 3:
            raise ValueError(
                "Explicit per-camera teacher video camera/channel mismatch: "
                f"expected N={self.num_cameras}, C=3, got {tuple(video.shape[:3])}."
            )
        if int(video.shape[3]) != int(num_latent_frames):
            raise ValueError(
                "Explicit per-camera teacher video must already match the latent "
                f"frame count f={num_latent_frames}, got {video.shape[3]}."
            )
        if video.dtype != torch.uint8:
            raise TypeError(
                "Explicit per-camera teacher video must preserve decoded uint8 "
                f"pixels, got {video.dtype}."
            )
        pixels = video.float().div_(255.0)
        if self.input_range == "minus_one_one":
            pixels = pixels.mul_(2.0).sub_(1.0)
        return pixels

    # ------------------------------------------------------------------ #
    # Backbone-bound per-frame feature extraction                        #
    # ------------------------------------------------------------------ #
    def preprocess_signature_fields(self) -> dict[str, object]:
        """Return non-legacy preprocessing fields that change teacher values."""
        fields: dict[str, object] = {}
        if self.intermediate_layers:
            fields["intermediate_layers"] = list(self.intermediate_layers)
        if self.video_key != "video":
            fields.update(
                {
                    "video_key": self.video_key,
                    "video_source_contract": "explicit_camera_latent_rgb_uint8_v1",
                }
            )
        if self.resize_mode == "stretch":
            return fields
        if self.resize_mode == "native_balanced":
            fields.update(
                {
                    "resize_mode": self.resize_mode,
                    "shape_rule": "balanced_token_budget_v1",
                    "interpolation": "bilinear",
                    "max_token_budget_rel_error": 0.125,
                }
            )
            return fields
        fields.update(
            {
                "resize_mode": self.resize_mode,
                "letterbox_value": [
                    round(float(value), 6)
                    for value in self.letterbox_value.flatten().tolist()
                ],
            }
        )
        return fields

    def cache_signature_fields(self) -> dict[str, object]:
        """Legacy-visible fields; preprocessing is also signed strictly at top level."""
        return self.preprocess_signature_fields()

    def _backbone_input_shape(self, height: int, width: int) -> tuple[int, int]:
        """Resolve the patch-aligned backbone canvas for one raw crop."""
        height, width = int(height), int(width)
        if height <= 0 or width <= 0:
            raise ValueError(
                f"Teacher input must have positive spatial dimensions, got {(height, width)}."
            )
        if self.resize_mode != "native_balanced":
            return self.input_size, self.input_size

        aspect_ratio = height / width
        token_budget = (self.input_size // self.patch_size) ** 2
        width_patches_float = math.sqrt(token_budget / aspect_ratio)
        height_patches_float = token_budget / width_patches_float
        width_patches = int(round(width_patches_float))
        height_patches = int(round(height_patches_float))
        actual_budget = height_patches * width_patches
        max_budget_error = token_budget * 0.125
        if (
            height_patches <= 0
            or width_patches <= 0
            or abs(actual_budget - token_budget) > max_budget_error
        ):
            raise ValueError(
                "native_balanced cannot preserve both aspect ratio and token budget "
                f"for extreme crop shape {(height, width)}: rounded patch grid "
                f"{height_patches}x{width_patches}, target budget={token_budget}. "
                "Use stretch or letterbox for this crop."
            )
        return height_patches * self.patch_size, width_patches * self.patch_size

    def _processed_patch_grid_shape(
        self, processed_frame: torch.Tensor
    ) -> tuple[int, int]:
        """Return the actual ViT patch grid represented by a processed frame."""
        height, width = (
            int(processed_frame.shape[-2]),
            int(processed_frame.shape[-1]),
        )
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                "Teacher preprocessing produced a non-patch-aligned canvas "
                f"{height}x{width} for patch_size={self.patch_size}."
            )
        return height // self.patch_size, width // self.patch_size

    def _resize_frame_for_backbone(self, frame: torch.Tensor) -> torch.Tensor:
        """Resize a ``[B,3,H,W]`` pixel-space frame under the configured contract."""
        if self.resize_mode == "stretch":
            return F.interpolate(
                frame,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )

        height, width = int(frame.shape[-2]), int(frame.shape[-1])
        if self.resize_mode == "native_balanced":
            return F.interpolate(
                frame,
                size=self._backbone_input_shape(height, width),
                mode="bilinear",
                align_corners=False,
            )

        scale = self.input_size / max(height, width)
        resized_h = min(self.input_size, max(1, int(round(height * scale))))
        resized_w = min(self.input_size, max(1, int(round(width * scale))))
        resized = F.interpolate(
            frame,
            size=(resized_h, resized_w),
            mode="bilinear",
            align_corners=False,
        )
        top = (self.input_size - resized_h) // 2
        left = (self.input_size - resized_w) // 2
        canvas = (
            self.letterbox_value.float()
            .expand(frame.shape[0], -1, self.input_size, self.input_size)
            .clone()
        )
        canvas[..., top : top + resized_h, left : left + resized_w] = resized
        return canvas

    def _preprocess_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """Map one frame to the DINOv2 input space: ``[B,3,H,W]``.

        ``sample['video']`` is in the VR4WAM/VAE range ``[-1, 1]`` (the dataset's
        ``Normalize(mean=0.5, std=0.5)``), but DINOv2 expects ``[0, 1]`` pixels
        before ImageNet normalization. So we first map the configured
        ``input_range`` to ``[0, 1]`` (and clamp), then resize to ``input_size``
        and ImageNet-normalize. Done in float32 on the buffers' device; the caller
        casts to the backbone compute dtype.
        """
        # Preprocess in float32 regardless of the module dtype; `build_injection` keeps
        # the teacher (and these buffers) fp32, so the constants are full-precision, and
        # `_backbone_patch_grid` casts the normalized result to the backbone compute
        # dtype before the forward. The `.float()` is a cheap guard if a caller ever did
        # cast the buffers (it cannot recover precision, but keeps the math in fp32).
        mean = self.image_mean.float()
        std = self.image_std.float()
        frame = frame.to(device=mean.device, dtype=torch.float32)
        if self.input_range == "minus_one_one":
            frame = (frame + 1.0) / 2.0  # [-1, 1] (VR4WAM VAE range) -> [0, 1]
        frame = frame.clamp(0.0, 1.0)
        frame = self._resize_frame_for_backbone(frame)
        return (frame - mean) / std

    def _backbone_patch_grid(self, frame: torch.Tensor) -> torch.Tensor:
        """Frozen DINOv2 on one frame -> patch grid ``[B, d, ph, pw]``.

        Resizes + normalizes the frame, runs the backbone, takes the last hidden
        state, drops the leading CLS + register tokens, and reshapes the remaining
        patch tokens to the ViT patch grid.
        """
        self._ensure_loaded()
        proc = self._preprocess_frame(frame)
        # Match the backbone's placement (set explicitly or inherited via .to()).
        proc = proc.to(device=self._effective_device(), dtype=self._effective_dtype())

        if self.intermediate_layers:
            out = self.backbone(pixel_values=proc, output_hidden_states=True)
            hidden_states = getattr(out, "hidden_states", None)
            if hidden_states is None:
                raise TypeError(
                    "DINOv2 intermediate-layer readout requires hidden_states output."
                )
            layernorm = getattr(self.backbone, "layernorm", None)
            if not callable(layernorm):
                raise TypeError(
                    "DINOv2 intermediate-layer readout requires backbone.layernorm."
                )
            # Hugging Face hidden_states[0] is the embedding output, so block i
            # corresponds to hidden_states[i + 1]. Meta's get_intermediate_layers
            # applies the final LayerNorm independently to every selected block.
            selected = [
                layernorm(hidden_states[layer + 1])
                for layer in self.intermediate_layers
            ]
            hidden = torch.cat(selected, dim=-1)
        else:
            out = self.backbone(pixel_values=proc)
            hidden = getattr(out, "last_hidden_state", out)
        num_prefix = 1 + int(self.num_register_tokens or 0)  # CLS + register tokens
        patch_tokens = hidden[:, num_prefix:, :]  # [B, ph*pw, d]

        ph, pw = self._processed_patch_grid_shape(proc)
        expected = ph * pw
        if patch_tokens.shape[1] != expected:
            raise ValueError(
                f"DINOv2 returned {patch_tokens.shape[1]} patch tokens but expected "
                f"{expected} (={ph}x{pw}) for processed input "
                f"{tuple(proc.shape[-2:])} / patch_size={self.patch_size} after "
                f"dropping {num_prefix} prefix "
                "tokens (CLS + register). Check `num_register_tokens` / `patch_size`."
            )
        # [B, ph*pw, d] -> [B, d, ph, pw]
        return rearrange(patch_tokens, "b (ph pw) d -> b d ph pw", ph=ph, pw=pw)

    # ------------------------------------------------------------------ #
    # Content-addressed grid cache (precompute → train memoization)      #
    # ------------------------------------------------------------------ #
    def _build_grid_cache(self):
        """Open the precomputed grid cache and validate it matches this teacher."""
        from vr4wam.research.injection.teachers.grid_cache import (
            GridCache,
            teacher_cache_signature,
        )

        cache = GridCache(
            self.cache_dir,
            expected_signature=teacher_cache_signature(self),
            require_complete=self.cache_strict,
            allow_missing_teacher_specific=self.cache_allow_missing_teacher_specific,
        )
        cache.adopt_into(self)  # set num_register_tokens for a (rare) miss-fallback
        return cache

    def _ensure_grid_cache(self):
        if self._grid_cache is None:
            self._grid_cache = self._build_grid_cache()
        return self._grid_cache

    def prepare_cache(self) -> None:
        """Eager cache-read setup hook (called by ``build_injection`` in cache mode).

        Opens + signature-validates the grid cache but **does NOT load the backbone**
        — the whole point of cache-read is to keep the (multi-GB) VFM weights off the
        GPU during training. The backbone is loaded lazily only if a cache miss forces
        a fallback (which should never happen with a complete precompute).
        """
        if self.cache_mode != "read":
            raise RuntimeError("prepare_cache() is only valid when cache_mode='read'.")
        self._ensure_grid_cache()
        logger.info(
            "Teacher '%s' cache-read ready (%d grids, strict=%s); backbone NOT loaded%s.",
            self.model_id,
            len(self._grid_cache),
            self.cache_strict,
            "" if self.cache_strict else " (lazy on miss)",
        )

    @torch.no_grad()
    def _cached_patch_grids(self, frames: torch.Tensor) -> torch.Tensor:
        """``frames_to_grids`` for cache-read: gather grids by crop content hash.

        ``frames`` is the ``[N, 3, H, W]`` stack of per-call crops (the f frames for
        ``whole``; the ``f*num_cameras`` camera crops for ``per_camera``) that
        ``_encode_with_backbone`` would otherwise feed to the backbone. Each row is
        hashed and looked up; any miss (config drift / incomplete precompute) falls
        back to a live backbone forward with a loud warning — never a silent wrong
        feature. Returns ``[N, d, ph, pw]`` fp32 on ``frames.device``.
        """
        from vr4wam.research.injection.teachers.grid_cache import crop_sha256

        cache = self._ensure_grid_cache()
        n = int(frames.shape[0])
        grids: List[Optional[torch.Tensor]] = [None] * n
        miss_idx: List[int] = []
        for i in range(n):
            g = cache.get(crop_sha256(frames[i]))
            if g is None:
                miss_idx.append(i)
            else:
                grids[i] = g
        if miss_idx:
            # A miss means the cache is incomplete or built for different preprocessing.
            # The fallback re-runs the live backbone, which is CORRECT but (a) slow and (b)
            # REQUIRES the teacher weights to be loadable — a cache-read training pod may not
            # have staged them (prepare_cache never loads the backbone), in which case the
            # next line raises a clear from_pretrained error. Either way: rebuild the cache.
            if self.cache_strict:
                raise RuntimeError(
                    "Strict teacher grid cache MISS on "
                    f"{len(miss_idx)}/{n} crops ({self.model_id}); refusing live-backbone "
                    "fallback. The cache is incomplete or preprocessing drifted."
                )
            logger.warning(
                "Teacher grid cache MISS on %d/%d crops (%s) — falling back to the live backbone "
                "(slow; requires staged weights, else this raises). Rebuild the cache.",
                len(miss_idx),
                n,
                self.model_id,
            )
            recomputed = self._backbone_patch_grid(frames[miss_idx])  # [m, d, ph, pw]
            for j, i in enumerate(miss_idx):
                grids[i] = recomputed[j]
        # Place z_Φ on the MODEL device (not the input-frames device): the online path
        # (`_backbone_patch_grid`) runs on `_effective_device()` (cuda), so cache-read must match —
        # else the in-training `evaluate()` (whose eval sample is NOT moved to GPU) yields z_Φ on CPU
        # while the tapped hidden is on cuda, and the REPA cosine raises a cross-device error.
        dev = self._effective_device()
        stacked = [g.to(device=dev, dtype=torch.float32) for g in grids]  # type: ignore[union-attr]
        return torch.stack(stacked, dim=0)

    # ------------------------------------------------------------------ #
    # Public frozen encode (seam hook)                                   #
    # ------------------------------------------------------------------ #
    def _encode_online(self, sample: dict, video_meta: dict) -> torch.Tensor:
        video = sample.get(self.video_key)
        if video is None:
            raise KeyError(
                f"DINO teacher video_key={self.video_key!r} is missing from "
                f"sample keys {sorted(sample)}."
            )
        self._ensure_loaded()
        return self._encode_with_backbone(
            video, video_meta, self._backbone_patch_grid
        )

    def encode_trainable(self, sample: dict, video_meta: dict) -> torch.Tensor:
        """Encode an online DINOv2 grid while preserving backbone gradients."""
        if not self.trainable:
            raise RuntimeError(
                "encode_trainable() requires DINOv2Teacher(trainable=True)."
            )
        if self.cache_mode != "off":
            raise RuntimeError("Trainable DINOv2 encoding cannot read a feature cache.")
        video = sample.get(self.video_key)
        if not isinstance(video, torch.Tensor):
            raise KeyError(
                f"Teacher input {self.video_key!r} is missing or is not a tensor; "
                f"sample keys={sorted(sample)}."
            )
        with torch.autocast(device_type=video.device.type, enabled=False):
            z = self._encode_online(sample, video_meta)
        f, h, w = video_meta["grid_size"]
        expected = (
            int(video_meta["batch_size"]),
            int(f) * int(h) * int(w),
            self.out_dim,
        )
        if tuple(z.shape) != expected:
            raise ValueError(
                "Trainable DINOv2 encode must return "
                f"[B,f*h*w,out_dim]={expected}, got {tuple(z.shape)}."
            )
        return z

    @torch.no_grad()
    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        """Frozen teacher features ``z_Φ`` ``[B, f*h*w, out_dim]`` in ``(f h w)`` order.

        Workhorse hook invoked by the frozen :meth:`Teacher.encode` wrapper (which
        adds the ``no_grad`` guard + output-shape validation). Kept ``no_grad`` here
        too so a direct call is safe.
        """
        if self.cache_mode == "read":
            video = sample.get(self.video_key)
            if video is None:
                raise KeyError(
                    f"DINO teacher video_key={self.video_key!r} is missing from "
                    f"sample keys {sorted(sample)}."
                )
            # Gather per-crop grids from the precomputed cache (no backbone forward).
            self._ensure_grid_cache()
            frames_to_grids = self._cached_patch_grids
            return self._encode_with_backbone(video, video_meta, frames_to_grids)
        return self._encode_online(sample, video_meta)
