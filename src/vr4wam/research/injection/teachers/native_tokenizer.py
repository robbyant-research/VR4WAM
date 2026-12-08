# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Frozen native image/video AE states for the existing shared-Wan carrier.

Cosmos uses the official encoder.jit. FLUX.2 uses an encode-only export of
the official AutoEncoder.encode, including its packing and frozen BN.
No tokenizer decoder or additional Python package is needed by a policy.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.base import Teacher
from vr4wam.research.native_tokenizer_profiles import get_native_tokenizer_profile


@register_teacher("native_tokenizer")
class NativeTokenizerTeacher(Teacher):
    """Expose three state slots without mixing cameras or leaking future into s0."""

    trainable = False
    cache_mode = "off"
    multicam = "per_camera"
    num_cameras = 2
    camera_layout = "horizontal"

    def __init__(
        self,
        profile: str,
        model_id: str | None = None,
        device: str | torch.device = "cpu",
        compute_dtype: str | None = None,
    ) -> None:
        spec = get_native_tokenizer_profile(profile)
        super().__init__(out_dim=spec.channels)
        self.profile = spec
        root = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", "checkpoints"))
        default = root / "native_tokenizers" / profile / "encoder.jit"
        self.model_id = str(Path(model_id) if model_id else default)
        compute_dtype = compute_dtype or spec.compute_dtype
        if compute_dtype not in {"bfloat16", "float32"}:
            raise ValueError("Native tokenizers support float32 or bfloat16 compute.")
        self.compute_dtype = compute_dtype
        self.register_buffer(
            "_device_anchor", torch.empty(0, device=device), persistent=False
        )
        self.backbone = None

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        size = self.profile.grid_size
        return int(num_frames), size, 2 * size

    def load(self) -> None:
        if self.backbone is not None:
            return
        path = Path(self.model_id)
        if not path.is_file():
            raise FileNotFoundError(
                f"Native tokenizer encoder not found: {path}. Export it with "
                "scripts/model/export_flux2_encoder.py."
            )
        if self.profile.name == "flux2_ae":
            manifest_path = path.with_suffix(".json")
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("contract") != self.profile.contract():
                raise ValueError(
                    "FLUX.2 export manifest does not match this tokenizer's settings."
                )
        backbone = torch.jit.load(str(path), map_location=self._device_anchor.device)
        backbone = backbone.to(dtype=getattr(torch, self.compute_dtype)).eval()
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone = backbone

    def _video_views(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5 or video.shape[1] != 3 or video.shape[-1] % 2:
            raise ValueError("Native AE input must be [B,3,T,H,2W].")
        if not video.is_floating_point():
            raise ValueError("Native AE expects floating RGB in [-1,1], not uint8.")
        b, _, t, h, canvas_w = video.shape
        views = (
            video.reshape(b, 3, t, h, 2, canvas_w // 2)
            .permute(0, 4, 2, 1, 3, 5)
            .reshape(b * 2 * t, 3, h, canvas_w // 2)
            .to(device=self._device_anchor.device, dtype=torch.float32)
        )
        views = F.interpolate(
            views,
            size=(self.profile.input_size,) * 2,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        return views.reshape(b * 2, t, 3, *views.shape[-2:]).permute(0, 2, 1, 3, 4)

    def _encode_native(self, views: torch.Tensor) -> torch.Tensor:
        """Return [B*views,C,slots,H,W], preserving the published encoder scale."""
        self.load()
        b, _, t, h, w = views.shape
        is_video = self.profile.temporal_mode == "causal_video_1_plus_4k"
        inputs = (
            views if is_video else views.permute(0, 2, 1, 3, 4).reshape(b * t, 3, h, w)
        )
        # Profiling-executor fusion changes the first BF16 encode numerically.
        # Keep cache, training and inference on the same graph from the first call.
        with (
            torch.jit.optimized_execution(False),
            torch.autocast(device_type=inputs.device.type, enabled=False),
        ):
            encoded = self.backbone(inputs.to(dtype=getattr(torch, self.compute_dtype)))
        if isinstance(encoded, (tuple, list)):
            encoded = encoded[0]
        size = self.profile.grid_size
        slots = 1 + (t - 1) // 4 if is_video else t
        expected = (
            (b, self.out_dim, slots, size, size)
            if is_video
            else (b * t, self.out_dim, size, size)
        )
        if not isinstance(encoded, torch.Tensor) or tuple(encoded.shape) != expected:
            raise ValueError(
                f"Native {self.profile.name} output must be {expected}, got "
                f"{getattr(encoded, 'shape', None)}."
            )
        if not is_video:
            encoded = encoded.reshape(b, t, self.out_dim, size, size).permute(
                0, 2, 1, 3, 4
            )
        if not torch.isfinite(encoded).all():
            raise ValueError(f"Non-finite {self.profile.name} encoder output.")
        return encoded.float()

    def _tokens(self, states: torch.Tensor, meta: dict) -> torch.Tensor:
        b2, channels, slots, sh, sw = states.shape
        f, h, canvas_w = (int(v) for v in meta["grid_size"])
        if f != slots or canvas_w % 2 or min(h, canvas_w) <= 0:
            raise ValueError(
                "Native AE target grid must preserve slots and paired camera layout."
            )
        if b2 != 2 * int(meta["batch_size"]):
            raise ValueError("Native AE batch size disagrees with video metadata.")
        w = canvas_w // 2
        if h > sh or w > sw:
            raise ValueError(
                "Native AE state grid cannot upsample its native encoding."
            )
        rows = states.permute(0, 2, 1, 3, 4).reshape(b2 * slots, channels, sh, sw)
        if (h, w) != (sh, sw):
            rows = F.adaptive_avg_pool2d(rows, (h, w))
        return (
            rows.reshape(b2 // 2, 2, slots, channels, h, w)
            .permute(0, 2, 4, 1, 5, 3)
            .reshape(b2 // 2, slots * h * canvas_w, channels)
            .contiguous()
        )

    @torch.no_grad()
    def encode_current_state(
        self, image: torch.Tensor, video_meta: dict
    ) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError("Current AE input must be [B,3,H,2W].")
        views = self._video_views(image.unsqueeze(2))
        return self._tokens(self._encode_native(views), video_meta)

    @torch.no_grad()
    def encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        video = sample["video"]
        if video.ndim != 5 or video.shape[2] not in {1, 9}:
            raise ValueError(
                "The native tokenizer state supports one current frame or nine training frames."
            )
        if video.shape[2] == 1:
            return self.encode_current_state(video[:, :, 0], video_meta)
        views = self._video_views(video)
        states = self._encode_native(views)
        if self.profile.temporal_mode == "framewise_block_mean":
            states = torch.cat(
                [
                    states[:, :, :1],
                    states[:, :, 1:5].mean(2, keepdim=True),
                    states[:, :, 5:9].mean(2, keepdim=True),
                ],
                dim=2,
            )
        # Match the exact current-only inference call; do not use a full-clip s0.
        current_meta = {**video_meta, "grid_size": (1, *video_meta["grid_size"][1:])}
        current = self.encode_current_state(video[:, :, 0], current_meta)
        target = self._tokens(states, video_meta)
        return torch.cat([current, target[:, current.shape[1] :]], dim=1).contiguous()


@register_teacher("native_tokenizer_robotwin")
class NativeTokenizerRobotwinTeacher(NativeTokenizerTeacher):
    """Three-camera AgiBot/RoboTwin mosaic: same native encode, robotwin policy canvas.

    The mosaic (head on the top two thirds, the two wrist cameras below) is split into
    its cameras, each resized to the tokenizer's square input and encoded alone. The
    native grids are pooled into the policy canvas with the layout the PCA spaces use
    (head 2/3 of the rows; wrists the bottom third, half the width each).
    """

    num_cameras = 3
    camera_layout = "robotwin"

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        size = self.profile.grid_size
        return int(num_frames), size, 3 * size

    def _video_views(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5 or video.shape[1] != 3 or video.shape[-2] % 3 or video.shape[-1] % 2:
            raise ValueError("Native AE robotwin input must be [B,3,T,H,W] with H%3 == 0 and W%2 == 0.")
        if not video.is_floating_point():
            raise ValueError("Native AE expects floating RGB in [-1,1], not uint8.")
        b, _, t, h, w = video.shape
        top, half = 2 * h // 3, w // 2
        cameras = (video[..., :top, :], video[..., top:, :half], video[..., top:, half:])
        size = (self.profile.input_size,) * 2
        views = []
        for camera in cameras:
            frames = camera.permute(0, 2, 1, 3, 4).reshape(b * t, 3, *camera.shape[-2:])
            frames = frames.to(device=self._device_anchor.device, dtype=torch.float32)
            frames = F.interpolate(frames, size=size, mode="bilinear", align_corners=False, antialias=True)
            views.append(frames.reshape(b, t, 3, *size))
        return torch.stack(views, dim=1).reshape(b * 3, t, 3, *size).permute(0, 2, 1, 3, 4)

    def _tokens(self, states: torch.Tensor, meta: dict) -> torch.Tensor:
        from vr4wam.research.representation.camera_state_layout import pool_native_robotwin_canvas

        b3, channels, slots, sh, sw = states.shape
        f, h, w = (int(v) for v in meta["grid_size"])
        if f != slots or b3 != 3 * int(meta["batch_size"]):
            raise ValueError("Native AE robotwin grid must preserve slots and three cameras per sample.")
        if 2 * h // 3 > sh or w > sw:
            raise ValueError("Native AE state grid cannot upsample its native encoding.")
        b = b3 // 3
        canvas = (
            states.reshape(b, 3, channels, slots, sh, sw)
            .permute(0, 3, 4, 1, 5, 2)
            .reshape(b, slots * sh * 3 * sw, channels)
        )
        return pool_native_robotwin_canvas(canvas, source_grid=(slots, sh, 3 * sw), target_grid=(f, h, w))


@register_teacher("native_tokenizer_latent")
class NativeTokenizerLatentTeacher(Teacher):
    """A native AE latent as a named PCA32 single-space source (Wan / FLUX at PCA32).

    Holds the two-camera native teacher instead of subclassing it: the WAM sends every
    NativeTokenizerTeacher to its native route (identity projection, no profile). Encoding,
    temporal slots and the standalone current slot are the native ones. Tokens stay on the
    native grid, so the profile's PCA runs before the per-view policy pooling.
    """

    trainable = False
    cache_mode = "off"
    multicam = "per_camera"
    num_cameras = 2
    camera_layout = "horizontal"

    def __init__(
        self,
        profile: str,
        model_id: str | None = None,
        device: str | torch.device = "cpu",
        compute_dtype: str | None = None,
    ) -> None:
        native = NativeTokenizerTeacher(
            profile=profile, model_id=model_id, device=device, compute_dtype=compute_dtype
        )
        super().__init__(out_dim=native.out_dim)
        self.native = native
        self.model_id = native.model_id

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        return self.native.native_canvas_grid_size(num_frames)

    def load(self) -> None:
        self.native.load()

    def _require_native_grid(self, video_meta: dict) -> None:
        frames = int(video_meta["grid_size"][0])
        requested = tuple(int(value) for value in video_meta["grid_size"])
        if requested != self.native_canvas_grid_size(frames):
            raise ValueError(
                "The PCA32 latent teacher returns its native grid (PCA, then policy pooling); "
                f"got grid {requested}, native {self.native_canvas_grid_size(frames)}."
            )

    @torch.no_grad()
    def encode_current_state(self, image: torch.Tensor, video_meta: dict) -> torch.Tensor:
        self._require_native_grid(video_meta)
        return self.native.encode_current_state(image, video_meta)

    @torch.no_grad()
    def encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        self._require_native_grid(video_meta)
        return self.native.encode(sample, video_meta)


class _NativeTokenizerRobotwinCanvas(NativeTokenizerRobotwinTeacher):
    """The three-camera native teacher with its native camera grids kept side by side, not pooled.

    Mosaic split, square resize, native encode, temporal slots and the standalone current slot are
    the robotwin teacher's own; only the final pooling to the policy grid is left out. Not registered:
    the latent wrapper below holds it.
    """

    def _tokens(self, states: torch.Tensor, meta: dict) -> torch.Tensor:
        b3, channels, slots, sh, sw = states.shape
        grid = tuple(int(v) for v in meta["grid_size"])
        if grid != (slots, sh, 3 * sw) or b3 != 3 * int(meta["batch_size"]):
            raise ValueError("The native robotwin canvas keeps every slot and the three native camera grids.")
        # The canvas the robotwin teacher pools: [B*3,C,F,h,w] -> [B,F,h,3,w,C], cameras stored horizontally.
        return (
            states.reshape(b3 // 3, 3, channels, slots, sh, sw)
            .permute(0, 3, 4, 1, 5, 2)
            .reshape(b3 // 3, slots * sh * 3 * sw, channels)
            .contiguous()
        )


@register_teacher("tokenizer_latent_native_views")
class TokenizerLatentNativeViewsTeacher(Teacher):
    """A native AE latent of the three AgiBot/RoboTwin cameras as a named PCA32 source.

    The three-camera counterpart of ``native_tokenizer_latent`` for the AgiBot PCA fit and RoboTwin C2R:
    it holds the robotwin native teacher instead of subclassing it (the WAM sends every
    NativeTokenizerTeacher to its native route) and returns that teacher's native camera grids side by
    side, before its pooling. The profile's PCA runs per native token, then the robotwin policy pooling.
    The registered name avoids the ``native_tokenizer`` prefix, which names native (identity)
    policies.
    """

    trainable = False
    cache_mode = "off"
    multicam = "per_camera"
    num_cameras = 3
    camera_layout = "robotwin"

    def __init__(
        self,
        profile: str,
        model_id: str | None = None,
        device: str | torch.device = "cpu",
        compute_dtype: str | None = None,
        multicam: str = "per_camera",
        num_cameras: int = 3,
        camera_layout: str = "robotwin",
        cache_mode: str = "off",
    ) -> None:
        if (str(multicam), int(num_cameras), str(camera_layout), str(cache_mode)) != (
            "per_camera", 3, "robotwin", "off",
        ):
            raise ValueError("The three-camera latent teacher runs online on three independent AgiBot cameras.")
        native = _NativeTokenizerRobotwinCanvas(
            profile=profile, model_id=model_id, device=device, compute_dtype=compute_dtype
        )
        super().__init__(out_dim=native.out_dim)
        self.native = native
        self.model_id = native.model_id

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        return self.native.native_canvas_grid_size(num_frames)

    def load(self) -> None:
        self.native.load()

    def _require_native_grid(self, video_meta: dict) -> None:
        frames = int(video_meta["grid_size"][0])
        requested = tuple(int(value) for value in video_meta["grid_size"])
        if requested != self.native_canvas_grid_size(frames):
            raise ValueError(
                "The PCA32 latent teacher returns its native grid (PCA, then policy pooling); "
                f"got grid {requested}, native {self.native_canvas_grid_size(frames)}."
            )

    @torch.no_grad()
    def encode_current_state(self, image: torch.Tensor, video_meta: dict) -> torch.Tensor:
        self._require_native_grid(video_meta)
        return self.native.encode_current_state(image, video_meta)

    @torch.no_grad()
    def encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        self._require_native_grid(video_meta)
        return self.native.encode(sample, video_meta)
