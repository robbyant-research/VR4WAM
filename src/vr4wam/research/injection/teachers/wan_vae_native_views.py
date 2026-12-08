# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Wan2.2 VAE latents of the three AgiBot/RoboTwin cameras as a named PCA32 source.

Wan / FLUX latents serve as PCA32 spaces on LIBERO, LIBERO-Plus and RoboTwin. On LIBERO the Wan
latent is the WAM's own VAE encoding of the two-camera canvas (profile ``wan_vae_latent``, no teacher).
The AgiBot PCA fit and the RoboTwin C2R policy need a frozen teacher per named profile instead. Every
camera is encoded alone at 224 px, like every other AgiBot space and like LIBERO's 14x14 grid per camera,
not as the WAM's joint mosaic latent.

The mosaic (head on the top two thirds, the two wrists below) is split exactly as the native FLUX robotwin
teacher splits it; each camera is resized to 224 x 224 (bilinear, antialiased, float32, on the teacher
device) and its clip encoded alone by the frozen bfloat16 Wan2.2 VAE: causal 1+4+4 slots of 14x14x48.
Slot 0 is the 1-frame encode of the current frame, the call the eval policy runs. The VAE loads from
``model_id`` through the registry route of the LIBERO L1 source (``load_wan22_vae`` without redirect, in
bfloat16), and autocast stays off inside the teacher, so the bf16 training region and the fp32 eval call
encode alike. The three camera grids are returned side by side, before any pooling: the profile's PCA runs
per native token, then the robotwin policy pooling.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional as F

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.base import Teacher

WAN22_VAE_CHECKPOINT = "checkpoints/wan22_vae/Wan2.2_VAE.pth"
LATENT_CHANNELS = 48
SPATIAL_FACTOR = 16


@register_teacher("wan_vae_native_views")
class WanVAENativeViewsTeacher(Teacher):
    """Independent Wan2.2 VAE clips of the three mosaic cameras; native camera grids side by side."""

    trainable = False
    cache_mode = "off"
    multicam = "per_camera"
    num_cameras = 3
    camera_layout = "robotwin"

    def __init__(
        self,
        model_id: str = WAN22_VAE_CHECKPOINT,
        input_size: int = 224,
        compute_dtype: str = "bfloat16",
        multicam: str = "per_camera",
        num_cameras: int = 3,
        camera_layout: str = "robotwin",
        cache_mode: str = "off",
        device: str | torch.device = "cpu",
    ) -> None:
        if (str(multicam), int(num_cameras), str(camera_layout), str(cache_mode)) != (
            "per_camera", 3, "robotwin", "off",
        ):
            raise ValueError("The Wan VAE camera teacher runs online on three independent AgiBot cameras.")
        if str(compute_dtype) != "bfloat16":
            raise ValueError("The Wan VAE camera teacher encodes in bfloat16, the dtype of the LIBERO Wan latent.")
        if int(input_size) <= 0 or int(input_size) % SPATIAL_FACTOR:
            raise ValueError(f"Camera input size must be a positive multiple of {SPATIAL_FACTOR}.")
        super().__init__(out_dim=LATENT_CHANNELS)
        self.model_id = str(model_id)
        self.input_size = int(input_size)
        self.compute_dtype = "bfloat16"
        self.register_buffer("_device_anchor", torch.empty(0, device=device), persistent=False)
        self.vae = None

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        if int(num_frames) not in (1, 3):
            raise ValueError("The Wan VAE camera teacher returns one current slot or three causal slots.")
        side = self.input_size // SPATIAL_FACTOR
        return int(num_frames), side, 3 * side

    def load(self) -> None:
        if self.vae is not None:
            return
        path = Path(self.model_id)
        if not path.is_file():
            raise FileNotFoundError(
                f"Wan2.2 VAE weights not found: {path}. Download Wan-AI/Wan2.2-TI2V-5B "
                "and point the teacher's model_id at Wan2.2_VAE.pth."
            )
        from vr4wam.models.wan22.helpers.loader import _load_registered_model

        vae = _load_registered_model(
            str(path), "wan_video_vae", torch_dtype=torch.bfloat16, device=str(self._device_anchor.device)
        )
        self.vae = vae.eval().requires_grad_(False)

    def _require_native_grid(self, video_meta: dict, frames: int) -> None:
        expected = self.native_canvas_grid_size(frames)
        requested = tuple(int(value) for value in video_meta["grid_size"])
        if requested != expected:
            raise ValueError(
                "The Wan VAE camera teacher returns its native grid (PCA, then policy pooling); "
                f"got grid {requested}, native {expected}."
            )

    def _camera_clips(self, video: torch.Tensor) -> torch.Tensor:
        """[B,3,T,H,W] mosaic -> [B*3,3,T,S,S] float32 camera clips, the split of the FLUX robotwin teacher."""
        if video.ndim != 5 or video.shape[1] != 3 or video.shape[-2] % 3 or video.shape[-1] % 2:
            raise ValueError("Wan VAE camera input must be [B,3,T,H,W] with H%3 == 0 and W%2 == 0.")
        if not video.is_floating_point():
            raise ValueError("The Wan VAE expects floating RGB in [-1,1], not uint8.")
        b, _, t, h, w = video.shape
        top, half = 2 * h // 3, w // 2
        size = (self.input_size, self.input_size)
        views = []
        for camera in (video[..., :top, :], video[..., top:, :half], video[..., top:, half:]):
            frames = camera.permute(0, 2, 1, 3, 4).reshape(b * t, 3, *camera.shape[-2:])
            frames = frames.to(device=self._device_anchor.device, dtype=torch.float32)
            frames = F.interpolate(frames, size=size, mode="bilinear", align_corners=False, antialias=True)
            views.append(frames.reshape(b, t, 3, *size))
        return torch.stack(views, dim=1).reshape(b * 3, t, 3, *size).permute(0, 2, 1, 3, 4)

    def _encode_clips(self, clips: torch.Tensor) -> torch.Tensor:
        """[N,3,T,S,S] -> [N,48,1+(T-1)//4,S/16,S/16]: every clip alone through the frozen bf16 VAE."""
        n, _, t, height, width = clips.shape
        if (t - 1) % 4:
            raise ValueError("Wan VAE clips need 1 + 4k frames.")
        dtype = next(self.vae.parameters()).dtype
        if dtype != torch.bfloat16:
            raise ValueError(f"The Wan VAE camera teacher runs its VAE in bfloat16, got {dtype}.")
        # WanVideoVAE38.encode encodes each clip as a batch of one, so the batch size never changes kernels.
        encoded = self.vae.encode(clips.to(dtype=torch.bfloat16).contiguous(), device=clips.device)
        expected = (n, self.out_dim, 1 + (t - 1) // 4, height // SPATIAL_FACTOR, width // SPATIAL_FACTOR)
        if not isinstance(encoded, torch.Tensor) or tuple(encoded.shape) != expected:
            raise ValueError(
                f"Wan VAE camera latents must be {expected}, got {getattr(encoded, 'shape', None)}."
            )
        if not torch.isfinite(encoded).all():
            raise ValueError("Non-finite Wan VAE camera latent.")
        return encoded

    def _camera_canvas(self, video: torch.Tensor, video_meta: dict) -> torch.Tensor:
        """Split, resize and encode every camera with autocast off; return the three grids side by side."""
        self.load()
        # Training encodes inside the bf16 autocast region, the eval policy outside it: same numerics in both.
        with torch.autocast(device_type=self._device_anchor.device.type, enabled=False):
            states = self._encode_clips(self._camera_clips(video))
        b3, channels, slots, height, width = states.shape
        grid = tuple(int(value) for value in video_meta["grid_size"])
        if grid != (slots, height, 3 * width) or b3 != 3 * int(video_meta["batch_size"]):
            raise ValueError("Wan VAE camera grids must fill the native canvas of three cameras per sample.")
        # [B*3,C,F,h,w] -> [B,F,h,3,w,C]: head, then the two wrists, stored horizontally (exact bf16 values).
        return (
            states.float()
            .reshape(b3 // 3, 3, channels, slots, height, width)
            .permute(0, 3, 4, 1, 5, 2)
            .reshape(b3 // 3, slots * height * 3 * width, channels)
            .contiguous()
        )

    @torch.no_grad()
    def encode_current_state(self, image: torch.Tensor, video_meta: dict) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError("Current Wan VAE camera input must be [B,3,H,W].")
        self._require_native_grid(video_meta, frames=1)
        return self._camera_canvas(image.unsqueeze(2), video_meta)

    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        video = sample.get("video")
        if not isinstance(video, torch.Tensor) or video.ndim != 5 or video.shape[2] not in (1, 9):
            raise ValueError("The Wan VAE camera teacher encodes one current frame or a nine-frame window.")
        self._require_native_grid(video_meta, frames=1 + (int(video.shape[2]) - 1) // 4)
        if video.shape[2] == 1:
            return self.encode_current_state(video[:, :, 0], video_meta)
        target = self._camera_canvas(video, video_meta)
        # Slot 0 is the standalone current-frame encode, the exact call of the eval policy.
        current_meta = {**video_meta, "grid_size": (1, *video_meta["grid_size"][1:])}
        current = self.encode_current_state(video[:, :, 0], current_meta)
        return torch.cat([current, target[:, current.shape[1] :]], dim=1).contiguous()
