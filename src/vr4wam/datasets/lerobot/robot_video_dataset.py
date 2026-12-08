# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import hashlib
import json
import os
from typing import Optional
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from vr4wam.utils.logging_config import get_logger
from vr4wam.utils import misc
from accelerate import PartialState

logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        episodes_per_task: Optional[int] = None,
        episode_subset_seed: int = 42,
        expected_episode_subset_sha256: Optional[str] = None,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal",  # "horizontal", "vertical", "robotwin", or None
        override_instruction: Optional[
            str
        ] = None,  # whether to hardcode a specific instruction for all samples, for debugging
        emit_full_video: bool = False,  # also emit the FULL un-subsampled window as 'video_full' (for the D4RT 33-frame teacher variant); default off -> 9-frame path unchanged
        emit_past_video: bool = False,  # also emit the causal past window as 'past_video' (per-clip input couplings); default off -> byte-identical
        past_video_frames: int = 9,
        past_video_stride: int = 5,
        emit_native_teacher_video: bool = False,  # selected raw per-camera frames for a frozen training teacher; policy video is unchanged
        native_teacher_frame_indices: Optional[
            list[int]
        ] = None,  # optional raw-window anchors: one per Wan latent or the full policy-frame timeline
        base_dataset=None,  # optional preconstructed raw source, e.g. fixed AgiBot episodes
        video_backend: str = "pyav",
        strict_loading: bool = False,
        color_jitter: Optional[dict] = None,
    ):
        self.color_jitter = None
        if color_jitter and is_training_set and bool(dict(color_jitter).get("enabled", True)):
            self.color_jitter = {key: float(dict(color_jitter).get(key, 0.0))
                                 for key in ("brightness", "contrast", "saturation")}
            if any(value < 0 or value >= 1 for value in self.color_jitter.values()):
                raise ValueError(f"color_jitter factors must be in [0, 1): {self.color_jitter}")
        resolved_shape_meta = (
            OmegaConf.to_container(shape_meta, resolve=True) if OmegaConf.is_config(shape_meta) else dict(shape_meta)
        )
        self._num_real_cameras = len(resolved_shape_meta.get("images", ()))
        self.lerobot_dataset = base_dataset if base_dataset is not None else BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=resolved_shape_meta,
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            episodes_per_task=episodes_per_task,
            episode_subset_seed=episode_subset_seed,
            expected_episode_subset_sha256=expected_episode_subset_sha256,
            global_sample_stride=global_sample_stride,
            past_window_frames=int(past_video_frames) if emit_past_video else 0,
            past_window_stride=int(past_video_stride),
            video_backend=video_backend,
            strict_loading=strict_loading,
        )
        if base_dataset is not None:
            if base_dataset.obs_size != num_frames or base_dataset.action_size != num_frames - 1:
                raise ValueError("Custom dataset observation/action horizons do not match RobotVideoDataset")
            if base_dataset.is_training_set != is_training_set:
                raise ValueError("Custom dataset train/validation split mismatch")
            if global_sample_stride != 1 or episodes_per_task is not None or expected_episode_subset_sha256 is not None:
                raise ValueError("Custom raw sources own their frame sampling and episode selection")
            if base_dataset.shape_meta != OmegaConf.to_container(shape_meta, resolve=True):
                raise ValueError("Custom source and RobotVideoDataset must share shape_meta")
            if emit_past_video or emit_native_teacher_video:
                raise ValueError("Custom raw sources do not yet support past/native-teacher image paths")

        self.data_subset_protocol = self.lerobot_dataset.episode_subset_protocol
        if self.data_subset_protocol is not None and PartialState().is_main_process:
            protocol_path = os.path.join(
                misc.get_work_dir(), "data_subset_protocol.json"
            )
            temporary_path = f"{protocol_path}.tmp"
            with open(temporary_path, "w", encoding="utf-8") as file:
                json.dump(self.data_subset_protocol, file, indent=2, sort_keys=True)
                file.write("\n")
            os.replace(temporary_path, protocol_path)
            logger.info(
                "Using task-balanced limited-data subset: %d episodes across %d tasks "
                "(sha256=%s).",
                self.data_subset_protocol["total_selected_episodes"],
                self.data_subset_protocol["total_tasks"],
                self.data_subset_protocol["selection_sha256"],
            )

        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio

        assert (num_frames - 1) % self.action_video_freq_ratio == 0, (
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        )
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, (
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        )
        self.video_sample_indices = list(
            range(0, num_frames, self.action_video_freq_ratio)
        )
        self.emit_native_teacher_video = bool(emit_native_teacher_video)
        self.native_teacher_frame_indices: Optional[list[int]] = None
        self.native_teacher_video_positions: Optional[list[int]] = None
        if (
            native_teacher_frame_indices is not None
            and not self.emit_native_teacher_video
        ):
            raise ValueError(
                "native_teacher_frame_indices requires emit_native_teacher_video=true."
            )
        if self.emit_native_teacher_video:
            self.native_teacher_frame_indices = (
                self._resolve_native_teacher_frame_indices(
                    self.video_sample_indices,
                    native_teacher_frame_indices,
                )
            )
            video_position = {
                frame_index: position
                for position, frame_index in enumerate(self.video_sample_indices)
            }
            self.native_teacher_video_positions = [
                video_position[index] for index in self.native_teacher_frame_indices
            ]
            self.lerobot_dataset.enable_native_teacher_images(
                self.native_teacher_frame_indices
            )

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.emit_full_video = bool(emit_full_video)
        self.emit_past_video = bool(emit_past_video)
        # Enabled only by the frozen-VAE cache infrastructure. Keeping this off
        # preserves the released dataset payload exactly.
        self._emit_video_latent_cache_index = False
        # Enabled only while building a chunk-IDM action sidecar. The released
        # policy batch remains byte-for-byte unchanged when this seam is off.
        self._emit_action_dim_is_pad = getattr(self.lerobot_dataset, "proprio_interface", None) is not None
        self._processor = None  # kept for the past-window transforms (set below)
        if self.emit_past_video and processor is None:
            raise ValueError(
                "emit_past_video=true needs the processor (its per-camera image transforms "
                "produce the past window exactly like the main window)."
            )

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError(
                        "pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them."
                    )
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(
                        dataset_stats, os.path.join(work_dir, "dataset_stats.json")
                    )
                else:
                    dataset_stats = None
                if (
                    torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(
                        dataset_stats, os.path.join(work_dir, "dataset_stats.json")
                    )

            if base_dataset is not None:
                base_dataset.validate_dataset_stats(dataset_stats)
            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)
            self._processor = processor

    def __len__(self):
        return len(self.lerobot_dataset)

    def enable_video_latent_cache_index(self) -> None:
        """Emit the actual post-retry dataset index used for cache lookup."""
        if self.skip_padding_as_possible:
            raise ValueError(
                "Frozen VAE latent caching requires skip_padding_as_possible=false."
            )
        self._emit_video_latent_cache_index = True

    def enable_action_dimension_padding_mask(self) -> None:
        """Retain the processor's exact action-dimension padding mask."""
        self._emit_action_dim_is_pad = True

    def enable_video_latent_only(self) -> None:
        """Switch this private training dataset to metadata plus cached latents."""
        self.validate_video_latent_only()
        self.enable_video_latent_cache_index()
        self.lerobot_dataset._set_return_images(False)

    def enable_video_latent_native_teacher_only(self) -> None:
        """Omit policy RGB while retaining exact native-teacher anchor frames."""
        self.validate_video_latent_native_teacher_only()
        self.enable_video_latent_cache_index()
        assert self.native_teacher_frame_indices is not None
        self.lerobot_dataset.enable_native_teacher_only_images(
            self.native_teacher_frame_indices
        )

    def enable_video_latent_native_target_cache_only(self) -> None:
        """Omit every RGB tensor when native teacher targets are prefetched."""
        self.validate_video_latent_native_target_cache_only()
        self.enable_video_latent_cache_index()
        self.lerobot_dataset._set_return_images(False)

    def validate_video_latent_only(self) -> None:
        """Validate image-free loading without mutating dataset state."""
        if (
            self.emit_full_video
            or self.emit_past_video
            or self.emit_native_teacher_video
        ):
            raise ValueError(
                "Raw-video omission is incompatible with full/past/native-teacher "
                "video payloads."
            )
        if self._processor is None or not hasattr(
            self._processor, "preprocess_without_images"
        ):
            raise TypeError(
                "Raw-video omission requires VR4WAMProcessor image-free support."
            )
        if self.skip_padding_as_possible:
            raise ValueError(
                "Raw-video omission requires skip_padding_as_possible=false."
            )

    def validate_video_latent_native_teacher_only(self) -> None:
        """Validate selective native RGB loading without mutating dataset state."""
        if not self.emit_native_teacher_video:
            raise ValueError(
                "Native-teacher-only loading requires emit_native_teacher_video=true."
            )
        if self.native_teacher_frame_indices is None:
            raise RuntimeError(
                "Native-teacher-only loading has no resolved frame anchors."
            )
        if self.emit_full_video or self.emit_past_video:
            raise ValueError(
                "Native-teacher-only loading is incompatible with full/past video."
            )
        if self._processor is None or not hasattr(
            self._processor, "preprocess_without_images"
        ):
            raise TypeError(
                "Native-teacher-only loading requires VR4WAMProcessor "
                "image-free support."
            )
        if self.skip_padding_as_possible:
            raise ValueError(
                "Native-teacher-only loading requires skip_padding_as_possible=false."
            )
        if not hasattr(self.lerobot_dataset, "enable_native_teacher_only_images"):
            raise TypeError(
                "Native-teacher-only loading requires selective decode support."
            )

    def validate_video_latent_native_target_cache_only(self) -> None:
        """Validate image-free loading for an exact native-target cache."""
        if not self.emit_native_teacher_video:
            raise ValueError(
                "Native-target-cache-only loading requires "
                "emit_native_teacher_video=true."
            )
        if (
            self.native_teacher_frame_indices is None
            or self.native_teacher_video_positions is None
        ):
            raise RuntimeError(
                "Native-target-cache-only loading has no resolved frame anchors."
            )
        if self.emit_full_video or self.emit_past_video:
            raise ValueError(
                "Native-target-cache-only loading is incompatible with full/past video."
            )
        if self._processor is None or not hasattr(
            self._processor, "preprocess_without_images"
        ):
            raise TypeError(
                "Native-target-cache-only loading requires VR4WAMProcessor "
                "image-free support."
            )
        if self.skip_padding_as_possible:
            raise ValueError(
                "Native-target-cache-only loading requires "
                "skip_padding_as_possible=false."
            )

    @staticmethod
    def _teacher_latent_rgb_positions(num_video_frames: int) -> list[int]:
        """RGB positions representing Wan's causal latent frames: ``0,1,5,...``."""
        num_video_frames = int(num_video_frames)
        if num_video_frames <= 0:
            raise ValueError(
                f"num_video_frames must be positive, got {num_video_frames}."
            )
        positions = [0, *range(1, num_video_frames, 4)]
        expected = 1 + (num_video_frames - 1) // 4
        if len(positions) != expected:
            raise RuntimeError(
                "Failed to derive native teacher frame positions for "
                f"{num_video_frames} video frames."
            )
        return positions

    @classmethod
    def _resolve_native_teacher_frame_indices(
        cls,
        video_sample_indices: list[int],
        configured_indices: Optional[list[int]],
    ) -> list[int]:
        """Resolve latent anchors or the exact full policy-frame timeline."""
        video_sample_indices = [int(index) for index in video_sample_indices]
        latent_positions = cls._teacher_latent_rgb_positions(len(video_sample_indices))
        default_indices = [
            video_sample_indices[position] for position in latent_positions
        ]
        if configured_indices is None:
            return default_indices

        indices = [int(index) for index in configured_indices]
        if not indices or indices[0] != 0:
            raise ValueError(
                "native_teacher_frame_indices must retain raw frame 0 as the "
                f"current-state anchor, got {indices}."
            )
        if indices != sorted(set(indices)):
            raise ValueError(
                "native_teacher_frame_indices must be unique and strictly "
                f"increasing, got {indices}."
            )
        unavailable = [
            index for index in indices if index not in set(video_sample_indices)
        ]
        if unavailable:
            raise ValueError(
                "native_teacher_frame_indices must select frames already present "
                "in the policy observation window so policy/action sampling remains "
                f"unchanged; unavailable={unavailable}, video={video_sample_indices}."
            )
        if len(indices) == len(default_indices):
            return indices
        if indices == video_sample_indices:
            return indices
        raise ValueError(
            "native_teacher_frame_indices must provide exactly one anchor per "
            f"Wan latent frame ({len(default_indices)}) or exactly the full policy "
            f"timeline {video_sample_indices}; got {indices}."
        )

    @staticmethod
    def _format_native_teacher_video(native: torch.Tensor) -> torch.Tensor:
        """Convert ``[N,F,3,H,W]`` raw cameras to the batched-teacher layout."""
        if native.ndim != 5 or int(native.shape[2]) != 3:
            raise ValueError(
                f"native_teacher_images must be [N,F,3,H,W], got {tuple(native.shape)}."
            )
        if native.dtype != torch.uint8:
            raise TypeError(
                "native_teacher_images must preserve decoded uint8 pixels, got "
                f"{native.dtype}."
            )
        return native.permute(0, 2, 1, 3, 4).contiguous()

    def _build_without_video_data(self, sample):
        """Build the ordinary model payload from preprocessed non-policy fields."""
        if not self._emit_video_latent_cache_index:
            raise RuntimeError(
                "Image-free loading requires the video-latent cache index."
            )
        action = sample["action"]
        proprio_full = sample["proprio"]
        image_is_pad_full = sample["image_is_pad"]
        action_is_pad = sample["action_is_pad"]
        proprio_is_pad = sample["proprio_is_pad"]
        if image_is_pad_full.ndim != 1 or image_is_pad_full.shape[0] != self.num_frames:
            raise ValueError(
                "Image-free sample image_is_pad shape mismatch: "
                f"{tuple(image_is_pad_full.shape)} != ({self.num_frames},)."
            )
        expected_action_steps = self.num_frames - 1
        if action.ndim != 2 or action.shape[0] != expected_action_steps:
            raise ValueError(
                "Image-free sample action shape mismatch: "
                f"{tuple(action.shape)} must start with {expected_action_steps}."
            )
        if proprio_full.ndim != 2 or proprio_full.shape[0] != self.num_frames:
            raise ValueError(
                "Image-free sample proprio shape mismatch: "
                f"{tuple(proprio_full.shape)} must start with {self.num_frames}."
            )
        if action_is_pad.ndim != 1 or action_is_pad.shape[0] != expected_action_steps:
            raise ValueError(
                "Image-free sample action_is_pad shape mismatch: "
                f"{tuple(action_is_pad.shape)} != ({expected_action_steps},)."
            )
        if proprio_is_pad.ndim != 1 or proprio_is_pad.shape[0] != self.num_frames:
            raise ValueError(
                "Image-free sample proprio_is_pad shape mismatch: "
                f"{tuple(proprio_is_pad.shape)} != ({self.num_frames},)."
            )

        image_is_pad = image_is_pad_full[self.video_sample_indices]
        proprio = proprio_full[:-1, :]
        num_video_frames = len(self.video_sample_indices)
        if num_video_frames <= 1:
            raise ValueError(
                f"`video` must have at least 2 frames, got {num_video_frames}."
            )
        if action.shape[0] % (num_video_frames - 1) != 0:
            raise ValueError(
                "`action` horizon must be divisible by video transitions, got "
                f"{action.shape[0]} and {num_video_frames - 1}"
            )

        task = sample["instruction"]
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)
        context, context_mask = self._get_cached_text_context(instruction)
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)

        from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

        data = {
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": action_is_pad,
            "proprio_is_pad": proprio_is_pad,
            CACHE_INDEX_KEY: int(sample["idx"]),
        }
        if self._emit_action_dim_is_pad:
            data["action_dim_is_pad"] = sample["action_dim_is_pad"]
        return data

    def _get_without_video_once(self, idx):
        """Build the ordinary training payload except for decoded RGB."""
        sample = self.lerobot_dataset.get_without_images(idx)
        return self._build_without_video_data(sample)

    def get_without_video(self, idx):
        """Mirror the public dataset fallback while keeping RGB omitted."""
        if getattr(self.lerobot_dataset, "strict_loading", False):
            return self._get_without_video_once(idx)
        try:
            return self._get_without_video_once(idx)
        except Exception as error:
            print(
                f"Error processing image-free sample idx {idx}: {error}. "
                "Returning a random sample instead."
            )
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            return self._get_without_video_once(random_idx)

    def _get_native_teacher_only_once(self, idx):
        sample = self.lerobot_dataset.get_with_native_teacher_images(idx)
        return self._build_without_video_data(sample)

    def get_native_teacher_only(self, idx):
        """Return cached-policy inputs plus selected native teacher frames."""
        if getattr(self.lerobot_dataset, "strict_loading", False):
            return self._attach_native_teacher(
                self._get_native_teacher_only_once(idx)
            )
        try:
            data = self._get_native_teacher_only_once(idx)
        except Exception as error:
            print(
                f"Error processing native-teacher-only sample idx {idx}: {error}. "
                "Returning a random sample instead."
            )
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get_native_teacher_only_once(random_idx)
        # Contract mismatches fail closed rather than silently switching samples.
        return self._attach_native_teacher(data)

    def get_native_target_cache_only(self, idx):
        """Return non-RGB inputs plus the native target's exact padding mask."""
        data = self.get_without_video(idx)
        positions = self.native_teacher_video_positions
        image_is_pad = data.get("image_is_pad")
        if positions is None or not isinstance(image_is_pad, torch.Tensor):
            raise RuntimeError(
                "Native target cache requires resolved positions and image padding."
            )
        if image_is_pad.ndim != 1 or max(positions) >= int(image_is_pad.shape[0]):
            raise ValueError(
                "Native target cache padding is incompatible with positions "
                f"{positions}: shape={tuple(image_is_pad.shape)}."
            )
        position = torch.as_tensor(positions, dtype=torch.long)
        data["teacher_video_native_is_pad"] = image_is_pad.index_select(
            0, position
        ).bool()
        return data

    def _full_window_video(self, pixel_values):
        """Full-window video (ALL frames, NO 9-frame subsample) -> [C, T, H, W], range [-1, 1].

        Additive path for ``emit_full_video`` (the D4RT 33-frame teacher variant). MIRRORS the
        per-``video`` camera-concat + resize/crop/normalize in :meth:`_get`, but keeps every
        frame of the window. The 9-frame ``video`` path in :meth:`_get` is deliberately left
        byte-for-byte unchanged (zero regression risk on the trained input). ``pixel_values``
        is the raw window ``[num_cameras, T, C, H, W]`` or ``[T, C, H, W]`` (T = num_frames).
        """
        video = pixel_values
        if video.ndim == 5:
            num_cameras = video.shape[0]
        elif video.ndim == 4:
            num_cameras = 1
            video = video.unsqueeze(0)  # [1, T, C, H, W]
        else:
            raise ValueError(
                f"Expected pixel_values [T,C,H,W] or [num_cameras,T,C,H,W], got {video.shape}"
            )
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            bottom = torch.cat([cam_left, cam_right], dim=-1)
            video = torch.cat([cam_top, bottom], dim=-2)
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}."
                )
        else:
            video = video.squeeze(0)
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        return video.permute(1, 0, 2, 3)  # [C, T, H, W], range [-1, 1]

    # fmt: off
    def _apply_color_jitter(self, video):
        """OpenWAM VideoColorJitter on the canvas in [0, 1]: one brightness / contrast / saturation factor per clip,
        each uniform in [1 - f, 1 + f], applied in that order to every frame (PIL Brightness / Contrast / Color)."""
        factors = {key: 1.0 + (2.0 * torch.rand(()).item() - 1.0) * value for key, value in self.color_jitter.items()}
        video = video.to(torch.float32) / 255.0 if video.dtype == torch.uint8 else video.to(torch.float32)
        video = transforms_F.adjust_brightness(video, factors["brightness"])
        video = transforms_F.adjust_contrast(video, factors["contrast"])
        video = transforms_F.adjust_saturation(video, factors["saturation"])
        return video.clamp(0.0, 1.0)

    def _get(self, idx):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if (
                getattr(self.lerobot_dataset, "strict_loading", False)
                or not self.skip_padding_as_possible
            ):
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))

        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 256, 320]
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        if self.color_jitter is not None:
            video = self._apply_color_jitter(video)
            if self.concat_multi_camera == "robotwin":
                # With fewer than three cameras the empty slots of the canvas are zeros. The contrast factor pulls
                # them toward the mean of the frame, and evaluation never jitters, so they are set back to zero.
                real_cameras = getattr(self, "_num_real_cameras", 3)
                if real_cameras < 3:
                    video[..., 256:, 160:] = 0.0
                if real_cameras < 2:
                    video[..., 256:, :160] = 0.0

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

        # Proxy (from lerobot):
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim], to align with action
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {video.shape[1] - 1}"
            )

        task = sample["instruction"]

        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        context, context_mask = self._get_cached_text_context(instruction)
        # NOTE: to keep consistent with wan2.2's behavior
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)

        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if self._emit_action_dim_is_pad:
            action_dim_is_pad = sample.get("action_dim_is_pad")
            if not isinstance(action_dim_is_pad, torch.Tensor):
                raise TypeError(
                    "Action-sidecar loading requires the processor's tensor "
                    "action_dim_is_pad payload."
                )
            data["action_dim_is_pad"] = action_dim_is_pad
        if self._emit_video_latent_cache_index:
            # BaseLerobotDataset records the actual index after any IO retry. The
            # outer retry in __getitem__ also re-enters _get, so this key always
            # identifies the exact video tensor returned in this sample.
            from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

            data[CACHE_INDEX_KEY] = int(sample["idx"])
        if self.emit_full_video:
            # Full (un-subsampled) window for a per-clip teacher (D4RT 33-frame variant);
            # the 9-frame `video` above is unchanged. image_is_pad stays 9-frame (the
            # validity mask is unchanged — the teacher "eats the padding").
            data["video_full"] = self._full_window_video(sample["pixel_values"])
        if self.emit_past_video:
            # Causal past window for per-clip input couplings: K frames
            # oldest → NOW, one eval-replan apart. Same two-stage pipeline as the
            # main window — per-camera processor transforms, then the shared
            # camera-concat + resize/crop + [-1,1] normalize — so the window frames
            # are byte-equivalent to `video` frames of the same timestamps. Episode
            # starts arrive edge-padded by lerobot (repeat frame 0) with the
            # mask in `past_is_pad` (telemetry only — the teacher eats the padding).
            past_pixels = self._processor.transform_image_window(sample["past_images"])
            data["past_video"] = self._full_window_video(past_pixels)
            data["past_is_pad"] = sample["past_image_is_pad"]
        return data
    # fmt: on

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(
            cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt"
        )
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def _attach_native_teacher(self, data):
        if not self.emit_native_teacher_video:
            return data

        sample_idx, native = self.lerobot_dataset.pop_native_teacher_images()
        from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

        cache_idx = data.get(CACHE_INDEX_KEY)
        if cache_idx is not None and int(cache_idx) != sample_idx:
            raise RuntimeError(
                "Native teacher source and frozen-VAE cache refer to different "
                f"dataset samples: teacher={sample_idx}, cache={int(cache_idx)}."
            )
        positions = self.native_teacher_video_positions
        image_is_pad = data.get("image_is_pad")
        if positions is None or not isinstance(image_is_pad, torch.Tensor):
            raise RuntimeError(
                "Native teacher source requires its resolved video positions and "
                "the policy image padding mask."
            )
        if image_is_pad.ndim != 1 or max(positions) >= int(image_is_pad.shape[0]):
            raise ValueError(
                "Native teacher padding mask is incompatible with resolved video "
                f"positions {positions}: shape={tuple(image_is_pad.shape)}."
            )
        position = torch.as_tensor(positions, dtype=torch.long)
        # [N,F,3,H,W] -> [N,3,F,H,W]. DataLoader adds the batch dimension.
        data["teacher_video_native"] = self._format_native_teacher_video(native)
        data["teacher_video_native_is_pad"] = image_is_pad.index_select(
            0, position
        ).bool()
        return data

    def __getitem__(self, idx):
        if getattr(self.lerobot_dataset, "strict_loading", False):
            return self._attach_native_teacher(self._get(idx))
        try:
            data = self._get(idx)
        except Exception as e:
            print(
                f"Error processing sample idx {idx}: {e}. Returning a random sample instead."
            )
            # trace back
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return self._attach_native_teacher(data)
