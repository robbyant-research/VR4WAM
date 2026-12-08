# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Single-space targets exposed through the REPA teacher interface.

The raw interface computes one registered single-space profile online or reads its
dataset-indexed, per-camera pooled targets. Projected interfaces read the state cache
produced by the frozen S-VAE or PCA artifact. All interfaces share the
profile's temporal and camera contract before REPA sees the target.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from vr4wam.research.injection.registry import get_teacher, register_teacher
from vr4wam.research.injection.teachers.base import Teacher
from vr4wam.research.representation.single_space import (
    resample_canvas_tokens_per_view,
)
from vr4wam.research.representation.single_space_state_cache import (
    META_FILENAME,
    PROJECTED_DTYPE,
    PROJECTED_FORMAT,
    ProjectedStateCache,
    projected_cache_description,
)
from vr4wam.research.single_space_profiles import (
    SingleSpaceProfile,
    get_single_space_profile,
    profile_contract,
    validate_profile_teacher_config,
)
from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

_RAW = "raw"
_PROJECTED_MODES = {"semantic_vae", "pca"}
_TARGET_GRID = (3, 7, 14)


def _cached_rgb_groups(
    profile: SingleSpaceProfile, num_latent_frames: int
) -> list[list[int]]:
    config = profile.teacher_config
    frame_mean = (
        config.get("frame_target_mode") == "block_mean"
        and config.get("temporal_mode", "per_frame") == "per_frame"
    )
    strict_vggt = (
        profile.name == "vggt_temporal"
        and config.get("temporal_mode") == "vae_block"
        and profile.target_contract == "independent_camera_strict_temporal_blocks"
    )
    strict_vjepa = (
        profile.name == "vjepa21"
        and config.get("temporal_target_mode") == "vae_block"
        and profile.target_contract == "vjepa_t03_independent_strict_blocks"
    )
    if not (frame_mean or strict_vggt or strict_vjepa):
        raise ValueError(
            "Cached single-space REPA supports frame block-mean targets or "
            "independent strict vggt_temporal/vjepa21 blocks only."
        )
    return [[0]] + [
        list(range(1 + 4 * (index - 1), 1 + 4 * index))
        for index in range(1, int(num_latent_frames))
    ]


def raw_repa_cache_description(
    *,
    profile: SingleSpaceProfile,
    dataset_contract: Mapping,
) -> dict:
    """meta.json of a cache of pooled raw targets (one row per dataset window)."""
    _cached_rgb_groups(profile, _TARGET_GRID[0])
    return {
        "format": PROJECTED_FORMAT,
        "projection_kind": _RAW,
        "profile": profile_contract(profile),
        "dataset": dict(dataset_contract),
        "target_grid": list(_TARGET_GRID),
        "latent_dim": profile.input_dim,
        "normalization": "none",
        "spatial_resample": "adaptive_avg_per_view",
        "storage_dtype": str(PROJECTED_DTYPE),
    }


def encode_raw_repa_targets(
    profile: SingleSpaceProfile,
    teacher: Teacher,
    sample: dict,
    video_meta: dict,
    *,
    pool_in_fp32: bool = False,
) -> torch.Tensor:
    """Keep the online raw target path identical when building a full cache."""
    f, h, w = (int(value) for value in video_meta["grid_size"])
    native = teacher.encode(
        sample,
        {
            "grid_size": profile.native_canvas_grid(f),
            "batch_size": int(video_meta["batch_size"]),
        },
    )
    return resample_canvas_tokens_per_view(
        native.float() if pool_in_fp32 else native,
        profile=profile,
        num_slots=f,
        target_height=h,
        target_width=w // profile.num_views,
    )


def load_video_latent_dataset_contract(cache_dir: str | Path) -> dict:
    """Read the dataset/index contract from the exact Wan-latent cache in use."""

    meta_path = Path(cache_dir) / META_FILENAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Video-latent cache metadata is missing: {meta_path}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    signature = metadata.get("signature")
    dataset_contract = signature.get("data") if isinstance(signature, Mapping) else None
    if not isinstance(dataset_contract, Mapping):
        raise TypeError(
            "Video-latent cache metadata has no signature.data dataset contract."
        )
    return dict(dataset_contract)


@register_teacher("single_space_repa")
class SingleSpaceRepaTeacher(Teacher):
    """Expose a named single-space profile as a frozen REPA target.

    ``raw`` evaluates the profile teacher at its native grid and then average
    pools each camera independently to the Wan token grid, or reads those exact
    pooled targets from a dataset-indexed cache. ``semantic_vae``
    and ``pca`` read the existing projected-state cache; that cache is already
    produced after the same native-grid target construction and per-view
    resampling.
    """

    def __init__(
        self,
        *,
        profile_name: str,
        projection_mode: str,
        out_dim: int | None = None,
        cache_dir: str | None = None,
        encoder_artifact: str | None = None,
        dataset_contract_cache_dir: str | None = None,
        model_id: str | None = None,
        raw_normalization_artifact: str | None = None,
    ) -> None:
        profile = get_single_space_profile(str(profile_name))
        if profile.teacher_name is None:
            raise ValueError(
                f"Single-space REPA requires a VFM profile, got {profile.name!r}."
            )
        mode = str(projection_mode).strip().lower()
        if mode != _RAW and mode not in _PROJECTED_MODES:
            raise ValueError(
                "projection_mode must be raw, semantic_vae, or pca; "
                f"got {projection_mode!r}."
            )
        expected_dim = profile.input_dim if mode == _RAW else 32
        if out_dim is not None and int(out_dim) != expected_dim:
            raise ValueError(
                f"Single-space REPA {mode} output width must be {expected_dim}, "
                f"got {out_dim}."
            )
        super().__init__(expected_dim)

        self.raw_normalizer = None
        if raw_normalization_artifact is not None:
            if mode != _RAW or cache_dir or dataset_contract_cache_dir:
                raise ValueError(
                    "Raw normalization is only supported for online raw states"
                )
            from vr4wam.research.representation.libero_raw_state import (
                LiberoRawStateNormalization,
            )

            self.raw_normalizer = LiberoRawStateNormalization.from_artifact(
                raw_normalization_artifact, profile_name=profile.name
            )

        self.profile = profile
        self.profile_name = profile.name
        self.projection_mode = mode
        self.cache_dir = None if cache_dir is None else str(cache_dir)
        self.encoder_artifact = (
            None if encoder_artifact is None else str(encoder_artifact)
        )
        self.dataset_contract_cache_dir = (
            None
            if dataset_contract_cache_dir is None
            else str(dataset_contract_cache_dir)
        )
        self.video_key = str(self.profile.teacher_config.get("video_key", "video"))
        self.camera_layout = str(
            self.profile.teacher_config.get("camera_layout", "horizontal")
        )
        self.num_cameras = int(self.profile.teacher_config.get("num_cameras", 2))
        self.multicam = str(self.profile.teacher_config.get("multicam", "per_camera"))
        self.register_buffer(
            "_device_anchor", torch.empty(0, dtype=torch.float32), persistent=False
        )
        self._projected_cache: ProjectedStateCache | None = None

        if mode == _RAW:
            if self.encoder_artifact is not None:
                raise ValueError(
                    "Raw single-space REPA does not use an encoder_artifact."
                )
            if self.cache_dir or self.dataset_contract_cache_dir:
                if not self.cache_dir or not self.dataset_contract_cache_dir:
                    raise ValueError(
                        "Cached raw single-space REPA requires cache_dir and "
                        "dataset_contract_cache_dir together."
                    )
                self.raw_teacher = None
                self.cache_mode = "read"
                return
            teacher_config = dict(self.profile.teacher_config)
            if model_id is not None:
                teacher_config["model_id"] = str(model_id)
            validate_profile_teacher_config(
                self.profile,
                teacher_name=str(self.profile.teacher_name),
                teacher_config=teacher_config,
            )
            self.raw_teacher = get_teacher(str(self.profile.teacher_name))(
                **teacher_config
            )
            self.cache_mode = "off"
        else:
            if (
                not self.cache_dir
                or not self.encoder_artifact
                or not self.dataset_contract_cache_dir
            ):
                raise ValueError(
                    f"Projected single-space REPA ({mode}) requires cache_dir and "
                    "encoder_artifact plus dataset_contract_cache_dir."
                )
            self.raw_teacher = None
            self.cache_mode = "read"

    def load(self) -> None:
        """Load the online source only for the raw target arm."""
        if self.raw_teacher is None:
            return
        load = getattr(self.raw_teacher, "load", None)
        if callable(load):
            load()
        self.raw_teacher.eval().requires_grad_(False)

    def prepare_cache(self) -> None:
        """Open the indexed targets after checking that they match this teacher and dataset."""
        if self.cache_mode != "read":
            raise RuntimeError("Online raw single-space REPA has no target cache.")
        cache_root = Path(str(self.cache_dir))
        meta_path = cache_root / META_FILENAME
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Single-space REPA projected-cache metadata is missing: {meta_path}"
            )
        dataset_contract = load_video_latent_dataset_contract(
            str(self.dataset_contract_cache_dir)
        )
        if self.projection_mode == _RAW:
            expected = raw_repa_cache_description(
                profile=self.profile, dataset_contract=dataset_contract
            )
        else:
            from vr4wam.checkpoint_io import resolve_artifact_path

            artifact = Path(resolve_artifact_path(self.encoder_artifact) or str(self.encoder_artifact))
            if not artifact.is_file():
                raise FileNotFoundError(
                    f"Single-space REPA encoder artifact is missing: {artifact}"
                )
            expected = projected_cache_description(
                profile=self.profile,
                dataset_contract=dataset_contract,
                latent_dim=self.out_dim,
                target_grid=_TARGET_GRID,
                projection_kind=self.projection_mode,
            )
        _cached_rgb_groups(self.profile, _TARGET_GRID[0])
        cache = ProjectedStateCache(cache_root, expected=expected, max_open_shards=8)
        if self.projection_mode == _RAW:
            if len(cache) != int(dataset_contract.get("dataset_length", -1)):
                raise ValueError("Raw REPA cache does not cover the full dataset.")
            for shard in cache.shards:
                if shard.get("shape") != [*_TARGET_GRID, self.out_dim]:
                    raise ValueError("Raw REPA cache shard target shape mismatch.")
        self._projected_cache = cache

    def supports_latent_frame_subset(self) -> bool:
        return self.cache_mode == "read"

    @staticmethod
    def _latent_frame_indices(
        video_meta: dict, num_latent_frames: int
    ) -> tuple[int, ...]:
        requested = video_meta.get("_teacher_latent_frame_indices")
        if requested is None:
            return tuple(range(num_latent_frames))
        try:
            selected = tuple(int(index) for index in requested)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "_teacher_latent_frame_indices must contain integer indices."
            ) from error
        if not selected or tuple(sorted(set(selected))) != selected:
            raise ValueError(
                "_teacher_latent_frame_indices must be non-empty, unique, and sorted."
            )
        if selected[0] < 0 or selected[-1] >= int(num_latent_frames):
            raise ValueError(
                "_teacher_latent_frame_indices is outside the target grid."
            )
        return selected

    @staticmethod
    def _restore_frame_tokens(
        compact: torch.Tensor,
        *,
        selected: Sequence[int],
        num_frames: int,
        tokens_per_frame: int,
    ) -> torch.Tensor:
        selected = tuple(int(index) for index in selected)
        if selected == tuple(range(int(num_frames))):
            return compact
        expected = len(selected) * int(tokens_per_frame)
        if compact.ndim != 3 or int(compact.shape[1]) != expected:
            raise ValueError(
                f"Sparse projected target has {compact.shape}; expected N={expected}."
            )
        values = compact.reshape(
            int(compact.shape[0]),
            len(selected),
            int(tokens_per_frame),
            int(compact.shape[2]),
        )
        restored = compact.new_zeros(
            int(compact.shape[0]),
            int(num_frames),
            int(tokens_per_frame),
            int(compact.shape[2]),
        )
        restored[:, list(selected)] = values
        return restored.reshape(
            int(compact.shape[0]),
            int(num_frames) * int(tokens_per_frame),
            int(compact.shape[2]),
        ).contiguous()

    def target_rgb_groups(self, num_latent_frames: int) -> list[list[int]]:
        if self.raw_teacher is not None:
            return self.raw_teacher.target_rgb_groups(num_latent_frames)
        return _cached_rgb_groups(self.profile, num_latent_frames)

    @torch.no_grad()
    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        f, h, w = (int(value) for value in video_meta["grid_size"])
        batch_size = int(video_meta["batch_size"])
        if w % self.num_cameras:
            raise ValueError(
                f"Wan target width {w} is not divisible by {self.num_cameras} cameras."
            )

        if self.raw_teacher is not None:
            tokens = encode_raw_repa_targets(
                self.profile, self.raw_teacher, sample, video_meta,
                pool_in_fp32=self.raw_normalizer is not None,
            )
            if self.raw_normalizer is not None:
                tokens = self.raw_normalizer(tokens, grid_size=(f, h, w))
            return tokens

        if self._projected_cache is None:
            raise RuntimeError("Single-space REPA projected cache is not prepared.")
        indices = sample.get(CACHE_INDEX_KEY)
        if isinstance(indices, torch.Tensor):
            index_list = [int(value) for value in indices.detach().cpu().reshape(-1)]
        elif isinstance(indices, Sequence) and not isinstance(indices, (str, bytes)):
            index_list = [int(value) for value in indices]
        elif indices is not None and batch_size == 1:
            index_list = [int(indices)]
        else:
            raise KeyError(
                f"Projected single-space REPA requires sample[{CACHE_INDEX_KEY!r}]."
            )
        if len(index_list) != batch_size:
            raise ValueError(
                f"Projected-cache index batch {len(index_list)} != B={batch_size}."
            )
        states = torch.stack(
            [self._projected_cache.get_row(index) for index in index_list], dim=0
        )
        expected = (batch_size, f, h, w, self.out_dim)
        if states.dtype is not PROJECTED_DTYPE or tuple(states.shape) != expected:
            raise ValueError(
                "Projected single-space REPA target mismatch: "
                f"got {states.dtype}/{tuple(states.shape)}, expected "
                f"{PROJECTED_DTYPE}/{expected}."
            )
        selected = self._latent_frame_indices(video_meta, f)
        compact = states[:, list(selected)].reshape(
            batch_size, len(selected) * h * w, self.out_dim
        )
        restored = self._restore_frame_tokens(
            compact,
            selected=selected,
            num_frames=f,
            tokens_per_frame=h * w,
        )
        return restored.to(device=self._device_anchor.device, non_blocking=True)


__all__ = [
    "SingleSpaceRepaTeacher",
    "encode_raw_repa_targets",
    "load_video_latent_dataset_contract",
    "raw_repa_cache_description",
]
