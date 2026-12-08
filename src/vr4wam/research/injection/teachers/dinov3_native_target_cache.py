# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Exact indexed cache for H65 native-source DINOv3 REPA targets.

The H65 RoboTwin profile emits three latent-aligned native-camera endpoints at
raw offsets ``[0, 32, 64]``.  REPA aligns only future latent frames, so this
cache stores the exact fp32 DINOv3 targets for physical frames ``+32`` and
``+64`` once and maps overlapping training windows to those rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from vr4wam.research.injection.teachers.grid_cache import teacher_cache_signature
from vr4wam.research.injection.teachers.vggt_native_target_cache import (
    NativeVGGTPhysicalFrameSource,
    NativeVGGTTargetCache,
    NativeVGGTTargetCacheBuilder,
    _callable_sha256,
    _canonical_json,
    _injection_branches,
    mapping_signature,
)
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

SCHEMA = "dinov3-native-target-fp32-v1"
PREFETCHED_TARGET_KEY = "dinov3_native_target_cache_targets"
STORAGE_DTYPE = torch.float32


def native_dinov3_teacher_signature(teacher: Any) -> dict[str, Any]:
    """Pin every teacher/preprocessing field that determines target values."""

    signature = teacher_cache_signature(teacher)
    signature["storage_dtype"] = str(STORAGE_DTYPE)
    signature["video_key"] = str(teacher.video_key)
    return signature


def native_dinov3_target_implementation_signature(
    teacher: Any,
) -> dict[str, str]:
    """Fingerprint the physical decode and final-target production seams."""

    return {
        "physical_frame_decode": _callable_sha256(
            NativeVGGTPhysicalFrameSource.decode_rows
        ),
        "target_batch_encode": _callable_sha256(encode_native_dinov3_targets),
        "explicit_camera_range": _callable_sha256(teacher._explicit_camera_video),
        "backbone_patch_grid": _callable_sha256(teacher._backbone_patch_grid),
        "camera_assembly": _callable_sha256(teacher._assemble_cameras),
        "target_resample": _callable_sha256(teacher._grids_to_tokens),
    }


def native_dinov3_target_cache_signature(
    teacher: Any,
    *,
    data_contract: Mapping[str, Any],
    mapping: Mapping[str, torch.Tensor],
    selected_latent_frames: Sequence[int],
    target_grid_size: Sequence[int],
) -> dict[str, Any]:
    """Pin the exact DINOv3 teacher, data, mapping, and target contract."""

    selected = tuple(int(value) for value in selected_latent_frames)
    if not selected or selected != tuple(sorted(set(selected))):
        raise ValueError(
            f"selected_latent_frames must be unique and increasing, got {selected}."
        )
    grid = tuple(int(value) for value in target_grid_size)
    if len(grid) != 2 or any(value <= 0 for value in grid):
        raise ValueError(f"target_grid_size must be two positive integers, got {grid}.")
    map_sig = mapping_signature(mapping)
    if len(selected) != int(map_sig["num_target_slots"]):
        raise ValueError(
            "Selected latent-frame count does not match mapping target slots: "
            f"{len(selected)} != {map_sig['num_target_slots']}."
        )
    return {
        "schema": SCHEMA,
        "teacher": native_dinov3_teacher_signature(teacher),
        "data": dict(data_contract),
        "mapping": map_sig,
        "selected_latent_frames": list(selected),
        "target_shape": [int(teacher.out_dim), *grid],
        "storage_dtype": str(STORAGE_DTYPE),
        "implementation": native_dinov3_target_implementation_signature(teacher),
    }


@torch.no_grad()
def encode_native_dinov3_targets(
    teacher: Any,
    native_frames: torch.Tensor,
    *,
    target_h: int,
    target_w: int,
    batch_size: int,
) -> torch.Tensor:
    """Apply the exact online native-camera conversion and DINOv3 target path."""

    if (
        native_frames.ndim != 5
        or int(native_frames.shape[1]) != int(teacher.num_cameras)
        or int(native_frames.shape[2]) != 3
        or native_frames.dtype is not torch.uint8
    ):
        raise ValueError(
            "Native DINOv3 cache input must be uint8 [B,N,3,H,W], got "
            f"{native_frames.dtype}/{tuple(native_frames.shape)}."
        )
    batch_size = int(batch_size)
    target_h, target_w = int(target_h), int(target_w)
    if batch_size <= 0 or target_h <= 0 or target_w <= 0:
        raise ValueError("DINOv3 target batch and grid dimensions must be positive.")

    teacher._ensure_loaded()
    outputs: list[torch.Tensor] = []
    for start in range(0, int(native_frames.shape[0]), batch_size):
        native = native_frames[start : start + batch_size].unsqueeze(3)
        tokens = teacher._encode_with_backbone(
            native,
            {
                "grid_size": (1, target_h, target_w),
                "batch_size": int(native.shape[0]),
            },
            teacher._backbone_patch_grid,
        )
        grid = tokens.reshape(
            int(native.shape[0]), target_h, target_w, int(teacher.out_dim)
        ).permute(0, 3, 1, 2)
        expected = (
            int(native.shape[0]),
            int(teacher.out_dim),
            target_h,
            target_w,
        )
        if tuple(grid.shape) != expected or grid.dtype is not STORAGE_DTYPE:
            raise ValueError(
                "Native DINOv3 target has the wrong runtime contract: "
                f"{grid.dtype}/{tuple(grid.shape)} versus {STORAGE_DTYPE}/{expected}."
            )
        outputs.append(grid.detach().to(device="cpu").contiguous())
    return torch.cat(outputs, dim=0)


class NativeDINOv3TargetCacheBuilder(NativeVGGTTargetCacheBuilder):
    """Resumable exact-fp32 DINOv3 target writer."""

    SCHEMA = SCHEMA
    STORAGE_DTYPE = STORAGE_DTYPE
    CACHE_LABEL = "DINOv3"


class NativeDINOv3TargetCache(NativeVGGTTargetCache):
    """Fail-closed lazy-mmap reader for exact native DINOv3 targets."""

    SCHEMA = SCHEMA
    STORAGE_DTYPE = STORAGE_DTYPE
    CACHE_LABEL = "DINOv3"


class NativeDINOv3TargetPrefetchDataset(torch.utils.data.Dataset):
    """Attach exact native DINOv3 target rows inside DataLoader workers."""

    def __init__(self, dataset: Any, cache: NativeDINOv3TargetCache) -> None:
        if len(dataset) != len(cache):
            raise ValueError(
                f"Dataset/cache window counts differ: {len(dataset)} != {len(cache)}."
            )
        self.dataset = dataset
        self.cache = cache

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

        sample = self.dataset[index]
        if CACHE_INDEX_KEY not in sample:
            raise RuntimeError(
                "Native DINOv3 target prefetch requires the actual post-retry "
                "dataset index."
            )
        sample[PREFETCHED_TARGET_KEY] = self.cache.get_window(
            int(sample[CACHE_INDEX_KEY])
        )
        return sample

    def __getattr__(self, name: str) -> Any:
        if name in {"dataset", "cache"}:
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "dataset"), name)


def _selected_native_target_offsets(
    dataset: Any,
    selected_latent_frames: Sequence[int],
) -> tuple[int, ...]:
    """Resolve cached block-last targets from either native payload layout.

    A native DINO cache normally receives one explicit RGB anchor per Wan
    latent, so latent indices can address ``native_teacher_frame_indices``
    directly.  A temporally joint co-teacher instead needs the complete policy
    timeline (``1 + 4k`` RGB frames).  In that layout, DINO's cached H65 targets
    remain the last RGB frame of each Wan block: latent ``t > 0`` maps to policy
    position ``4 * t``.  The cached values do not change; this only validates
    their raw-frame identity against the expanded shared payload.
    """

    native_anchors = getattr(dataset, "native_teacher_frame_indices", None)
    if native_anchors is None:
        raise ValueError("Native DINOv3 cache training has no raw teacher anchors.")
    anchors = tuple(int(value) for value in native_anchors)
    selected = tuple(int(value) for value in selected_latent_frames)
    if not selected or selected != tuple(sorted(set(selected))):
        raise ValueError(
            "Native DINOv3 cache selected latent frames must be unique and "
            f"increasing, got {selected}."
        )

    policy_timeline = getattr(dataset, "video_sample_indices", None)
    if policy_timeline is not None:
        policy_timeline = tuple(int(value) for value in policy_timeline)
    if policy_timeline and anchors == policy_timeline:
        if (len(policy_timeline) - 1) % 4 != 0:
            raise ValueError(
                "A full native policy timeline must contain 1 + 4k frames for "
                f"Wan block-last targets, got {len(policy_timeline)}."
            )
        positions = tuple(0 if index == 0 else 4 * index for index in selected)
        if positions[-1] >= len(policy_timeline):
            raise ValueError(
                "Native DINOv3 cache selected latent frame exceeds the full "
                f"policy timeline: selected={selected}, positions={positions}, "
                f"timeline={policy_timeline}."
            )
        return tuple(policy_timeline[position] for position in positions)

    if selected[-1] >= len(anchors):
        raise ValueError(
            "Native DINOv3 cache selected latent frame exceeds the explicit "
            f"anchor list: selected={selected}, anchors={anchors}."
        )
    return tuple(anchors[index] for index in selected)


def maybe_attach_native_dinov3_target_cache(
    model: Any,
    dataset: Any,
    *,
    cfg: Any | None = None,
) -> Any:
    """Wrap training data when an active native DINOv3 teacher reads cache."""

    injection = getattr(model, "injection", None)
    if injection is None:
        return dataset
    cached_teachers = []
    for branch in _injection_branches(injection):
        teacher = getattr(branch, "teacher", None)
        coupling = getattr(branch, "coupling", None)
        is_loss = not bool(
            getattr(coupling, "is_input_coupling", False)
            or getattr(coupling, "is_expert_coupling", False)
        )
        if (
            is_loss
            and str(getattr(teacher, "cache_mode", "off")) == "read"
            and str(getattr(teacher, "video_key", "video")) == "teacher_video_native"
            and str(getattr(teacher, "prefetched_target_key", ""))
            == PREFETCHED_TARGET_KEY
        ):
            cached_teachers.append(teacher)
    if not cached_teachers:
        return dataset

    cache_dirs = {str(teacher.cache_dir) for teacher in cached_teachers}
    if len(cache_dirs) != 1:
        raise ValueError(
            "One training sample can currently prefetch only one native DINOv3 cache."
        )
    cache = cached_teachers[0]._ensure_grid_cache()
    if not isinstance(cache, NativeDINOv3TargetCache):
        raise TypeError(
            f"Native DINOv3 teacher opened incompatible cache {type(cache).__name__}."
        )
    teacher_signatures = {
        _canonical_json(native_dinov3_teacher_signature(teacher))
        for teacher in cached_teachers
    }
    if len(teacher_signatures) != 1:
        raise ValueError(
            "Teachers sharing one native DINOv3 cache have different contracts."
        )
    if cfg is None:
        raise ValueError(
            "Native DINOv3 cache attachment requires the resolved training config."
        )

    from omegaconf import OmegaConf

    from vr4wam.utils.video_latent_cache import build_dataset_index_contract

    data_cfg = OmegaConf.select(cfg, "data.train", default=None)
    if data_cfg is None:
        raise ValueError("Native DINOv3 target caching requires cfg.data.train.")
    data_contract = build_dataset_index_contract(data_cfg, dataset)
    expected_signature = native_dinov3_target_cache_signature(
        cached_teachers[0],
        data_contract=data_contract,
        mapping=cache.mapping,
        selected_latent_frames=cache.selected_latent_frames,
        target_grid_size=cache.target_shape[-2:],
    )
    if expected_signature != cache.signature:
        raise ValueError(
            "Native DINOv3 cache does not match the resolved data, teacher, "
            "mapping, or implementation contract."
        )

    source = NativeVGGTPhysicalFrameSource(dataset)
    if not torch.equal(source.episode_starts, cache.mapping["episode_starts"]):
        raise ValueError("Native DINOv3 cache episode starts differ from the dataset.")
    if not torch.equal(source.episode_stops, cache.mapping["episode_stops"]):
        raise ValueError("Native DINOv3 cache episode stops differ from the dataset.")
    expected_offsets = _selected_native_target_offsets(
        dataset, cache.selected_latent_frames
    )
    found_offsets = tuple(
        int(value) for value in cache.mapping["target_offsets"].tolist()
    )
    if expected_offsets != found_offsets:
        raise ValueError(
            "Native DINOv3 cache raw offsets differ from training: "
            f"cache={found_offsets}, train={expected_offsets}."
        )
    if not hasattr(dataset, "enable_video_latent_cache_index"):
        raise TypeError(
            "Native DINOv3 caching requires a dataset that can emit the exact "
            "post-retry sample index."
        )
    dataset.enable_video_latent_cache_index()
    wrapped = NativeDINOv3TargetPrefetchDataset(dataset, cache)
    logger.info(
        "Native DINOv3 cache enabled: %s (%d windows, %d rows, shape=%s).",
        Path(cache.cache_dir),
        cache.num_windows,
        cache.num_rows,
        cache.target_shape,
    )
    return wrapped
