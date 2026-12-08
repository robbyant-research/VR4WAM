#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Build raw feature caches (for PCA/S-VAE fitting) or projected single-space state caches (for policy training)."""

from __future__ import annotations

import json
import logging
import os
import random
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.utils.data import DataLoader, Dataset, Subset

from vr4wam.models.wan22.helpers.loader import load_wan22_vae
from vr4wam.models.wan22.state_projection import FrozenPCAProjection
from vr4wam.research.representation.camera_state_layout import pool_robotwin_rows
from vr4wam.research.representation.full_cache_pca import (
    StreamedPCAMoments,
    fit_streamed_pca_artifact,
)
from vr4wam.research.representation.semantic_vae import FrozenSemanticVAEEncoder
from vr4wam.research.representation.single_space import (
    build_profile_teacher,
    canvas_tokens_to_view_rows,
    encode_profile_targets,
    get_single_space_profile,
    project_pca_to_policy_canvas,
)
from vr4wam.research.representation.single_space_state_cache import (
    COMPLETE_FILENAME,
    PROJECTED_DTYPE,
    RAW_ACTION_FORMAT,
    RAW_DTYPE,
    ProjectedStateCacheWriter,
    RawActionCacheWriter,
    RawFeatureCacheWriter,
    check_projection_artifact,
    decode_failure_policy_contract,
    finalize_projected_state_cache,
    finalize_raw_feature_cache,
    load_single_space_projection,
    projected_cache_description,
    raw_cache_description,
    single_space_dataset_contract,
    validate_projected_state_cache,
    validate_raw_feature_cache,
)
from vr4wam.research.single_space_profiles import (
    derived_readout_channels,
    profile_contract,
    validate_compressor_profile,
    validate_single_space_latent_dim,
    validate_single_space_pca_profile,
)
from vr4wam.utils import misc
from vr4wam.utils.config_resolvers import register_default_resolvers
from vr4wam.utils.video_latent_cache import (
    CACHE_INDEX_KEY,
    build_dataset_index_contract,
)

register_default_resolvers()
LOGGER = logging.getLogger("single_space_state_cache")
DECODE_FAILURE_KEY = "_single_space_decode_failure"


class _IndexedDataset(Dataset):
    def __init__(
        self,
        dataset: Dataset,
        decode_failure_policy: Mapping[str, Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.decode_failure_policy = decode_failure_policy

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        try:
            sample = self.dataset[index]
        except Exception as error:
            # Classify in the worker, where the original exception chain survives.
            if self.decode_failure_policy is None or _video_decode_error(error) is None:
                raise
            return self._decode_failure(index, error)
        if not isinstance(sample, dict):
            raise TypeError("Single-space cache requires dictionary samples.")
        sample = dict(sample)
        sample["_single_space_dataset_index"] = int(index)
        return sample

    def _decode_failure(self, index: int, error: BaseException) -> dict[str, Any]:
        dataset, canonical = self.dataset, int(index)
        if isinstance(dataset, Subset):
            dataset, canonical = dataset.dataset, int(dataset.indices[index])
        videos = _window_failing_videos(dataset, canonical)
        allowed = set(self.decode_failure_policy["allowed_videos"])
        if not videos or not set(videos) <= allowed:
            raise RuntimeError(
                f"Window {canonical} failed to decode outside the allowlist: "
                f"{sorted(set(videos) - allowed) or 'no camera reproduced it'}."
            ) from error
        record = {
            "index": canonical,
            "videos": sorted(videos),
            "error": _decode_error_text(error),
        }
        return {
            "_single_space_dataset_index": int(index),
            DECODE_FAILURE_KEY: json.dumps(record, sort_keys=True),
        }


def _video_decode_error(error: BaseException) -> BaseException | None:
    """Return PyAV's InvalidDataError from an explicit cause chain, if any."""

    import av

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, av.error.InvalidDataError):
            return current
        seen.add(id(current))
        current = current.__cause__
    return None


def _decode_error_text(error: BaseException) -> str:
    cause = _video_decode_error(error) or error
    return f"{type(cause).__name__}: {cause}"


def _require_decode_failure_attribution(dataset: Any) -> None:
    source = getattr(dataset, "lerobot_dataset", None)
    sources = getattr(getattr(source, "multi_dataset", None), "_datasets", None)
    required = (
        "num_frames", "hf_dataset", "episodes", "delta_indices", "root", "meta",
        "_get_query_indices", "_get_query_timestamps", "_query_videos",
    )
    if (
        not hasattr(source, "strict_loading")
        or not sources
        or any(not hasattr(item, name) for item in sources for name in required)
    ):
        raise TypeError(
            "decode_failure_policy requires a RobotVideoDataset over LeRobot sources."
        )


def _window_failing_videos(dataset: Any, index: int) -> list[str]:
    """Re-decode each camera of one window to name the video(s) that fail."""

    sources = dataset.lerobot_dataset.multi_dataset._datasets
    local = int(index)
    for source in sources:
        if local < int(source.num_frames):
            break
        local -= int(source.num_frames)
    else:
        raise IndexError(index)
    # Mirror LeRobotDataset.__getitem__'s exact query, one camera at a time.
    item = source.hf_dataset[local]
    episode = int(item["episode_index"].item())
    query = None
    if source.delta_indices is not None:
        position = (
            source.episodes.index(episode) if source.episodes is not None else episode
        )
        query, _ = source._get_query_indices(local, position)
    timestamps = source._get_query_timestamps(item["timestamp"].item(), query)
    failing = []
    for key, values in timestamps.items():
        try:
            source._query_videos({key: values}, episode)
        except Exception as error:
            if _video_decode_error(error) is None:
                raise
            video = Path(source.meta.get_video_file_path(episode, key)).as_posix()
            failing.append(f"{Path(source.root).name}/{video}")
    return failing


def _evidence_videos(path: Path) -> list[str]:
    """Read undecodable-video keys from a full-decode audit (list or summary)."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("invalid_videos") if isinstance(payload, Mapping) else payload
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} lists no invalid videos.")
    videos = []
    for record in records:
        if (
            not isinstance(record, Mapping)
            or record.get("valid") is not False
            or not isinstance(record.get("relative_path"), str)
        ):
            raise ValueError(f"{path} has a malformed invalid-video record.")
        videos.append(record["relative_path"])
    return videos


def _decode_failure_policy(settings: DictConfig) -> dict[str, Any] | None:
    """Parse the opt-in placeholder policy; absent keeps the retry check fatal."""

    block = settings.get("decode_failure_policy")
    if block is None:
        return None
    keys = set(block)
    unknown = sorted(
        keys - {"mode", "allowed_videos", "allowed_videos_json", "max_invalid_windows"}
    )
    if unknown:
        raise ValueError(f"Unknown decode_failure_policy keys: {unknown}.")
    mode = str(block.get("mode", "")).strip().lower()
    if mode == "off":
        if keys != {"mode"}:
            raise ValueError("decode_failure_policy.mode=off takes no other keys.")
        return None
    if mode != "placeholder":
        raise ValueError("decode_failure_policy.mode must be off or placeholder.")
    videos = [str(video) for video in (block.get("allowed_videos") or [])]
    evidence = block.get("allowed_videos_json")
    if evidence:
        videos.extend(_evidence_videos(Path(str(evidence))))
    return decode_failure_policy_contract(videos, block.get("max_invalid_windows"))


def _pop_decode_failure(
    sample: dict[str, Any], *, expected: int
) -> dict[str, Any] | None:
    marker = sample.pop(DECODE_FAILURE_KEY, None)
    if marker is None:
        return None
    if not isinstance(marker, (list, tuple)) or len(marker) != 1:
        raise TypeError("Decode-failure marker must be one collated record.")
    record = json.loads(marker[0])
    if int(record["index"]) != int(expected):
        raise RuntimeError(
            f"Decode-failure marker for {record['index']} arrived at {expected}."
        )
    return record


def _init_distributed(
    *, timeout_minutes: int = 60
) -> tuple[int, int, int, torch.device]:
    timeout_minutes = int(timeout_minutes)
    if timeout_minutes <= 0:
        raise ValueError("Distributed timeout must be positive.")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Single-space cache construction requires CUDA.")
    torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=timedelta(minutes=timeout_minutes),
        )
    return rank, world_size, local_rank, torch.device("cuda", local_rank)


def _seed(seed: int, rank: int) -> None:
    value = int(seed) + int(rank)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _rank0_call_or_raise(rank: int, function, *, context: str) -> Any:
    """Broadcast rank-zero lifecycle failures before peers enter another barrier."""

    payload: list[dict[str, Any] | None] = [None]
    if rank == 0:
        try:
            payload[0] = {"value": function(), "error": None}
        except Exception as error:
            payload[0] = {
                "value": None,
                "error": f"{type(error).__name__}: {error}",
            }
    if dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    result = payload[0]
    if not isinstance(result, dict) or result.get("error"):
        raise RuntimeError(
            f"Rank-zero {context} failed: "
            f"{None if not isinstance(result, dict) else result.get('error')}"
        )
    return result.get("value")


def _selected_indices(length: int, count: int, seed: int) -> list[int]:
    if count <= 0 or count > length:
        raise ValueError(
            f"Requested {count} windows from a dataset of length {length}."
        )
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randperm(length, generator=generator)[:count].tolist()


def _rank_slice(values: Sequence[int], rank: int, world_size: int) -> list[int]:
    start = len(values) * int(rank) // int(world_size)
    end = len(values) * (int(rank) + 1) // int(world_size)
    return [int(value) for value in values[start:end]]


def _move_sample_video(sample: dict[str, Any], device: torch.device) -> dict[str, Any]:
    result = dict(sample)
    video = result.get("video")
    if not isinstance(video, torch.Tensor):
        raise TypeError("Cache sample has no tensor video.")
    result["video"] = video.to(device=device, non_blocking=True)
    return result


def _load_source(profile, device: torch.device):
    if profile.teacher_name is None:
        vae, path = load_wan22_vae(
            device=str(device),
            torch_dtype=torch.bfloat16,
            redirect_common_files=False,
        )
        vae.eval().requires_grad_(False)
        return None, vae, path
    teacher = build_profile_teacher(profile, device=device)
    load = getattr(teacher, "load", None)
    if not callable(load):
        raise TypeError(f"Teacher {type(teacher).__name__} does not provide load().")
    load()
    return teacher, None, str(getattr(teacher, "model_id", "unknown"))


def _dataset_configs(
    cfg: DictConfig, *, val_fraction: float
) -> tuple[DictConfig, DictConfig]:
    dataset_target = OmegaConf.select(cfg, "data.train.base_dataset._target_", default="")
    if dataset_target.endswith("AgiBotWindowDataset"):
        if val_fraction != 0.0:
            raise ValueError(
                "AgiBot uses the frozen episode split, not a new validation fraction."
            )
        train = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
        validation = OmegaConf.create(OmegaConf.to_container(cfg.data.val, resolve=True))
        if (
            train.base_dataset.split != "train"
            or validation.base_dataset.split != "validation"
        ):
            raise ValueError(
                "AgiBot codec train/validation data sources are not disjoint splits."
            )
        return train, validation
    OmegaConf.update(
        cfg, "data.train.val_set_proportion", float(val_fraction), merge=False
    )
    OmegaConf.update(cfg, "data.train.is_training_set", True, merge=False)
    train = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    validation = OmegaConf.create(OmegaConf.to_container(train, resolve=True))
    validation.is_training_set = False
    return train, validation


_ACTION_PROCESSOR_FIELDS = (
    "_target_",
    "action_output_dim",
    "action_state_transforms",
    "action_state_merger",
    "delta_action_dim_mask",
    "use_stepwise_action_norm",
    "norm_default_mode",
    "norm_exception_mode",
)


def _action_target_contract(train_cfg: DictConfig) -> dict[str, Any]:
    """Describe how the cached actions were normalized."""

    plain_cfg = OmegaConf.to_container(train_cfg, resolve=True)
    if not isinstance(plain_cfg, Mapping):
        raise TypeError("Action-cache data config must be mapping-like.")
    processor = plain_cfg.get("processor")
    if not isinstance(processor, Mapping):
        raise TypeError("Action-cache processor config must be mapping-like.")
    stats_value = plain_cfg.get("pretrained_norm_stats")
    if not isinstance(stats_value, str) or not stats_value.strip():
        raise ValueError(
            "Chunk-IDM cache construction requires fixed pretrained_norm_stats."
        )
    stats_path = Path(stats_value).expanduser().resolve()
    if not stats_path.is_file():
        raise FileNotFoundError(
            f"Chunk-IDM normalization stats are missing: {stats_path}"
        )
    shape_meta = processor.get("shape_meta")
    if not isinstance(shape_meta, Mapping):
        raise TypeError("Action-cache processor has no shape_meta mapping.")
    action_shape = shape_meta.get("action")
    if action_shape is None:
        raise ValueError("Action-cache processor has no action shape contract.")
    return {
        "source": "VR4WAMProcessor.normalized_action",
        "normalization_stats": {"path": str(stats_path)},
        "processor": {
            key: processor.get(key) for key in _ACTION_PROCESSOR_FIELDS
        },
        "action_shape_meta": action_shape,
    }


def _extract_action_sidecar_batch(
    sample: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    action = sample.get("action")
    action_is_pad = sample.get("action_is_pad")
    action_dim_is_pad = sample.get("action_dim_is_pad")
    if not isinstance(action, torch.Tensor) or not isinstance(
        action_is_pad, torch.Tensor
    ):
        raise TypeError("IDM raw cache requires action tensors and masks.")
    if not isinstance(action_dim_is_pad, torch.Tensor):
        raise TypeError(
            "IDM raw cache requires the dataset action-dimension padding mask."
        )
    if int(action.shape[0]) != 1:
        raise ValueError("Raw-cache action loader must use batch size one.")
    return action[0], action_is_pad[0], action_dim_is_pad[0]


def _loader(
    dataset: Dataset,
    *,
    workers: int,
    decode_failure_policy: Mapping[str, Any] | None = None,
) -> DataLoader:
    return DataLoader(
        _IndexedDataset(dataset, decode_failure_policy),
        batch_size=1,
        shuffle=False,
        num_workers=int(workers),
        pin_memory=True,
        persistent_workers=int(workers) > 0,
        drop_last=False,
    )


def _enable_and_verify_cache_indices(dataset: Dataset) -> None:
    enable = getattr(dataset, "enable_video_latent_cache_index", None)
    if not callable(enable):
        raise TypeError(
            "Single-space cache construction requires actual dataset-index emission."
        )
    enable()


def _enable_and_verify_action_dimension_masks(dataset: Dataset) -> None:
    enable = getattr(dataset, "enable_action_dimension_padding_mask", None)
    if not callable(enable):
        raise TypeError(
            "Chunk-IDM cache construction requires exact processor action-dimension masks."
        )
    enable()


def _pop_actual_index(sample: dict[str, Any], *, expected: int) -> None:
    sample.pop("_single_space_dataset_index", None)
    actual = sample.pop(CACHE_INDEX_KEY, None)
    if not isinstance(actual, torch.Tensor) or actual.numel() != 1:
        raise TypeError("Cache sample has no scalar post-retry dataset index.")
    actual_index = int(actual.item())
    if actual_index != int(expected):
        raise RuntimeError(
            "Dataset retry changed a cache-building sample: "
            f"requested={int(expected)}, returned={actual_index}. Rebuild only after "
            "the underlying sample is readable."
        )


def _raw_plan(
    *,
    cfg: DictConfig,
    settings: DictConfig,
    profile,
    output: Path,
    rank: int,
):
    """Datasets, window selection and raw-cache description shared by raw and streamed PCA."""
    train_windows = int(settings.get("train_windows", 1024))
    validation_windows = int(settings.get("validation_windows", 128))
    dataset_seed = int(settings.get("dataset_seed", 42))
    val_fraction = float(settings.get("val_fraction", 0.02))
    include_actions = bool(settings.get("include_actions", False))
    train_cfg, validation_cfg = _dataset_configs(cfg, val_fraction=val_fraction)
    dataset_configs = {"train": train_cfg, "validation": validation_cfg}
    datasets = {
        "train": instantiate(train_cfg),
        "validation": instantiate(validation_cfg),
    }
    for dataset in datasets.values():
        _enable_and_verify_cache_indices(dataset)
        if include_actions:
            _enable_and_verify_action_dimension_masks(dataset)
    requested = {"train": train_windows, "validation": validation_windows}
    if settings.get("sampling") == "one_window_per_episode":
        from vr4wam.research.representation.agibot_codec_data import (
            build_codec_window_manifest,
            codec_window_indices,
        )

        source_manifest = Path(str(train_cfg.base_dataset.manifest_path))
        selection = build_codec_window_manifest(
            json.loads(source_manifest.read_text()), seed=dataset_seed
        )
        selected_by_split = {
            split: codec_window_indices(selection, split) for split in datasets
        }
        if any(len(selected_by_split[split]) != requested[split] for split in datasets):
            raise ValueError("Codec window budget must cover every declared episode exactly once.")
        def write_window_manifest() -> None:
            output.mkdir(parents=True, exist_ok=True)
            selection_path = output / "window_manifest.json"
            if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
                raise ValueError("Existing codec windows differ from the frozen selection.")
            selection_path.write_text(json.dumps(selection, indent=2) + "\n")

        _rank0_call_or_raise(rank, write_window_manifest, context="codec window selection")
    else:
        selected_by_split = {
            split: _selected_indices(
                len(dataset), requested[split],
                dataset_seed + (0 if split == "train" else 10_000),
            )
            for split, dataset in datasets.items()
        }
    action_contract = None
    if include_actions:
        action_contract = {
            "format": RAW_ACTION_FORMAT,
            "horizon": int(train_cfg.num_frames) - 1,
            "action_dim": int(train_cfg.processor.action_output_dim),
            "normalization": "dataset_processor_normalized_action",
            "state_slots": 3,
            "actions_per_transition": (int(train_cfg.num_frames) - 1) // 2,
            "padding": "action_is_pad_and_action_dim_is_pad",
            "target_contract": _action_target_contract(train_cfg),
        }
        if int(action_contract["horizon"]) % 2:
            raise ValueError("Chunk-IDM requires an even action horizon.")
    description = raw_cache_description(
        profile=profile,
        train_windows=train_windows,
        validation_windows=validation_windows,
        dataset_seed=dataset_seed,
        val_fraction=val_fraction,
        dataset_contracts={
            split: build_dataset_index_contract(dataset_configs[split], dataset)
            for split, dataset in datasets.items()
        },
        action_contract=action_contract,
    )
    return datasets, selected_by_split, description, include_actions


def _write_raw(
    *,
    cfg: DictConfig,
    settings: DictConfig,
    profile,
    output: Path,
    rank: int,
    world_size: int,
    device: torch.device,
    teacher,
    vae,
) -> None:
    datasets, selected_by_split, description, include_actions = _raw_plan(
        cfg=cfg,
        settings=settings,
        profile=profile,
        output=output,
        rank=rank,
    )
    if (output / COMPLETE_FILENAME).is_file():
        _rank0_call_or_raise(
            rank,
            lambda: validate_raw_feature_cache(output, expected=description),
            context="raw-cache validation",
        )
        if rank == 0:
            LOGGER.info("Raw cache already complete: %s", output)
        return

    workers = int(settings.get("num_workers", 4))
    for split, dataset in datasets.items():
        selected = selected_by_split[split]
        local_indices = _rank_slice(selected, rank, world_size)
        writer = RawFeatureCacheWriter(
            output,
            description=description,
            split=split,
            rank=rank,
            rows_per_shard=int(settings.get("raw_rows_per_shard", 48)),
        )
        action_writer = (
            RawActionCacheWriter(
                output,
                description=description,
                split=split,
                rank=rank,
            )
            if include_actions
            else None
        )
        for batch_index, sample in enumerate(
            _loader(Subset(dataset, local_indices), workers=workers), start=1
        ):
            dataset_index = local_indices[batch_index - 1]
            _pop_actual_index(sample, expected=dataset_index)
            if action_writer is not None:
                action, action_is_pad, action_dim_is_pad = (
                    _extract_action_sidecar_batch(sample)
                )
                action_writer.add(
                    dataset_index=dataset_index,
                    action=action,
                    action_is_pad=action_is_pad,
                    action_dim_is_pad=action_dim_is_pad,
                )
            sample = _move_sample_video(sample, device)
            tokens = encode_profile_targets(
                profile,
                sample,
                teacher=teacher,
                vae=vae,
                device=device,
            )
            rows = canvas_tokens_to_view_rows(
                tokens,
                profile=profile,
                num_slots=3,
            )
            writer.add(rows)
            if batch_index % 25 == 0:
                LOGGER.info(
                    "raw profile=%s split=%s rank=%d windows=%d/%d",
                    profile.name,
                    split,
                    rank,
                    batch_index,
                    len(local_indices),
                )
        action_shard = action_writer.close() if action_writer is not None else None
        writer.close(action_shard=action_shard)
    if dist.is_initialized():
        dist.barrier()
    _rank0_call_or_raise(
        rank,
        lambda: finalize_raw_feature_cache(
            output,
            description=description,
            world_size=world_size,
        ),
        context="raw-cache finalization",
    )


STREAMED_PCA_PROTOCOL = "single_space_visual_pca_stage1_streamed_v1"
STREAMED_PCA_DESCRIPTION_FILENAME = "raw_description.json"


def _fit_streamed_pca(
    *,
    cfg: DictConfig,
    settings: DictConfig,
    profile,
    output: Path,
    rank: int,
    world_size: int,
    device: torch.device,
    teacher,
    vae,
) -> None:
    """Fit the PCA32 adapter while extracting train features, without writing a raw cache.

    The fit sees exactly the tokens the raw cache would hold (same frozen windows and
    rows, rounded to its fp16 storage dtype) and yields the full-cache PCA artifact
    that ``fit_single_space_pca.py`` would fit from that cache.
    """
    validate_single_space_pca_profile(profile.name)
    latent_dim = int(settings.get("latent_dim", 32))
    if latent_dim != 32:
        raise ValueError("The single-space PCA interface is fixed at 32 dimensions.")
    if (output / COMPLETE_FILENAME).is_file():
        raise FileExistsError(f"Streamed PCA output is already complete: {output}")
    datasets, selected_by_split, description, include_actions = _raw_plan(
        cfg=cfg,
        settings=settings,
        profile=profile,
        output=output,
        rank=rank,
    )
    if include_actions:
        raise ValueError("A streamed PCA fit takes no action sidecar.")
    # CPU moments merge over Gloo; ranks that finish early wait here for the slowest one.
    group = (
        dist.new_group(
            backend="gloo",
            timeout=timedelta(minutes=int(settings.get("moment_merge_timeout_minutes", 720))),
        )
        if dist.is_initialized()
        else None
    )
    rows_per_window = 3 * profile.num_views
    pooled = profile.policy_camera_layout == "robotwin"
    moments = StreamedPCAMoments(profile.input_dim, separate_calibration=pooled)
    selected = selected_by_split["train"]
    local_indices = _rank_slice(selected, rank, world_size)
    workers = int(settings.get("num_workers", 4))
    for batch_index, sample in enumerate(
        _loader(Subset(datasets["train"], local_indices), workers=workers), start=1
    ):
        _pop_actual_index(sample, expected=local_indices[batch_index - 1])
        sample = _move_sample_video(sample, device)
        tokens = encode_profile_targets(profile, sample, teacher=teacher, vae=vae, device=device)
        rows = canvas_tokens_to_view_rows(tokens, profile=profile, num_slots=3)
        if int(rows.shape[0]) != rows_per_window:
            raise ValueError(f"Expected {rows_per_window} rows per window, got {int(rows.shape[0])}.")
        # Round as the raw cache stores rows; every window starts on camera 0 (rows % 3).
        rows = rows.detach().to(dtype=RAW_DTYPE).to(dtype=torch.float32)
        calibration = (
            pool_robotwin_rows(
                rows,
                row_indices=torch.arange(rows_per_window),
                source_grid=profile.native_grid,
                target_grid=profile.policy_grid,
            )
            if pooled
            else None
        )
        moments.add(rows.reshape(-1, profile.input_dim), calibration)
        if batch_index % 25 == 0:
            LOGGER.info(
                "streamed pca profile=%s rank=%d windows=%d/%d",
                profile.name,
                rank,
                batch_index,
                len(local_indices),
            )
    tokens_per_row = int(profile.native_grid[0]) * int(profile.native_grid[1])
    receipt = {
        "format": "streamed_raw_rows_v1",
        "storage_dtype": str(RAW_DTYPE),
        "train_windows": len(selected),
        "rows": len(selected) * rows_per_window,
        "tokens": len(selected) * rows_per_window * tokens_per_row,
        "world_size": int(world_size),
    }
    artifact = fit_streamed_pca_artifact(
        moments,
        output_dim=latent_dim,
        expected_tokens=receipt["tokens"],
        source={"raw_cache_dir": None, "stream_receipt": receipt},
        distributed=dist.is_initialized(),
        group=group,
    )

    def publish() -> dict[str, Any]:
        metadata = {
            "profile": profile.name,
            "profile_contract": profile_contract(profile),
            "projection_kind": "pca",
            "stage1_objective": "full_training_cache_centered_pca",
            "normalization": "full_training_cache_per_channel_zscore",
            "spatial_resample": "adaptive_avg_per_view_after_pca",
            "raw_cache_written": False,
        }
        if pooled:
            metadata["normalization"] = "pooled_training_grid_per_channel_zscore"
            metadata["spatial_resample"] = "adaptive_avg_native_views_to_robotwin"
        artifact["metadata"] = metadata
        encoder_path = output / "encoder.pt"
        torch.save(artifact, encoder_path)
        projection = FrozenPCAProjection.from_artifact(encoder_path)
        if (projection.input_dim, projection.output_dim) != (profile.input_dim, latent_dim):
            raise RuntimeError("PCA artifact failed its dimension round-trip.")
        (output / STREAMED_PCA_DESCRIPTION_FILENAME).write_text(
            json.dumps(description, indent=2, sort_keys=True) + "\n"
        )
        complete = {
            "protocol": STREAMED_PCA_PROTOCOL,
            "profile": profile.name,
            "fit": {
                "architecture": {"input_dim": profile.input_dim, "latent_dim": latent_dim},
                "fit_scope": "all_training_tokens_streamed_without_raw_cache",
                "algorithm": "full_cache_covariance_eigh",
                "moment_accumulation_dtype": "float64",
                "output_zscore": True,
            },
            "encoder": encoder_path.name,
            "fit_token_count": int(artifact["fit_token_count"]),
            "retained_variance": float(artifact["explained_variance_ratio"].sum()),
            "stream_receipt": receipt,
        }
        (output / COMPLETE_FILENAME).write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")
        return {"retained_variance": complete["retained_variance"], "tokens": complete["fit_token_count"]}

    result = _rank0_call_or_raise(rank, publish, context="streamed PCA publication")
    if rank == 0:
        LOGGER.info(
            "SINGLE_SPACE_STREAMED_PCA_COMPLETE profile=%s dim=%d tokens=%d retained_variance=%.6f",
            profile.name,
            latent_dim,
            result["tokens"],
            result["retained_variance"],
        )
    if group is not None:
        dist.destroy_process_group(group)


def _derived_readout_plan(settings: DictConfig, profile, output: Path) -> list[dict[str, Any]]:
    """Readouts whose targets are a channel subset of ``profile``'s targets (one shared forward).

    Each entry names a profile, its own PCA artifact and its own output directory; the
    channel map comes from ``derived_readout_channels``, which fails unless the readout
    is exactly a per-layer block selection of the main profile's targets.
    """
    entries = settings.get("derived_readouts") or []
    plan: list[dict[str, Any]] = []
    outputs = {str(output.resolve())}
    for entry in entries:
        readout = get_single_space_profile(str(entry["profile"]))
        validate_compressor_profile(readout)
        target = Path(str(entry["output_dir"])).resolve()
        if str(target) in outputs:
            raise ValueError("Every derived readout needs its own output directory.")
        outputs.add(str(target))
        plan.append(
            {
                "profile": readout,
                "channels": derived_readout_channels(profile, readout),
                "encoder_artifact": Path(str(entry["encoder_artifact"])).resolve(),
                "output": target,
            }
        )
    if len({item["profile"].name for item in plan}) != len(plan):
        raise ValueError("A derived readout is listed twice.")
    return plan


def _write_projected(
    *,
    cfg: DictConfig,
    settings: DictConfig,
    profile,
    output: Path,
    rank: int,
    world_size: int,
    device: torch.device,
    teacher,
    vae,
) -> None:
    projection_mode = str(settings.get("projection_mode", "semantic_vae")).lower()
    decode_failure_policy = _decode_failure_policy(settings)
    derived = _derived_readout_plan(settings, profile, output)
    if derived and projection_mode != "pca":
        raise ValueError("Derived readouts are PCA caches.")
    derived_only = bool(settings.get("derived_only", False))
    if derived_only and not derived:
        raise ValueError("derived_only needs derived_readouts.")
    OmegaConf.update(cfg, "data.train.val_set_proportion", 0.0, merge=False)
    OmegaConf.update(cfg, "data.train.is_training_set", True, merge=False)
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    dataset = instantiate(data_cfg)
    _enable_and_verify_cache_indices(dataset)
    if decode_failure_policy is not None:
        _require_decode_failure_attribution(dataset)
        # Surface each window's own failure; a legacy retry would hide it.
        dataset.lerobot_dataset.strict_loading = True
    dataset_contract = single_space_dataset_contract(data_cfg, dataset)

    def prepare_target(target_profile, encoder_path: Path, target_output: Path, channels):
        encoder = load_single_space_projection(
            encoder_path,
            mode=projection_mode,
        ).to(device=device)
        if isinstance(encoder, FrozenSemanticVAEEncoder):
            encoder = encoder.to(dtype=torch.bfloat16)
        latent_dim = validate_single_space_latent_dim(
            int(settings.get("latent_dim", encoder.output_dim))
        )
        if encoder.input_dim != target_profile.input_dim or encoder.output_dim != latent_dim:
            raise ValueError(
                "Projected cache requires a matching projection with "
                f"input_dim={target_profile.input_dim} and latent_dim={latent_dim}."
            )
        if (
            isinstance(encoder, FrozenSemanticVAEEncoder)
            and encoder.resample_mode != "adaptive_avg"
        ):
            raise ValueError("Projected cache requires adaptive-average S-VAE resampling.")
        check_projection_artifact(encoder, profile=target_profile)
        policy_grid = tuple(target_profile.policy_grid or (7, 14))
        description = projected_cache_description(
            profile=target_profile,
            dataset_contract=dataset_contract,
            encoder_artifact=encoder_path,
            latent_dim=latent_dim,
            projection_kind=projection_mode,
            target_grid=(3, *policy_grid),
        )
        return {
            "profile": target_profile,
            "output": target_output,
            "encoder": encoder,
            "description": description,
            "latent_dim": latent_dim,
            "policy_grid": policy_grid,
            "channels": (
                None
                if channels is None
                else torch.as_tensor(channels, dtype=torch.long, device=device)
            ),
        }

    targets = [] if derived_only else [
        prepare_target(
            profile,
            Path(str(settings.encoder_artifact)).resolve(),
            output,
            None,
        )
    ]
    for item in derived:
        targets.append(
            prepare_target(
                item["profile"], item["encoder_artifact"], item["output"], item["channels"]
            )
        )

    pending = []
    for target in targets:
        target_output = target["output"]
        if not (target_output / COMPLETE_FILENAME).is_file():
            pending.append(target)
            continue

        def validate_existing_projected_cache(target=target) -> None:
            complete = validate_projected_state_cache(
                target["output"], expected=target["description"]
            )
            existing = complete.get("invalid_rows")
            if existing is not None and existing["policy"] != decode_failure_policy:
                raise ValueError(
                    "Existing cache placeholders were built under another "
                    "decode_failure_policy."
                )

        _rank0_call_or_raise(
            rank,
            validate_existing_projected_cache,
            context="projected-cache validation",
        )
        if rank == 0:
            LOGGER.info("Projected cache already complete: %s", target_output)
    if not pending:
        return

    all_indices = list(range(len(dataset)))
    local_indices = _rank_slice(all_indices, rank, world_size)
    for target in pending:
        target["output"].mkdir(parents=True, exist_ok=True)
        target["writer"] = ProjectedStateCacheWriter(
            target["output"],
            description=target["description"],
            rank=rank,
            decode_failure_policy=decode_failure_policy,
        )
    workers = int(settings.get("num_workers", 4))
    for batch_index, sample in enumerate(
        _loader(
            Subset(dataset, local_indices),
            workers=workers,
            decode_failure_policy=decode_failure_policy,
        ),
        start=1,
    ):
        canonical_index = local_indices[batch_index - 1]
        failure = _pop_decode_failure(sample, expected=canonical_index)
        if failure is not None:
            # Training never looks this row up: its decode takes the legacy retry.
            for target in pending:
                target["writer"].add_placeholder(
                    canonical_index,
                    shape=(3, *target["policy_grid"], target["latent_dim"]),
                    videos=failure["videos"],
                    error=failure["error"],
                )
            LOGGER.warning(
                "projected placeholder rank=%d index=%d videos=%s",
                rank,
                canonical_index,
                failure["videos"],
            )
            continue
        _pop_actual_index(sample, expected=canonical_index)
        sample = _move_sample_video(sample, device)
        raw = encode_profile_targets(
            profile,
            sample,
            teacher=teacher,
            vae=vae,
            device=device,
        )
        for target in pending:
            target_profile, encoder = target["profile"], target["encoder"]
            target_raw = raw if target["channels"] is None else raw.index_select(-1, target["channels"])
            target_grid = (3, *target["policy_grid"])
            source_grid = target_profile.native_canvas_grid(3)
            if isinstance(encoder, FrozenSemanticVAEEncoder):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    compressed = encoder.encode(
                        target_raw.to(dtype=torch.bfloat16),
                        grid_size=source_grid,
                    )
                    compressed = encoder.resample_tokens(
                        compressed,
                        source_grid=source_grid,
                        target_grid=target_grid,
                    )
            elif isinstance(encoder, FrozenPCAProjection):
                compressed = project_pca_to_policy_canvas(
                    encoder, target_raw, profile=target_profile,
                    target_grid=target_grid,
                )
            else:  # load_single_space_projection returns only these two types.
                raise TypeError(f"Unsupported projection type: {type(encoder).__name__}.")
            state = compressed.reshape(1, *target_grid, target["latent_dim"]).to(PROJECTED_DTYPE)
            target["writer"].add([canonical_index], state)
        if batch_index % 100 == 0:
            LOGGER.info(
                "projected profile=%s rank=%d windows=%d/%d",
                profile.name,
                rank,
                batch_index,
                len(local_indices),
            )
    for target in pending:
        target["writer"].close()
    if dist.is_initialized():
        dist.barrier()
    for target in pending:
        _rank0_call_or_raise(
            rank,
            lambda target=target: finalize_projected_state_cache(
                target["output"],
                description=target["description"],
                world_size=world_size,
                dataset_size=len(dataset),
                decode_failure_policy=decode_failure_policy,
            ),
            context="projected-cache finalization",
        )


@hydra.main(config_path="../../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    settings = cfg.get("single_space_cache")
    if settings is None:
        raise ValueError(
            "Pass +single_space_cache.mode=pca_stream (fit the PCA interface of `space`), raw or projected."
        )
    # Defaults from the selected space and benchmark: its registered profile, and for pca_stream the
    # directory of the PCA artifact the training config reads (configs/space/<space>.yaml).
    with open_dict(cfg):
        if settings.get("profile") is None:
            settings.profile = OmegaConf.select(cfg, "space.use.profile")
            if settings.profile is None and OmegaConf.select(cfg, "space.interface") == "raw":
                # The raw interface on LIBERO names no profile (its feature reader carries it).
                settings.profile = OmegaConf.select(cfg, "space.profile")
        if settings.get("output_dir") is None:
            artifact = OmegaConf.select(cfg, "space.use.projection.artifact_path")
            if str(settings.mode).strip().lower() == "pca_stream" and artifact:
                settings.output_dir = str(Path(str(artifact)).parent)
            else:
                settings.output_dir = str(Path(str(cfg.benchmark.interface_dir)) / str(cfg.space.name) / str(settings.mode))
    if settings.get("profile") is None:
        raise ValueError("single_space_cache.profile: select an encoder space (space=<name>, interface pca).")
    profile = get_single_space_profile(str(settings.profile))
    mode = str(settings.mode).strip().lower()
    if mode not in {"raw", "projected", "pca_stream"}:
        raise ValueError("single_space_cache.mode must be raw, projected or pca_stream.")
    # Parse before loading the teacher so a bad policy fails fast.
    if _decode_failure_policy(settings) is not None and mode != "projected":
        raise ValueError("decode_failure_policy applies only to projected caches.")
    if settings.get("derived_readouts") and mode != "projected":
        raise ValueError("derived_readouts apply only to projected caches.")
    if mode == "projected":
        validate_compressor_profile(profile)
    rank, world_size, _, device = _init_distributed(
        timeout_minutes=int(settings.get("distributed_timeout_minutes", 60))
    )
    seed = int(settings.get("seed", 42))
    _seed(seed, rank)
    output = Path(str(settings.output_dir)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(output / "_dataset_work")
    teacher, vae, source_path = _load_source(profile, device)
    if rank == 0:
        LOGGER.info(
            "single-space cache profile=%s mode=%s source=%s output=%s",
            profile.name,
            mode,
            source_path,
            output,
        )
    if mode == "pca_stream":
        _fit_streamed_pca(
            cfg=cfg,
            settings=settings,
            profile=profile,
            output=output,
            rank=rank,
            world_size=world_size,
            device=device,
            teacher=teacher,
            vae=vae,
        )
    elif mode == "raw":
        _write_raw(
            cfg=cfg,
            settings=settings,
            profile=profile,
            output=output,
            rank=rank,
            world_size=world_size,
            device=device,
            teacher=teacher,
            vae=vae,
        )
    else:
        _write_projected(
            cfg=cfg,
            settings=settings,
            profile=profile,
            output=output,
            rank=rank,
            world_size=world_size,
            device=device,
            teacher=teacher,
            vae=vae,
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
