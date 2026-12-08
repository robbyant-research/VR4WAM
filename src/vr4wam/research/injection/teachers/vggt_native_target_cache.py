# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Exact indexed cache for native-source VGGT REPA targets.

The historical VGGT cache is content-addressed and stores fp16 layer banks for
LIBERO.  RoboTwin H65/A64 has a different reuse structure: every training
window asks for the physical frames at offsets ``+32`` and ``+64`` and the
teacher consumes three native cameras jointly.  Scanning overlapping windows
and hashing their pixels duplicates both compute and storage.

This cache instead assigns one row to every *physical* frame that can be a
valid future target, stores the final post-LN/post-resample target in its exact
runtime dtype (fp32), and keeps a small ``window -> row ids`` indirection.  A
negative row id denotes a padded target and is restored as exact zeros.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import uuid
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

SCHEMA = "vggt-native-target-fp32-v1"
META_FILENAME = "meta.json"
MAPPING_FILENAME = "mapping.pt"
COMPLETE_FILENAME = "COMPLETE.json"
PREFETCHED_TARGET_KEY = "vggt_native_target_cache_targets"
STORAGE_DTYPE = torch.float32
MAPPING_DTYPE = torch.int32
SHARD_WRITE_ATTEMPTS = 3


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    canonical = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(canonical.dtype).encode("ascii"))
    digest.update(str(tuple(canonical.shape)).encode("ascii"))
    digest.update(canonical.numpy().tobytes())
    return digest.hexdigest()


def _callable_sha256(value: Any) -> str:
    try:
        source = inspect.getsource(value)
    except (OSError, TypeError) as error:
        raise TypeError(
            f"Cannot fingerprint cache implementation {value!r}."
        ) from error
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def build_episode_target_mapping(
    episode_starts: torch.Tensor | Sequence[int],
    episode_stops: torch.Tensor | Sequence[int],
    *,
    target_offsets: Sequence[int],
) -> dict[str, torch.Tensor]:
    """Build a compact physical-frame mapping for future target offsets.

    Episode bounds must cover the dataset's contiguous global index space.
    For offsets ``[32, 64]``, an episode contributes rows for physical frames
    ``[start+32, stop)`` exactly once.  Window ``i`` maps to ``i+32`` and
    ``i+64`` when those frames are inside the episode, otherwise ``-1``.
    """

    starts = torch.as_tensor(episode_starts, dtype=torch.int64, device="cpu").reshape(
        -1
    )
    stops = torch.as_tensor(episode_stops, dtype=torch.int64, device="cpu").reshape(-1)
    offsets = tuple(int(value) for value in target_offsets)
    if starts.numel() == 0 or starts.shape != stops.shape:
        raise ValueError(
            "Episode starts/stops must be non-empty vectors of equal length."
        )
    if offsets != tuple(sorted(set(offsets))) or any(value <= 0 for value in offsets):
        raise ValueError(
            f"target_offsets must be unique, increasing positive integers, got {offsets}."
        )
    if int(starts[0]) != 0 or bool((stops <= starts).any().item()):
        raise ValueError(
            "Episode bounds must start at zero and every episode must be non-empty."
        )
    if starts.numel() > 1 and not torch.equal(starts[1:], stops[:-1]):
        raise ValueError("Episode bounds must cover one contiguous global index space.")

    num_windows = int(stops[-1])
    window_rows = torch.full(
        (num_windows, len(offsets)),
        -1,
        dtype=MAPPING_DTYPE,
    )
    source_blocks: list[torch.Tensor] = []
    minimum_offset = offsets[0]
    row_base = 0
    max_mapping_value = torch.iinfo(MAPPING_DTYPE).max

    for start_tensor, stop_tensor in zip(starts, stops, strict=True):
        start = int(start_tensor)
        stop = int(stop_tensor)
        length = stop - start
        rows_in_episode = max(0, length - minimum_offset)
        if rows_in_episode:
            source_blocks.append(
                torch.arange(
                    start + minimum_offset,
                    stop,
                    dtype=torch.int64,
                )
            )
        for column, offset in enumerate(offsets):
            valid_windows = max(0, length - offset)
            if not valid_windows:
                continue
            first_row = row_base + offset - minimum_offset
            last_row = first_row + valid_windows
            if last_row - 1 > max_mapping_value:
                raise OverflowError(
                    "Native VGGT target row ids exceed the int32 mapping contract."
                )
            window_rows[start : start + valid_windows, column] = torch.arange(
                first_row,
                last_row,
                dtype=MAPPING_DTYPE,
            )
        row_base += rows_in_episode

    source_indices = (
        torch.cat(source_blocks, dim=0)
        if source_blocks
        else torch.empty(0, dtype=torch.int64)
    )
    if int(source_indices.numel()) != row_base:
        raise RuntimeError(
            f"Source-row construction mismatch: {source_indices.numel()} != {row_base}."
        )

    valid = window_rows >= 0
    if bool(valid.any().item()):
        target_sources = torch.arange(num_windows, dtype=torch.int64).unsqueeze(1)
        target_sources = target_sources + torch.tensor(offsets, dtype=torch.int64)
        mapped_sources = source_indices[window_rows[valid].to(torch.int64)]
        if not torch.equal(
            mapped_sources, target_sources.expand_as(window_rows)[valid]
        ):
            raise RuntimeError(
                "Window-to-physical-frame mapping failed its identity check."
            )

    return {
        "episode_starts": starts,
        "episode_stops": stops,
        "target_offsets": torch.tensor(offsets, dtype=torch.int64),
        "window_rows": window_rows,
        "source_indices": source_indices,
    }


def mapping_signature(mapping: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    required = {
        "episode_starts",
        "episode_stops",
        "target_offsets",
        "window_rows",
        "source_indices",
    }
    if set(mapping) != required:
        raise ValueError(f"Mapping keys {sorted(mapping)} != {sorted(required)}.")
    window_rows = mapping["window_rows"]
    source_indices = mapping["source_indices"]
    if (
        window_rows.dtype is not MAPPING_DTYPE
        or source_indices.dtype is not torch.int64
    ):
        raise TypeError("Mapping tensors have the wrong storage dtype.")
    return {
        "num_windows": int(window_rows.shape[0]),
        "num_target_slots": int(window_rows.shape[1]),
        "num_unique_rows": int(source_indices.numel()),
        "target_offsets": [int(value) for value in mapping["target_offsets"].tolist()],
        "episode_count": int(mapping["episode_starts"].numel()),
        "window_rows_sha256": _tensor_sha256(window_rows),
        "source_indices_sha256": _tensor_sha256(source_indices),
        "episode_starts_sha256": _tensor_sha256(mapping["episode_starts"]),
        "episode_stops_sha256": _tensor_sha256(mapping["episode_stops"]),
    }


def native_vggt_target_cache_signature(
    teacher: Any,
    *,
    data_contract: Mapping[str, Any],
    mapping: Mapping[str, torch.Tensor],
    selected_latent_frames: Sequence[int],
) -> dict[str, Any]:
    """Pin the exact teacher, data, mapping, and target tensor contract."""

    selected = tuple(int(value) for value in selected_latent_frames)
    if not selected or selected != tuple(sorted(set(selected))):
        raise ValueError(
            f"selected_latent_frames must be unique and increasing, got {selected}."
        )
    map_sig = mapping_signature(mapping)
    if len(selected) != int(map_sig["num_target_slots"]):
        raise ValueError(
            "Selected latent-frame count does not match mapping target slots: "
            f"{len(selected)} != {map_sig['num_target_slots']}."
        )
    return {
        "schema": SCHEMA,
        "teacher": native_vggt_teacher_signature(teacher),
        "data": dict(data_contract),
        "mapping": map_sig,
        "selected_latent_frames": list(selected),
        "target_shape": [
            int(teacher.out_dim),
            *[int(value) for value in teacher.cache_grid_size],
        ],
        "storage_dtype": str(STORAGE_DTYPE),
        "implementation": native_vggt_target_implementation_signature(teacher),
    }


def native_vggt_teacher_signature(teacher: Any) -> dict[str, Any]:
    """Return the teacher-only subset validated before a cache can be read."""

    from vr4wam.research.injection.teachers.vggt_layer_cache import (
        vggt_layer_cache_signature,
    )

    signature = vggt_layer_cache_signature(teacher)
    signature["storage_dtype"] = str(STORAGE_DTYPE)
    signature["selected_feature_layers"] = [
        int(value) for value in teacher.feature_layers
    ]
    signature["video_key"] = str(teacher.video_key)
    return signature


def native_vggt_target_implementation_signature(teacher: Any) -> dict[str, str]:
    """Fingerprint every value-producing seam of the native target cache."""

    return {
        "physical_frame_decode": _callable_sha256(
            NativeVGGTPhysicalFrameSource.decode_rows
        ),
        "target_batch_encode": _callable_sha256(encode_native_vggt_targets),
        "explicit_camera_range": _callable_sha256(teacher._explicit_camera_video),
        "frame_patch_grid": _callable_sha256(teacher._frame_patch_grid),
        "frame_layer_bank": _callable_sha256(teacher._frame_layer_bank),
        "aggregator_layer_grids": _callable_sha256(teacher._aggregator_layer_grids),
    }


class NativeVGGTPhysicalFrameSource:
    """Decode unique RoboTwin physical frames in the established camera order."""

    def __init__(self, dataset: Any) -> None:
        base = getattr(dataset, "lerobot_dataset", None)
        multi = getattr(base, "multi_dataset", None)
        datasets = getattr(multi, "_datasets", None)
        image_meta = getattr(base, "image_meta", None)
        episode_data_index = getattr(base, "episode_data_index", None)
        if base is None or not datasets or not image_meta:
            raise TypeError(
                "Native VGGT physical-frame decoding requires RobotVideoDataset "
                "with BaseLerobotDataset/MultiLeRobotDataset metadata."
            )
        if not isinstance(episode_data_index, Mapping) or not {
            "from",
            "to",
        }.issubset(episode_data_index):
            raise TypeError("Dataset exposes no global episode_data_index contract.")
        self.dataset = dataset
        self.base = base
        self.datasets = tuple(datasets)
        self.camera_keys = tuple(str(meta["lerobot_key"]) for meta in image_meta)
        if len(self.camera_keys) != len(set(self.camera_keys)):
            raise ValueError(f"Duplicate native camera keys: {self.camera_keys}.")

        stops: list[int] = []
        total = 0
        for subdataset in self.datasets:
            total += int(subdataset.num_frames)
            stops.append(total)
            video_keys = set(str(value) for value in subdataset.meta.video_keys)
            missing = sorted(set(self.camera_keys) - video_keys)
            if missing:
                raise ValueError(
                    f"Native camera keys {missing} missing from {subdataset.root}."
                )
        if total != len(dataset):
            raise ValueError(
                f"Subdataset frame total {total} differs from dataset length {len(dataset)}."
            )
        self.dataset_stops = tuple(stops)
        self.episode_starts = torch.as_tensor(
            episode_data_index["from"], dtype=torch.int64, device="cpu"
        ).reshape(-1)
        self.episode_stops = torch.as_tensor(
            episode_data_index["to"], dtype=torch.int64, device="cpu"
        ).reshape(-1)

    def _locate(self, global_index: int) -> tuple[int, int, int]:
        global_index = int(global_index)
        if global_index < 0 or global_index >= self.dataset_stops[-1]:
            raise IndexError(
                f"Physical frame index outside [0,{self.dataset_stops[-1]}): "
                f"{global_index}."
            )
        dataset_index = bisect_right(self.dataset_stops, global_index)
        dataset_start = (
            0 if dataset_index == 0 else self.dataset_stops[dataset_index - 1]
        )
        local_index = global_index - dataset_start
        subdataset = self.datasets[dataset_index]
        episode_stops = torch.as_tensor(
            subdataset.episode_data_index["to"], dtype=torch.int64, device="cpu"
        )
        episode_index = int(
            torch.searchsorted(episode_stops, local_index, right=True).item()
        )
        episode_starts = torch.as_tensor(
            subdataset.episode_data_index["from"], dtype=torch.int64, device="cpu"
        )
        if episode_index >= int(episode_stops.numel()) or local_index < int(
            episode_starts[episode_index]
        ):
            raise RuntimeError(
                f"Could not map physical frame {global_index} to an episode."
            )
        return dataset_index, episode_index, local_index

    @staticmethod
    def _timestamps(subdataset: Any, local_indices: Sequence[int]) -> list[float]:
        values = subdataset.hf_dataset.select(list(local_indices))["timestamp"]
        timestamps = [
            float(value.item() if isinstance(value, torch.Tensor) else value)
            for value in values
        ]
        if len(timestamps) != len(local_indices):
            raise RuntimeError("Timestamp query returned the wrong row count.")
        return timestamps

    def decode_rows(self, source_indices: torch.Tensor | Sequence[int]) -> torch.Tensor:
        """Return exact uint8 native frames ``[B,N,3,H,W]`` in input order."""

        indices = torch.as_tensor(
            source_indices, dtype=torch.int64, device="cpu"
        ).reshape(-1)
        if not indices.numel():
            raise ValueError("Cannot decode an empty physical-frame block.")
        if indices.numel() > 1 and bool((indices[1:] <= indices[:-1]).any().item()):
            raise ValueError("Physical-frame indices must be strictly increasing.")

        groups: list[tuple[int, int, list[int]]] = []
        for global_index in indices.tolist():
            dataset_index, episode_index, local_index = self._locate(global_index)
            if (
                not groups
                or groups[-1][0] != dataset_index
                or groups[-1][1] != episode_index
            ):
                groups.append((dataset_index, episode_index, [local_index]))
            else:
                groups[-1][2].append(local_index)

        from vr4wam.datasets.lerobot.lerobot.datasets.video_utils import (
            decode_video_frames,
        )

        decoded_groups: list[torch.Tensor] = []
        for dataset_index, episode_index, local_indices in groups:
            subdataset = self.datasets[dataset_index]
            timestamps = self._timestamps(subdataset, local_indices)
            original_episode = (
                int(subdataset.episodes[episode_index])
                if subdataset.episodes is not None
                else episode_index
            )
            cameras: list[torch.Tensor] = []
            for camera_key in self.camera_keys:
                video_path = subdataset.root / subdataset.meta.get_video_file_path(
                    original_episode, camera_key
                )
                frames = decode_video_frames(
                    video_path,
                    timestamps,
                    subdataset.tolerance_s,
                    subdataset.video_backend,
                )
                if frames.ndim != 4 or int(frames.shape[1]) != 3:
                    raise ValueError(
                        f"Decoded native camera must be [B,3,H,W], got "
                        f"{tuple(frames.shape)} for {video_path}."
                    )
                # This is intentionally identical to BaseLerobotDataset._get_image.
                cameras.append((frames * 255).to(torch.uint8))
            try:
                decoded_groups.append(torch.stack(cameras, dim=1))
            except RuntimeError as error:
                shapes = [tuple(camera.shape) for camera in cameras]
                raise ValueError(
                    f"Native cameras must share one raw shape; got {shapes}."
                ) from error
        output = torch.cat(decoded_groups, dim=0)
        expected = (int(indices.numel()), len(self.camera_keys), 3)
        if tuple(output.shape[:3]) != expected or output.dtype is not torch.uint8:
            raise RuntimeError(
                "Native physical-frame decode returned the wrong contract: "
                f"{output.dtype}/{tuple(output.shape)} versus {expected}."
            )
        return output.contiguous()


@torch.no_grad()
def encode_native_vggt_targets(
    teacher: Any,
    native_frames: torch.Tensor,
    *,
    target_h: int,
    target_w: int,
    batch_size: int,
) -> torch.Tensor:
    """Apply the exact online native-camera conversion and VGGT target path."""

    if (
        native_frames.ndim != 5
        or int(native_frames.shape[1]) != int(teacher.num_cameras)
        or int(native_frames.shape[2]) != 3
        or native_frames.dtype is not torch.uint8
    ):
        raise ValueError(
            "Native VGGT cache input must be uint8 [B,N,3,H,W], got "
            f"{native_frames.dtype}/{tuple(native_frames.shape)}."
        )
    batch_size = int(batch_size)
    target_h, target_w = int(target_h), int(target_w)
    if batch_size <= 0 or target_h <= 0 or target_w <= 0:
        raise ValueError("VGGT target batch and grid dimensions must be positive.")
    outputs: list[torch.Tensor] = []
    for start in range(0, int(native_frames.shape[0]), batch_size):
        native = native_frames[start : start + batch_size].unsqueeze(3)
        pixels = teacher._explicit_camera_video(native, 1)[:, :, :, 0]
        grid = teacher._frame_patch_grid(pixels, target_h, target_w)
        expected = (
            int(native.shape[0]),
            int(teacher.out_dim),
            target_h,
            target_w,
        )
        if tuple(grid.shape) != expected or grid.dtype is not STORAGE_DTYPE:
            raise ValueError(
                "Native VGGT target has the wrong runtime contract: "
                f"{grid.dtype}/{tuple(grid.shape)} versus {STORAGE_DTYPE}/{expected}."
            )
        outputs.append(grid.detach().to(device="cpu").contiguous())
    return torch.cat(outputs, dim=0)


class NativeVGGTTargetCacheBuilder:
    """Resumable contiguous-shard writer for exact fp32 target rows."""

    SCHEMA = SCHEMA
    STORAGE_DTYPE = STORAGE_DTYPE
    CACHE_LABEL = "VGGT"

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        signature: Mapping[str, Any],
        mapping: Mapping[str, torch.Tensor],
        *,
        shard_size: int = 1024,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.signature = dict(signature)
        if self.signature.get("schema") != self.SCHEMA:
            raise ValueError(
                f"Unsupported native {self.CACHE_LABEL} cache schema "
                f"{self.signature.get('schema')!r}."
            )
        self.mapping = {
            key: value.detach().cpu().contiguous() for key, value in mapping.items()
        }
        found_mapping = mapping_signature(self.mapping)
        if self.signature.get("mapping") != found_mapping:
            raise ValueError(
                "Cache signature does not match the supplied index mapping."
            )
        self.num_rows = int(found_mapping["num_unique_rows"])
        self.target_shape = tuple(
            int(value) for value in self.signature["target_shape"]
        )
        self.shard_size = int(shard_size)
        if self.num_rows <= 0 or self.shard_size <= 0:
            raise ValueError("Native VGGT cache needs positive rows and shard_size.")
        self.num_shards = math.ceil(self.num_rows / self.shard_size)
        self.meta = {
            "schema": self.SCHEMA,
            "signature": self.signature,
            "signature_sha256": _payload_sha256(self.signature),
            "num_rows": self.num_rows,
            "num_windows": int(found_mapping["num_windows"]),
            "num_target_slots": int(found_mapping["num_target_slots"]),
            "target_shape": list(self.target_shape),
            "storage_dtype": str(self.STORAGE_DTYPE),
            "shard_size": self.shard_size,
            "num_shards": self.num_shards,
        }
        self._write_contract_files()

    def _write_contract_files(self) -> None:
        meta_path = self.cache_dir / META_FILENAME
        if meta_path.exists():
            found = json.loads(meta_path.read_text(encoding="utf-8"))
            if found != self.meta:
                raise ValueError(
                    "Existing native VGGT cache metadata differs from this build."
                )
        else:
            _atomic_write_json(meta_path, self.meta)

        mapping_path = self.cache_dir / MAPPING_FILENAME
        if mapping_path.exists():
            found = torch.load(
                str(mapping_path),
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            if mapping_signature(found) != self.signature["mapping"]:
                raise ValueError(
                    "Existing native VGGT cache mapping differs from this build."
                )
        else:
            temporary = (
                mapping_path.parent / f".{mapping_path.name}.tmp.{uuid.uuid4().hex}"
            )
            try:
                torch.save(self.mapping, str(temporary))
                found = torch.load(
                    str(temporary),
                    map_location="cpu",
                    mmap=True,
                    weights_only=True,
                )
                if mapping_signature(found) != self.signature["mapping"]:
                    raise RuntimeError(
                        "Temporary native VGGT mapping failed validation."
                    )
                os.replace(temporary, mapping_path)
            finally:
                temporary.unlink(missing_ok=True)

    def shard_bounds(self, shard_id: int) -> tuple[int, int]:
        shard_id = int(shard_id)
        if shard_id < 0 or shard_id >= self.num_shards:
            raise IndexError(f"shard_id {shard_id} outside [0,{self.num_shards}).")
        start = shard_id * self.shard_size
        return start, min(start + self.shard_size, self.num_rows)

    def shard_path(self, shard_id: int) -> Path:
        return self.cache_dir / f"shard_{int(shard_id):06d}.pt"

    def _validate_shard_tensor(self, shard_id: int, tensor: torch.Tensor) -> None:
        start, stop = self.shard_bounds(shard_id)
        expected = (stop - start, *self.target_shape)
        if tensor.dtype is not self.STORAGE_DTYPE or tuple(tensor.shape) != expected:
            raise ValueError(
                f"Native {self.CACHE_LABEL} shard {shard_id} has "
                f"{tensor.dtype}/{tuple(tensor.shape)}, expected "
                f"{self.STORAGE_DTYPE}/{expected}."
            )

    def shard_is_valid(self, shard_id: int) -> bool:
        path = self.shard_path(shard_id)
        if not path.is_file():
            return False
        try:
            tensor = torch.load(
                str(path), map_location="cpu", mmap=True, weights_only=True
            )
            self._validate_shard_tensor(shard_id, tensor)
        except Exception as error:  # noqa: BLE001 - a corrupt shard is invalid
            logger.warning("Invalid native VGGT target shard %s: %s", path, error)
            return False
        return True

    def write_shard(self, shard_id: int, targets: torch.Tensor) -> Path:
        targets = targets.detach().to(device="cpu").contiguous()
        self._validate_shard_tensor(shard_id, targets)
        path = self.shard_path(shard_id)
        last_error: Exception | None = None
        for attempt in range(1, SHARD_WRITE_ATTEMPTS + 1):
            temporary = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
            try:
                torch.save(targets, str(temporary))
                check = torch.load(
                    str(temporary),
                    map_location="cpu",
                    mmap=True,
                    weights_only=True,
                )
                self._validate_shard_tensor(shard_id, check)
                os.replace(temporary, path)
                return path
            except Exception as error:  # noqa: BLE001 - bounded transactional retry
                last_error = error
                logger.warning(
                    "Native VGGT shard %d write attempt %d/%d failed: %s",
                    shard_id,
                    attempt,
                    SHARD_WRITE_ATTEMPTS,
                    error,
                )
            finally:
                temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to write native VGGT shard {shard_id} after "
            f"{SHARD_WRITE_ATTEMPTS} attempts."
        ) from last_error

    def finalize(self) -> Path:
        missing = [
            shard_id
            for shard_id in range(self.num_shards)
            if not self.shard_is_valid(shard_id)
        ]
        if missing:
            raise RuntimeError(
                "Cannot finalize incomplete native VGGT target cache; missing/invalid "
                f"shards={missing[:16]} ({len(missing)}/{self.num_shards})."
            )
        payload = {
            "schema": self.SCHEMA,
            "signature_sha256": self.meta["signature_sha256"],
            "num_rows": self.num_rows,
            "num_windows": self.meta["num_windows"],
            "num_shards": self.num_shards,
        }
        path = self.cache_dir / COMPLETE_FILENAME
        _atomic_write_json(path, payload)
        return path


class NativeVGGTTargetCache:
    """Fail-closed lazy-mmap reader for exact native VGGT target rows."""

    SCHEMA = SCHEMA
    STORAGE_DTYPE = STORAGE_DTYPE
    CACHE_LABEL = "VGGT"

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        *,
        expected_signature: Mapping[str, Any] | None = None,
        max_open_shards: int = 64,
        require_complete: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        if int(max_open_shards) <= 0:
            raise ValueError("max_open_shards must be positive.")
        self.max_open_shards = int(max_open_shards)
        meta_path = self.cache_dir / META_FILENAME
        complete_path = self.cache_dir / COMPLETE_FILENAME
        mapping_path = self.cache_dir / MAPPING_FILENAME
        if not meta_path.is_file() or not mapping_path.is_file():
            raise FileNotFoundError(
                f"Native VGGT cache needs {META_FILENAME} and {MAPPING_FILENAME}: "
                f"{self.cache_dir}."
            )
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("schema") != self.SCHEMA:
            raise ValueError(
                f"Unexpected native {self.CACHE_LABEL} cache schema "
                f"{self.meta.get('schema')!r}."
            )
        self.signature: dict[str, Any] = dict(self.meta["signature"])
        if (
            expected_signature is not None
            and dict(expected_signature) != self.signature
        ):
            raise ValueError(
                "Native VGGT target cache signature mismatch; refusing a "
                "non-equivalent cache."
            )
        if require_complete:
            if not complete_path.is_file():
                raise RuntimeError(
                    f"Native VGGT target cache is incomplete: missing {complete_path}."
                )
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if complete.get("signature_sha256") != self.meta.get("signature_sha256"):
                raise ValueError("Native VGGT COMPLETE.json does not match meta.json.")

        self.mapping: dict[str, torch.Tensor] = torch.load(
            str(mapping_path),
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        if mapping_signature(self.mapping) != self.signature.get("mapping"):
            raise ValueError("Native VGGT mapping does not match its signature.")
        self.window_rows = self.mapping["window_rows"]
        self.source_indices = self.mapping["source_indices"]
        self.num_windows = int(self.meta["num_windows"])
        self.num_rows = int(self.meta["num_rows"])
        self.num_target_slots = int(self.meta["num_target_slots"])
        self.target_shape = tuple(int(value) for value in self.meta["target_shape"])
        self.shard_size = int(self.meta["shard_size"])
        self.num_shards = int(self.meta["num_shards"])
        self.selected_latent_frames = tuple(
            int(value) for value in self.signature["selected_latent_frames"]
        )
        self._shards: OrderedDict[int, torch.Tensor] = OrderedDict()
        if require_complete:
            missing = [
                shard_id
                for shard_id in range(self.num_shards)
                if not self._shard_path(shard_id).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Completed native VGGT cache is missing {len(missing)} shards: "
                    f"{missing[:16]}."
                )

    def __len__(self) -> int:
        return self.num_windows

    def _shard_path(self, shard_id: int) -> Path:
        return self.cache_dir / f"shard_{int(shard_id):06d}.pt"

    def _expected_rows(self, shard_id: int) -> int:
        start = int(shard_id) * self.shard_size
        return min(self.shard_size, self.num_rows - start)

    def _shard(self, shard_id: int) -> torch.Tensor:
        shard_id = int(shard_id)
        tensor = self._shards.pop(shard_id, None)
        if tensor is None:
            tensor = torch.load(
                str(self._shard_path(shard_id)),
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            expected = (self._expected_rows(shard_id), *self.target_shape)
            if tensor.dtype is not self.STORAGE_DTYPE or tuple(tensor.shape) != expected:
                raise ValueError(
                    f"Native {self.CACHE_LABEL} shard {shard_id} has "
                    f"{tensor.dtype}/{tuple(tensor.shape)}, expected "
                    f"{self.STORAGE_DTYPE}/{expected}."
                )
        self._shards[shard_id] = tensor
        while len(self._shards) > self.max_open_shards:
            self._shards.popitem(last=False)
        return tensor

    def get_window(self, index: int) -> torch.Tensor:
        """Return exact CPU targets ``[K,D,H,W]`` for one dataset window."""

        index = int(index)
        if index < 0 or index >= self.num_windows:
            raise IndexError(
                f"Native VGGT window index outside [0,{self.num_windows}): {index}."
            )
        row_ids = self.window_rows[index].to(dtype=torch.int64)
        output = torch.zeros(
            (self.num_target_slots, *self.target_shape),
            dtype=self.STORAGE_DTYPE,
        )
        valid_positions = torch.nonzero(row_ids >= 0, as_tuple=False).reshape(-1)
        if not valid_positions.numel():
            return output
        grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for position in valid_positions.tolist():
            row_id = int(row_ids[position])
            shard_id, row = divmod(row_id, self.shard_size)
            grouped[shard_id].append((position, row))
        for shard_id, locations in grouped.items():
            positions = torch.tensor([item[0] for item in locations], dtype=torch.long)
            rows = torch.tensor([item[1] for item in locations], dtype=torch.long)
            output.index_copy_(
                0, positions, self._shard(shard_id).index_select(0, rows)
            )
        return output

    def get_batch(
        self,
        indices: torch.Tensor | Sequence[int],
        *,
        device: torch.device | str,
        non_blocking: bool = True,
    ) -> torch.Tensor:
        """Gather windows in order and transfer their exact fp32 targets."""

        index_tensor = torch.as_tensor(
            indices, dtype=torch.int64, device="cpu"
        ).reshape(-1)
        if index_tensor.numel() == 0:
            raise ValueError("Native VGGT cache cannot gather an empty batch.")
        target_device = torch.device(device)
        pin = target_device.type == "cuda" and torch.cuda.is_available()
        output = torch.empty(
            (index_tensor.numel(), self.num_target_slots, *self.target_shape),
            dtype=self.STORAGE_DTYPE,
            pin_memory=pin,
        )
        for output_row, index in enumerate(index_tensor.tolist()):
            output[output_row].copy_(self.get_window(index))
        return output.to(
            device=target_device,
            dtype=self.STORAGE_DTYPE,
            non_blocking=bool(non_blocking and pin),
        )


class NativeVGGTTargetPrefetchDataset(torch.utils.data.Dataset):
    """Attach exact native VGGT target rows inside DataLoader workers."""

    def __init__(self, dataset: Any, cache: NativeVGGTTargetCache) -> None:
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
                "Native VGGT target prefetch requires the actual post-retry dataset index."
            )
        sample[PREFETCHED_TARGET_KEY] = self.cache.get_window(
            int(sample[CACHE_INDEX_KEY])
        )
        return sample

    def __getattr__(self, name: str) -> Any:
        if name in {"dataset", "cache"}:
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "dataset"), name)


def _injection_branches(injection: Any) -> tuple[Any, ...]:
    branches = getattr(injection, "branches", None)
    if branches is None:
        return (injection,)
    values = getattr(branches, "values", None)
    return tuple(values()) if values is not None else ()


def maybe_attach_native_vggt_target_cache(
    model: Any,
    dataset: Any,
    *,
    cfg: Any | None = None,
) -> Any:
    """Wrap a training dataset when an active native VGGT teacher reads cache."""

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
            "One training sample can currently prefetch only one native VGGT target cache."
        )
    cache = cached_teachers[0]._ensure_grid_cache()
    if not isinstance(cache, NativeVGGTTargetCache):
        raise TypeError(
            f"Native VGGT teacher opened an incompatible cache {type(cache).__name__}."
        )
    teacher_signatures = {
        _canonical_json(native_vggt_teacher_signature(teacher))
        for teacher in cached_teachers
    }
    if len(teacher_signatures) != 1:
        raise ValueError(
            "Teachers sharing one native VGGT target cache have different contracts."
        )
    if cfg is None:
        raise ValueError(
            "Native VGGT target cache attachment requires the resolved training config."
        )
    from omegaconf import OmegaConf

    from vr4wam.utils.video_latent_cache import build_dataset_index_contract

    data_cfg = OmegaConf.select(cfg, "data.train", default=None)
    if data_cfg is None:
        raise ValueError("Native VGGT target caching requires cfg.data.train.")
    data_contract = build_dataset_index_contract(data_cfg, dataset)
    expected_signature = native_vggt_target_cache_signature(
        cached_teachers[0],
        data_contract=data_contract,
        mapping=cache.mapping,
        selected_latent_frames=cache.selected_latent_frames,
    )
    if expected_signature != cache.signature:
        raise ValueError(
            "Native VGGT target cache does not match the resolved data, teacher, "
            "mapping, or implementation contract."
        )

    source = NativeVGGTPhysicalFrameSource(dataset)
    if not torch.equal(source.episode_starts, cache.mapping["episode_starts"]):
        raise ValueError("Native VGGT cache episode starts differ from the dataset.")
    if not torch.equal(source.episode_stops, cache.mapping["episode_stops"]):
        raise ValueError("Native VGGT cache episode stops differ from the dataset.")
    native_anchors = getattr(dataset, "native_teacher_frame_indices", None)
    if native_anchors is None:
        raise ValueError("Native VGGT cache training has no raw teacher anchors.")
    expected_offsets = tuple(
        int(native_anchors[index]) for index in cache.selected_latent_frames
    )
    found_offsets = tuple(
        int(value) for value in cache.mapping["target_offsets"].tolist()
    )
    if expected_offsets != found_offsets:
        raise ValueError(
            "Native VGGT cache raw target offsets differ from training: "
            f"cache={found_offsets}, train={expected_offsets}."
        )
    if not hasattr(dataset, "enable_video_latent_cache_index"):
        raise TypeError(
            "Native VGGT target caching requires a dataset that can emit the exact "
            "post-retry sample index."
        )
    dataset.enable_video_latent_cache_index()
    wrapped = NativeVGGTTargetPrefetchDataset(dataset, cache)
    logger.info(
        "Native VGGT target cache enabled: %s (%d windows, %d unique rows, shape=%s).",
        cache.cache_dir,
        cache.num_windows,
        cache.num_rows,
        cache.target_shape,
    )
    return wrapped
