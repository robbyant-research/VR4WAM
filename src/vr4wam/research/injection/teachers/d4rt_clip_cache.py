# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Content-addressed clip-target cache for temporally entangled REPA teachers.

D4RT and V-JEPA-2 targets depend on the complete ordered video clip, so the
per-frame DINO/SigLIP cache is not a valid memoization boundary. This cache
hashes the full post-dataset clip and stores the already-resampled
``[f*h*w, d]`` target consumed by REPA. The original D4RT schema and public
names remain stable because a production D4RT cache already uses them; strict
``teacher_class`` and weight fingerprints safely isolate other clip teachers.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

SCHEMA = "d4rt-clip-target-cache-v1"
KEY_LEN = 32
META_FILENAME = "meta.json"
COMPLETE_FILENAME = "COMPLETE.json"
STORAGE_DTYPE = torch.bfloat16
STORAGE_DTYPE_NAME = "bfloat16"

_SIGNATURE_KEYS = (
    "schema",
    "teacher_class",
    "model_fingerprint",
    "target",
    "out_dim",
    "embed_dim",
    "num_layers",
    "num_heads",
    "mlp_ratio",
    "input_size",
    "patch_size",
    "patch_t",
    "max_tokens",
    "attention_pattern",
    "use_aspect_ratio_token",
    "compute_dtype",
    "multicam",
    "num_cameras",
    "camera_layout",
    "input_range",
    "image_mean",
    "image_std",
    "video_key",
    "temporal_context",
    "payload_mode",
    "target_grid_size",
    "storage_dtype",
    "key_len",
    "teacher_specific",
)


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    tmp = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _json_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _lines_sha256(lines: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def clip_sha256(video: torch.Tensor) -> str:
    """Hash one ordered post-transform clip ``[3,T,H,W]``.

    Runtime batches may already be on CUDA.  Canonicalizing to CPU float32 makes
    the key independent of placement while preserving the exact dataset tensor
    contract used by the precompute job.
    """

    if video.ndim == 5:
        if int(video.shape[0]) != 1:
            raise ValueError(
                "clip_sha256 accepts at most one batch row; "
                f"got shape {tuple(video.shape)}."
            )
        video = video[0]
    if video.ndim != 4 or int(video.shape[0]) != 3:
        raise ValueError(f"Expected clip [3,T,H,W], got {tuple(video.shape)}.")
    canonical = video.detach().to(device="cpu", dtype=torch.float32).contiguous()
    header = f"ordered-clip|float32|shape={tuple(canonical.shape)}|".encode("ascii")
    return hashlib.sha256(header + canonical.numpy().tobytes()).hexdigest()[:KEY_LEN]


def clip_target_cache_signature(
    teacher, *, teacher_specific: Optional[Mapping[str, object]] = None
) -> Dict[str, object]:
    """Build the strict cache signature for one complete-clip target contract."""

    signature = {
        "schema": SCHEMA,
        "teacher_class": type(teacher).__name__,
        "model_fingerprint": str(teacher.cache_model_fingerprint),
        "target": str(teacher.target),
        "out_dim": int(teacher.out_dim),
        "embed_dim": int(teacher.embed_dim),
        "num_layers": int(teacher.num_layers),
        "num_heads": int(teacher.num_heads),
        "mlp_ratio": round(float(teacher.mlp_ratio), 12),
        "input_size": int(teacher.input_size),
        "patch_size": int(teacher.patch_size),
        "patch_t": int(teacher.patch_t),
        "max_tokens": int(teacher.max_tokens),
        "attention_pattern": str(teacher.attention_pattern),
        "use_aspect_ratio_token": bool(teacher.use_aspect_ratio_token),
        "compute_dtype": str(teacher.compute_dtype),
        "multicam": str(teacher.multicam),
        "num_cameras": int(teacher.num_cameras),
        "camera_layout": str(teacher.camera_layout),
        "input_range": str(teacher.input_range),
        "image_mean": [
            round(float(x), 6) for x in teacher.image_mean.flatten().tolist()
        ],
        "image_std": [
            round(float(x), 6) for x in teacher.image_std.flatten().tolist()
        ],
        "video_key": str(teacher.video_key),
        "temporal_context": str(teacher.temporal_context),
        "payload_mode": str(teacher.payload_mode),
        "target_grid_size": [int(x) for x in teacher.cache_grid_size],
        "storage_dtype": STORAGE_DTYPE_NAME,
        "key_len": KEY_LEN,
    }
    if teacher_specific is not None:
        signature["teacher_specific"] = dict(teacher_specific)
    return signature


def d4rt_clip_cache_signature(teacher) -> Dict[str, object]:
    """Backward-compatible signature builder for the D4RT cache."""

    return clip_target_cache_signature(teacher)


def _signature_mismatch(
    expected: Mapping[str, object], found: Mapping[str, object]
) -> list[str]:
    return [
        f"{key}: expected {expected.get(key)!r} != cache {found.get(key)!r}"
        for key in _SIGNATURE_KEYS
        if expected.get(key) != found.get(key)
    ]


def _read_keys_file(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    keys = payload.get("keys") if isinstance(payload, dict) else payload
    if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
        raise ValueError(f"Malformed D4RT cache key file {path}.")
    return keys


def _shard_path(root: Path, base: str) -> Path:
    return root / f"shard_{base}.pt"


def _load_mmap(path: Path) -> torch.Tensor:
    try:
        return torch.load(
            str(path), map_location="cpu", mmap=True, weights_only=True
        )
    except TypeError:
        return torch.load(str(path), map_location="cpu", mmap=True)


class D4RTClipCacheWriter:
    """Streaming sharded writer for D4RT clip-level targets."""

    def __init__(
        self,
        out_dir: str | os.PathLike,
        signature: Mapping[str, object],
        *,
        rank: int = 0,
        world_size: int = 1,
        flush_rows: int = 256,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.signature = dict(signature)
        if self.signature.get("schema") != SCHEMA:
            raise ValueError(
                f"Unsupported D4RT cache schema: {self.signature.get('schema')!r}."
            )
        self.rank = int(rank)
        self.world_size = int(world_size)
        if self.world_size <= 0:
            raise ValueError(
                f"world_size must be positive, got {self.world_size}."
            )
        if not 0 <= self.rank < self.world_size:
            raise ValueError(
                f"rank {self.rank} is outside [0,{self.world_size})."
            )
        self.flush_rows = int(flush_rows)
        if self.flush_rows <= 0:
            raise ValueError(f"flush_rows must be positive, got {self.flush_rows}.")
        self._seen: set[str] = set()
        self._buf_keys: list[str] = []
        self._buf_values: list[torch.Tensor] = []
        self._seq = 0
        self.n_written = 0
        self._closed = False
        self._write_meta()

    def _write_meta(self) -> None:
        path = self.out_dir / META_FILENAME
        if path.exists():
            found = json.loads(path.read_text(encoding="utf-8"))
            diffs = _signature_mismatch(self.signature, found)
            if diffs:
                raise ValueError(
                    "Existing D4RT cache metadata disagrees with this writer:\n  "
                    + "\n  ".join(diffs)
                )
            return
        _atomic_write_json(path, self.signature)

    @property
    def seen(self) -> set[str]:
        return self._seen

    def add(self, key: str, value: torch.Tensor) -> bool:
        if key in self._seen:
            return False
        f, h, w = (int(x) for x in self.signature["target_grid_size"])
        expected = (f * h * w, int(self.signature["out_dim"]))
        if tuple(value.shape) != expected:
            raise ValueError(
                f"D4RT target shape {tuple(value.shape)} != expected {expected}."
            )
        self._seen.add(str(key))
        self._buf_keys.append(str(key))
        self._buf_values.append(
            value.detach().to(device="cpu", dtype=STORAGE_DTYPE).contiguous()
        )
        if len(self._buf_keys) >= self.flush_rows:
            self.flush()
        return True

    def add_batch(self, keys: Sequence[str], values: torch.Tensor) -> int:
        if int(values.shape[0]) != len(keys):
            raise ValueError(
                f"D4RT batch has {values.shape[0]} rows for {len(keys)} keys."
            )
        added = 0
        for row, key in enumerate(keys):
            added += int(self.add(key, values[row]))
        return added

    def flush(self) -> None:
        if not self._buf_keys:
            return
        base = f"r{self.rank}_{self._seq:06d}"
        shard = torch.stack(self._buf_values, dim=0).contiguous()
        final_path = _shard_path(self.out_dir, base)
        tmp_path = final_path.parent / f".{final_path.name}.tmp.{uuid.uuid4().hex}"
        torch.save(shard, str(tmp_path))
        os.replace(tmp_path, final_path)
        _atomic_write_json(
            self.out_dir / f"keys_{base}.json", {"keys": list(self._buf_keys)}
        )
        self.n_written += len(self._buf_keys)
        self._seq += 1
        self._buf_keys = []
        self._buf_values = []

    def close(
        self,
        *,
        source_start: Optional[int] = None,
        source_stop: Optional[int] = None,
        source_windows: Optional[int] = None,
    ) -> None:
        if self._closed:
            return
        self.flush()
        source_windows = (
            self.n_written if source_windows is None else int(source_windows)
        )
        if source_windows < 0:
            raise ValueError(
                f"source_windows must be non-negative, got {source_windows}."
            )
        if (source_start is None) != (source_stop is None):
            raise ValueError("source_start and source_stop must be provided together.")
        if source_start is not None:
            source_start = int(source_start)
            source_stop = int(source_stop)
            if source_stop < source_start:
                raise ValueError(
                    f"source range [{source_start},{source_stop}) is invalid."
                )
            if source_stop - source_start != source_windows:
                raise ValueError(
                    "source range length disagrees with source_windows: "
                    f"{source_stop - source_start}!={source_windows}."
                )
        marker = {
            "rank": self.rank,
            "world_size": self.world_size,
            "source_windows": source_windows,
            "n_written": self.n_written,
            "n_shards": self._seq,
            "signature_sha256": _json_sha256(self.signature),
        }
        if source_start is not None:
            marker.update(
                {"source_start": source_start, "source_stop": source_stop}
            )
        _atomic_write_json(
            self.out_dir / f"done_r{self.rank}.json",
            marker,
        )
        self._closed = True
        logger.info(
            "D4RTClipCacheWriter[%d/%d] closed: %d clips, %d shards.",
            self.rank,
            self.world_size,
            self.n_written,
            self._seq,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def finalize_d4rt_clip_cache(
    cache_dir: str | os.PathLike,
    *,
    expected_source_windows: Optional[int] = None,
) -> Dict[str, object]:
    """Validate all rank/shard outputs and atomically publish ``COMPLETE.json``."""

    root = Path(cache_dir)
    meta_path = root / META_FILENAME
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}.")
    signature = json.loads(meta_path.read_text(encoding="utf-8"))
    if signature.get("schema") != SCHEMA:
        raise ValueError(f"Unexpected D4RT cache schema {signature.get('schema')!r}.")
    signature_sha256 = _json_sha256(signature)
    f, h, w = (int(x) for x in signature["target_grid_size"])
    expected_tokens = f * h * w
    expected_dim = int(signature["out_dim"])

    markers = sorted(root.glob("done_r*.json"))
    if not markers:
        raise ValueError("No D4RT done_r*.json completion markers found.")
    done_by_rank = {}
    world_sizes = set()
    for marker in markers:
        info = json.loads(marker.read_text(encoding="utf-8"))
        rank = int(info["rank"])
        if info.get("signature_sha256") != signature_sha256:
            raise ValueError(
                f"D4RT rank {rank} marker signature does not match meta.json."
            )
        if rank in done_by_rank:
            raise ValueError(f"Duplicate D4RT completion marker for rank {rank}.")
        done_by_rank[rank] = info
        world_sizes.add(int(info["world_size"]))
    if len(world_sizes) != 1:
        raise ValueError(
            f"D4RT completion markers disagree on world_size: {sorted(world_sizes)}."
        )
    world_size = world_sizes.pop()
    missing_ranks = sorted(set(range(world_size)) - set(done_by_rank))
    if missing_ranks:
        raise ValueError(f"D4RT cache is incomplete; missing rank(s) {missing_ranks}.")
    unexpected_ranks = sorted(set(done_by_rank) - set(range(world_size)))
    if unexpected_ranks:
        raise ValueError(
            f"D4RT cache has out-of-range rank marker(s) {unexpected_ranks}."
        )

    source_windows = sum(
        int(info.get("source_windows", info["n_written"]))
        for info in done_by_rank.values()
    )
    if expected_source_windows is not None:
        expected_source_windows = int(expected_source_windows)
        if expected_source_windows <= 0:
            raise ValueError(
                "expected_source_windows must be positive when provided, got "
                f"{expected_source_windows}."
            )
        if source_windows != expected_source_windows:
            raise ValueError(
                "D4RT source-window coverage mismatch: "
                f"{source_windows}!={expected_source_windows}."
            )
        per_rank = (expected_source_windows + world_size - 1) // world_size
        for rank, info in done_by_rank.items():
            expected_start = rank * per_rank
            expected_stop = min(expected_source_windows, expected_start + per_rank)
            found_range = (info.get("source_start"), info.get("source_stop"))
            if found_range != (expected_start, expected_stop):
                raise ValueError(
                    f"D4RT rank {rank} source range {found_range} != "
                    f"expected {(expected_start, expected_stop)}."
                )

    total_rows = 0
    shard_count = 0
    total_bytes = 0
    locations: Dict[str, Tuple[Path, int]] = {}
    duplicate_rows = 0
    shard_manifest: list[str] = []
    for keys_path in sorted(root.glob("keys_r*_*.json")):
        keys = _read_keys_file(keys_path)
        base = keys_path.name[len("keys_") : -len(".json")]
        shard_path = _shard_path(root, base)
        if not shard_path.exists():
            raise FileNotFoundError(
                f"Missing D4RT shard {shard_path} for {keys_path.name}."
            )
        shard = _load_mmap(shard_path)
        expected_shape = (len(keys), expected_tokens, expected_dim)
        if tuple(shard.shape) != expected_shape:
            raise ValueError(
                f"{shard_path} shape {tuple(shard.shape)} != {expected_shape}."
            )
        if shard.dtype != STORAGE_DTYPE:
            raise ValueError(
                f"{shard_path} dtype {shard.dtype} != {STORAGE_DTYPE}."
            )
        for row, key in enumerate(keys):
            previous = locations.get(key)
            if previous is None:
                locations[key] = (shard_path, row)
                continue
            duplicate_rows += 1
            prev_path, prev_row = previous
            prev_shard = shard if prev_path == shard_path else _load_mmap(prev_path)
            if not torch.equal(prev_shard[prev_row], shard[row]):
                raise ValueError(
                    "Duplicate D4RT clip key has non-identical cached targets: "
                    f"key={key}, first={prev_path.name}:{prev_row}, "
                    f"second={shard_path.name}:{row}."
                )
        total_rows += len(keys)
        shard_count += 1
        shard_bytes = int(shard_path.stat().st_size)
        total_bytes += shard_bytes
        shard_manifest.append(f"{base}\t{len(keys)}\t{shard_bytes}")

    expected_shards = sum(int(info["n_shards"]) for info in done_by_rank.values())
    expected_rows = sum(int(info["n_written"]) for info in done_by_rank.values())
    if shard_count != expected_shards or total_rows != expected_rows:
        raise ValueError(
            "D4RT shard/key totals disagree with rank completion markers: "
            f"shards {shard_count}!={expected_shards}, rows {total_rows}!={expected_rows}."
        )
    if not locations:
        raise ValueError("D4RT cache contains zero keys.")
    key_set_sha256 = hashlib.sha256(
        "\n".join(sorted(locations)).encode("ascii")
    ).hexdigest()
    index_sha256 = _lines_sha256(
        [
            f"{key}\t{path.name}\t{row}"
            for key, (path, row) in sorted(locations.items())
        ]
    )
    complete = {
        "schema": SCHEMA,
        "signature_sha256": signature_sha256,
        "world_size": world_size,
        "source_windows": source_windows,
        "expected_source_windows": expected_source_windows,
        "shards": shard_count,
        "rows_total": total_rows,
        "keys_unique": len(locations),
        "duplicate_rows": duplicate_rows,
        "key_set_sha256": key_set_sha256,
        "index_sha256": index_sha256,
        "shard_manifest_sha256": _lines_sha256(shard_manifest),
        "target_bytes": total_bytes,
    }
    _atomic_write_json(root / COMPLETE_FILENAME, complete)
    return complete


class D4RTClipCache:
    """Strict mmap reader for a finalized D4RT clip-target cache."""

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        *,
        expected_signature: Optional[Mapping[str, object]] = None,
        require_complete: bool = True,
        require_source_coverage: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / META_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing D4RT cache metadata: {meta_path}.")
        self.signature: Dict[str, object] = json.loads(
            meta_path.read_text(encoding="utf-8")
        )
        if expected_signature is not None:
            diffs = _signature_mismatch(expected_signature, self.signature)
            if diffs:
                raise ValueError(
                    "D4RT clip cache signature mismatch:\n  " + "\n  ".join(diffs)
                )
        complete_path = self.cache_dir / COMPLETE_FILENAME
        if require_complete and not complete_path.exists():
            raise FileNotFoundError(
                f"Missing {complete_path}; partial D4RT caches are never readable."
            )
        self.complete = None
        if complete_path.exists():
            self.complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if self.complete.get("signature_sha256") != _json_sha256(self.signature):
                raise ValueError("D4RT cache COMPLETE.json does not match meta.json.")
            if require_source_coverage:
                expected_windows = self.complete.get("expected_source_windows")
                source_windows = self.complete.get("source_windows")
                if expected_windows is None or source_windows != expected_windows:
                    raise ValueError(
                        "Clip-target cache lacks certified full source coverage: "
                        f"source_windows={source_windows!r}, "
                        f"expected_source_windows={expected_windows!r}. Partial/smoke "
                        "caches are diagnostic artifacts and cannot back training."
                    )

        self._index: Dict[str, Tuple[str, int]] = {}
        self._shard_rows: Dict[str, int] = {}
        rows_total = 0
        duplicate_rows = 0
        target_bytes = 0
        shard_manifest: list[str] = []
        for keys_path in sorted(self.cache_dir.glob("keys_r*_*.json")):
            keys = _read_keys_file(keys_path)
            base = keys_path.name[len("keys_") : -len(".json")]
            shard_path = _shard_path(self.cache_dir, base)
            if not shard_path.exists():
                raise FileNotFoundError(f"Missing D4RT cache shard {shard_path}.")
            if base in self._shard_rows:
                raise ValueError(f"Duplicate D4RT shard manifest base {base!r}.")
            shard_bytes = int(shard_path.stat().st_size)
            self._shard_rows[base] = len(keys)
            rows_total += len(keys)
            target_bytes += shard_bytes
            shard_manifest.append(f"{base}\t{len(keys)}\t{shard_bytes}")
            for row, key in enumerate(keys):
                if key in self._index:
                    duplicate_rows += 1
                else:
                    self._index[key] = (base, row)
        if not self._index:
            raise ValueError(
                f"D4RT clip cache {self.cache_dir} contains no readable keys."
            )
        if self.complete is not None and int(self.complete["keys_unique"]) != len(
            self._index
        ):
            raise ValueError(
                f"D4RT cache index has {len(self._index)} keys but COMPLETE.json records "
                f"{self.complete['keys_unique']}."
            )
        if self.complete is not None:
            key_set_sha256 = hashlib.sha256(
                "\n".join(sorted(self._index)).encode("ascii")
            ).hexdigest()
            index_sha256 = _lines_sha256(
                [
                    f"{key}\tshard_{base}.pt\t{row}"
                    for key, (base, row) in sorted(self._index.items())
                ]
            )
            checks = {
                "shards": len(self._shard_rows),
                "rows_total": rows_total,
                "duplicate_rows": duplicate_rows,
                "target_bytes": target_bytes,
                "key_set_sha256": key_set_sha256,
                "index_sha256": index_sha256,
                "shard_manifest_sha256": _lines_sha256(shard_manifest),
            }
            mismatches = [
                f"{key}: visible {value!r} != COMPLETE {self.complete.get(key)!r}"
                for key, value in checks.items()
                if self.complete.get(key) != value
            ]
            if mismatches:
                raise ValueError(
                    "D4RT cache manifest disagrees with COMPLETE.json:\n  "
                    + "\n  ".join(mismatches)
                )
        self._shards: Dict[str, torch.Tensor] = {}
        logger.info(
            "Loaded finalized D4RT clip cache %s: %d unique clips.",
            self.cache_dir,
            len(self._index),
        )

    def __len__(self) -> int:
        return len(self._index)

    def _shard(self, base: str) -> torch.Tensor:
        shard = self._shards.get(base)
        if shard is None:
            shard = _load_mmap(_shard_path(self.cache_dir, base))
            f, h, w = (int(x) for x in self.signature["target_grid_size"])
            expected_shape = (
                self._shard_rows[base],
                f * h * w,
                int(self.signature["out_dim"]),
            )
            if tuple(shard.shape) != expected_shape:
                raise ValueError(
                    f"D4RT shard {base} shape {tuple(shard.shape)} != "
                    f"{expected_shape}."
                )
            if shard.dtype != STORAGE_DTYPE:
                raise ValueError(
                    f"D4RT shard {base} dtype {shard.dtype} != {STORAGE_DTYPE}."
                )
            self._shards[base] = shard
        return shard

    def get(self, key: str) -> Optional[torch.Tensor]:
        location = self._index.get(key)
        if location is None:
            return None
        base, row = location
        shard = self._shard(base)
        if row >= int(shard.shape[0]):
            raise ValueError(
                f"Torn D4RT cache shard base={base}: row {row} >= {shard.shape[0]}."
            )
        return shard[row]


# Generic names for new complete-clip teachers. The D4RT names above remain the
# compatibility API for the already-built production cache.
ClipTargetCacheWriter = D4RTClipCacheWriter
ClipTargetCache = D4RTClipCache
finalize_clip_target_cache = finalize_d4rt_clip_cache
