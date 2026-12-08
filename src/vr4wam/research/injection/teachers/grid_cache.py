# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Content-addressed patch-grid cache for frozen VFM teachers (precompute → train).

The teacher backbone forward (DINOv3 / SigLIP, deliberately fp32) is the only
expensive, data-dependent step in ``z_Φ``; everything downstream — frame
selection, per-camera assembly, latent-grid interpolation, ``(f h w)`` flatten —
is cheap, deterministic *geometry*. This module **memoizes that forward**:
an offline precompute step (not part of this release) stores each per-camera-frame patch grid
``[d, ph, pw]`` keyed by the ``sha256`` of the (fp32) crop bytes, and the
cache-read teacher hashes the same crop at train time and gathers the grid,
skipping the backbone entirely. It is the same frozen function, computed once.

Why this is exact (equivalent to the online teacher, up to fp32 GPU noise):

* **The key always hits.** The crop fed to the backbone is produced by the
  ``RobotVideoDataset`` CPU pipeline (resize → crop → normalize → ``[-1,1]`` →
  ``_split_cameras``) — deterministic and ``fp32`` at *both* precompute and
  train, so the bytes (hence the sha256) are bit-identical. ``video`` is never
  downcast on ``sample['video']`` before the teacher (``training_loss`` casts a
  *separate* ``input_video`` for the VAE).
* **The value is fp32.** Grids are stored ``fp32``, so a gathered ``z_Φ``
  matches the online ``fp32`` teacher to GPU ``fp32`` GEMM nondeterminism
  (~1e-5) — the same order two online runs already differ by. (bf16 storage
  would push this to ~1e-2 and is intentionally NOT used.)
* **Coverage is complete.** ``BaseLerobotDataset`` windowing is deterministic
  (``idx`` → fixed window), so one full precompute pass over ``idx=0..len-1``
  visits every crop training can ever feed; overlapping windows share frames and
  dedupe to the same key.

A cache miss (key absent) is therefore a *bug signal* (config drift / partial
precompute), not a normal path. Caches that predate teacher-specific signature
fields require explicit reader attestation; production ``cache_strict`` reads
reject incomplete markers, torn pairs, and every miss instead of changing the
execution path.

Layout (one dir per ``(teacher, model_id, input_size, multicam, ...)`` signature)::

    <cache_dir>/
      meta.json                 # the cache signature (validated at read time)
      shard_r0_000000.pt        # fp32 tensor [K, d, ph, pw]  (one per flush, per rank)
      keys_r0_000000.json       # list[str] of length K — row -> truncated sha256
      shard_r0_000001.pt
      keys_r0_000001.json
      ...

The reader scans every ``keys_*.json`` to build a ``{key -> (shard, row)}`` index
(no explicit merge step — robust to parallel ranks), and ``mmap``\\ s shard tensors
lazily so a row read touches only its pages.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

# Truncated sha256 length (hex chars). 32 hex = 128-bit: collision probability for
# ~1e6 crops is ~1e-26, negligible — and halves the in-memory index vs full 64-hex.
KEY_LEN = 32

_META_FILENAME = "meta.json"


def _uses_native_balanced(signature: Dict[str, object]) -> bool:
    preprocess = signature.get("preprocess")
    return (
        isinstance(preprocess, dict)
        and preprocess.get("resize_mode") == "native_balanced"
    )


def _reject_unsupported_native_balanced_cache(signature: Dict[str, object]) -> None:
    if _uses_native_balanced(signature):
        raise ValueError(
            "The per-frame teacher grid cache does not yet support "
            "resize_mode='native_balanced': raw patch-grid shape varies with crop "
            "geometry, but this cache schema does not store a signed shape per row. "
            "Use cache_mode='off' until a shape-aware cache schema is available."
        )


# Signature fields that fully determine the grid VALUE for a given crop, so a
# mismatch means the cache was built for a different teacher and MUST be rejected.
# (``num_register_tokens`` is excluded: it only affects the backbone prefix-drop,
# which a cache read never runs; it is *adopted* from the cache instead — see
# ``GridCache.adopt_into``.)
_SIGNATURE_KEYS: Tuple[str, ...] = (
    "teacher_class",
    "model_id",
    "out_dim",
    "input_size",
    "patch_size",
    "multicam",
    "num_cameras",
    "camera_layout",
    "input_range",
    "image_mean",
    "image_std",
)


def crop_sha256(crop: torch.Tensor) -> str:
    """Stable content key for one camera-frame crop.

    Canonicalizes to **contiguous fp32 on CPU** before hashing so the bytes are
    identical regardless of the source device or a leading batch dim (a
    ``[1, 3, H, W]`` precompute crop and a ``[3, H, W]`` train row hold the same
    ``3*H*W`` floats in the same order → same bytes). Truncated to ``KEY_LEN``.
    """
    arr = crop.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:KEY_LEN]


def teacher_cache_signature(teacher) -> Dict[str, object]:
    """Build the cache signature dict from a (DINOv3/SigLIP) teacher instance.

    Captures everything that changes the stored grid VALUE for a given crop. The
    crop itself (and hence the dataset's resize/normalize → ``video_size``) is
    captured by the content hash, so it is intentionally NOT in the signature: a
    different crop simply yields a different key (a miss), never a wrong value.
    ``frame_target_mode`` is also intentionally absent: precompute stores every
    RGB frame, while first/last/mean selection is deterministic post-cache
    geometry and does not change an individual crop's grid value.
    """
    signature = {
        "teacher_class": type(teacher).__name__,
        "model_id": str(teacher.model_id),
        "out_dim": int(teacher.out_dim),
        "input_size": int(teacher.input_size),
        "patch_size": int(teacher.patch_size),
        "multicam": str(teacher.multicam),
        "num_cameras": int(teacher.num_cameras),
        "camera_layout": str(teacher.camera_layout),
        "input_range": str(teacher.input_range),
        "image_mean": [
            round(float(x), 6) for x in teacher.image_mean.flatten().tolist()
        ],
        "image_std": [round(float(x), 6) for x in teacher.image_std.flatten().tolist()],
        # Informational / adopted at read time (not strict-compared):
        "num_register_tokens": int(teacher.num_register_tokens or 0),
        "key_len": KEY_LEN,
    }
    extra_hook = getattr(teacher, "cache_signature_fields", None)
    if callable(extra_hook):
        extra = extra_hook()
        if not isinstance(extra, dict):
            raise TypeError(
                "teacher.cache_signature_fields() must return a dict, got "
                f"{type(extra).__name__}."
            )
        if extra:
            signature["teacher_specific"] = extra
    preprocess_hook = getattr(teacher, "preprocess_signature_fields", None)
    if callable(preprocess_hook):
        preprocess = preprocess_hook()
        if not isinstance(preprocess, dict):
            raise TypeError(
                "teacher.preprocess_signature_fields() must return a dict, got "
                f"{type(preprocess).__name__}."
            )
        if preprocess:
            signature["preprocess"] = preprocess
    return signature


def _signature_mismatch(
    expected: Dict[str, object],
    found: Dict[str, object],
    *,
    allow_missing_teacher_specific: bool = False,
) -> List[str]:
    """Return the list of strict-signature fields that disagree (empty == match)."""
    diffs: List[str] = []
    for key in _SIGNATURE_KEYS:
        if expected.get(key) != found.get(key):
            diffs.append(
                f"{key}: expected {expected.get(key)!r} != cache {found.get(key)!r}"
            )
    if "teacher_specific" in expected or "teacher_specific" in found:
        missing_legacy_fields = (
            "teacher_specific" in expected and "teacher_specific" not in found
        )
        if not (
            allow_missing_teacher_specific and missing_legacy_fields
        ) and expected.get("teacher_specific") != found.get("teacher_specific"):
            diffs.append(
                "teacher_specific: expected "
                f"{expected.get('teacher_specific')!r} != cache "
                f"{found.get('teacher_specific')!r}"
            )
    if expected.get("preprocess") != found.get("preprocess"):
        diffs.append(
            "preprocess: expected "
            f"{expected.get('preprocess')!r} != cache "
            f"{found.get('preprocess')!r}"
        )
    if int(expected.get("key_len", KEY_LEN)) != int(found.get("key_len", KEY_LEN)):
        diffs.append(
            f"key_len: expected {expected.get('key_len')!r} != cache {found.get('key_len')!r}"
        )
    return diffs


class GridCacheWriter:
    """Streaming, sharded writer for precompute (one instance per process/rank).

    Dedupes within the process via a ``seen`` set, buffers grids, and flushes a
    ``[K, d, ph, pw]`` fp32 shard (+ aligned ``keys`` json) every ``flush_rows``.
    Each rank writes its own ``shard_r{rank}_*`` files, so ranks never contend;
    cross-rank duplicate keys (only at idx-block boundaries) are harmless — the
    reader just keeps the last occurrence (identical grid).
    """

    def __init__(
        self,
        out_dir: str | os.PathLike,
        signature: Dict[str, object],
        rank: int = 0,
        world_size: int = 1,
        flush_rows: int = 2048,
        write_meta: bool = True,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.signature = dict(signature)
        _reject_unsupported_native_balanced_cache(self.signature)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.flush_rows = int(flush_rows)
        self._seen: set[str] = set()
        self._buf_keys: List[str] = []
        self._buf_grids: List[torch.Tensor] = []
        self._seq = 0
        self.n_written = 0
        if write_meta:
            self._write_meta()

    def _write_meta(self) -> None:
        """Idempotently write the signature meta (any rank; content is identical)."""
        meta_path = self.out_dir / _META_FILENAME
        if meta_path.exists():
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing != self.signature:
                raise ValueError(
                    "Teacher grid cache output already contains a different meta.json; "
                    f"refusing to mix cache contracts in {self.out_dir}."
                )
            return
        tmp = self.out_dir / f".{_META_FILENAME}.tmp.{uuid.uuid4().hex}"
        tmp.write_text(
            json.dumps(self.signature, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(tmp, meta_path)

    def add(self, key: str, grid: torch.Tensor) -> bool:
        """Buffer one grid ``[d, ph, pw]`` under ``key``; returns False if a dup.

        The grid is detached to contiguous fp32 CPU. Flushes automatically when
        the buffer reaches ``flush_rows``.
        """
        if key in self._seen:
            return False
        self._seen.add(key)
        self._buf_keys.append(key)
        self._buf_grids.append(
            grid.detach().to(device="cpu", dtype=torch.float32).contiguous()
        )
        if len(self._buf_grids) >= self.flush_rows:
            self.flush()
        return True

    def add_batch(self, keys: List[str], grids: torch.Tensor) -> int:
        """Add a batch of grids ``[N, d, ph, pw]`` (one per key); returns #new."""
        if grids.shape[0] != len(keys):
            raise ValueError(f"add_batch: {len(keys)} keys != {grids.shape[0]} grids.")
        added = 0
        for i, key in enumerate(keys):
            if self.add(key, grids[i]):
                added += 1
        return added

    def flush(self) -> None:
        """Write the current buffer as one shard (+ keys json) and clear it."""
        if not self._buf_grids:
            return
        shard = torch.stack(self._buf_grids, dim=0).contiguous()  # [K, d, ph, pw] fp32
        base = f"r{self.rank}_{self._seq:06d}"
        shard_tmp = self.out_dir / f".shard_{base}.pt.tmp.{uuid.uuid4().hex}"
        torch.save(shard, str(shard_tmp))
        os.replace(shard_tmp, self.out_dir / f"shard_{base}.pt")
        keys_tmp = self.out_dir / f".keys_{base}.json.tmp.{uuid.uuid4().hex}"
        keys_tmp.write_text(json.dumps(self._buf_keys), encoding="utf-8")
        os.replace(keys_tmp, self.out_dir / f"keys_{base}.json")
        self.n_written += len(self._buf_keys)
        self._seq += 1
        self._buf_keys = []
        self._buf_grids = []

    def close(self) -> None:
        self.flush()
        # Per-rank completion marker, written ONLY after all shards are durably flushed —
        # a preempted/aborted rank leaves no marker, so the reader can detect an incomplete
        # cache (a partial cache otherwise looks identical to a complete one). See GridCache.
        done = {
            "rank": self.rank,
            "world_size": self.world_size,
            "n_written": self.n_written,
            "n_shards": self._seq,
        }
        done_tmp = self.out_dir / f".done_r{self.rank}.json.tmp.{uuid.uuid4().hex}"
        done_tmp.write_text(json.dumps(done), encoding="utf-8")
        os.replace(done_tmp, self.out_dir / f"done_r{self.rank}.json")
        logger.info(
            "GridCacheWriter[rank %d/%d] closed: %d unique grids in %d shard(s) under %s.",
            self.rank,
            self.world_size,
            self.n_written,
            self._seq,
            self.out_dir,
        )

    def __enter__(self) -> "GridCacheWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class GridCache:
    """Read-only content-addressed grid cache (one instance per train process).

    Scans every ``keys_*.json`` under ``cache_dir`` to build a ``{key -> (shard,
    row)}`` index, validates the signature, and ``mmap``\\ s shard tensors lazily.
    ``get(key)`` returns the ``[d, ph, pw]`` fp32 grid (an mmap view; the caller
    moves it to device), or ``None`` on a miss.
    """

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        expected_signature: Optional[Dict] = None,
        require_complete: bool = False,
        allow_missing_teacher_specific: bool = False,
    ):
        self.cache_dir = Path(cache_dir)
        self.require_complete = bool(require_complete)
        self.allow_missing_teacher_specific = bool(allow_missing_teacher_specific)
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(
                f"Teacher grid cache dir not found: {self.cache_dir}. "
                "cache_mode=read needs a prebuilt teacher cache; the released configs encode online (cache_mode=off)."
            )
        meta_path = self.cache_dir / _META_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Missing {_META_FILENAME} in {self.cache_dir} — not a valid teacher grid "
                "cache (or precompute did not finish); rebuild it or use cache_mode=off."
            )
        self.signature: Dict[str, object] = json.loads(
            meta_path.read_text(encoding="utf-8")
        )
        if expected_signature is not None:
            legacy_specific_missing = (
                "teacher_specific" in expected_signature
                and "teacher_specific" not in self.signature
            )
            diffs = _signature_mismatch(
                expected_signature,
                self.signature,
                allow_missing_teacher_specific=self.allow_missing_teacher_specific,
            )
            if diffs:
                raise ValueError(
                    "Teacher grid cache signature mismatch — refusing to use a cache built "
                    f"for a different teacher config ({self.cache_dir}):\n  "
                    + "\n  ".join(diffs)
                    + "\n(The cache must be rebuilt for this teacher config.)"
                )
            if legacy_specific_missing and self.allow_missing_teacher_specific:
                logger.warning(
                    "Teacher grid cache %s predates teacher-specific signature fields; "
                    "allowing the missing field via explicit reader attestation. "
                    "All common signature and "
                    "completion checks remain enforced.",
                    self.cache_dir,
                )
        _reject_unsupported_native_balanced_cache(self.signature)

        # Build {key -> (shard_filename, row)} from the per-shard key lists.
        self._index: Dict[str, Tuple[str, int]] = {}
        self._shards: Dict[
            str, torch.Tensor
        ] = {}  # lazy, or eagerly validated in strict mode
        rank_rows: Dict[int, int] = {}
        rank_sequences: Dict[int, set[int]] = {}
        structural_issues: List[str] = []
        n_shards = 0
        for keys_path in sorted(self.cache_dir.glob("keys_r*_*.json")):
            try:
                rank_text, seq_text = keys_path.stem[len("keys_r") :].split("_", 1)
                rank = int(rank_text)
                seq = int(seq_text)
            except (TypeError, ValueError):
                structural_issues.append(f"malformed keys filename {keys_path.name}")
                continue
            shard_name = "shard_" + keys_path.name[len("keys_") : -len(".json")] + ".pt"
            if not (self.cache_dir / shard_name).exists():
                structural_issues.append(
                    f"{keys_path.name} references missing shard {shard_name}"
                )
                continue
            keys = json.loads(keys_path.read_text(encoding="utf-8"))
            if not isinstance(keys, list) or not all(
                isinstance(key, str) for key in keys
            ):
                structural_issues.append(
                    f"{keys_path.name} must contain a JSON list of string keys"
                )
                continue
            if self.require_complete:
                try:
                    shard = torch.load(
                        str(self.cache_dir / shard_name), map_location="cpu", mmap=True
                    )
                except Exception as exc:
                    structural_issues.append(
                        f"could not mmap strict cache shard {shard_name}: {exc}"
                    )
                    continue
                if not isinstance(shard, torch.Tensor):
                    structural_issues.append(
                        f"strict cache shard {shard_name} is {type(shard).__name__}, not a tensor"
                    )
                    continue
                expected_side = int(self.signature["input_size"]) // int(
                    self.signature["patch_size"]
                )
                expected_grid = (
                    int(self.signature["out_dim"]),
                    expected_side,
                    expected_side,
                )
                if shard.ndim != 4:
                    structural_issues.append(
                        f"strict cache shard {shard_name} has shape {tuple(shard.shape)}; "
                        f"expected [N, {expected_grid[0]}, {expected_grid[1]}, {expected_grid[2]}]"
                    )
                    continue
                if int(shard.shape[0]) != len(keys):
                    structural_issues.append(
                        f"strict cache shard {shard_name} has {shard.shape[0]} rows but "
                        f"{keys_path.name} has {len(keys)} keys"
                    )
                    continue
                actual_grid = tuple(int(x) for x in shard.shape[1:])
                if actual_grid != expected_grid:
                    structural_issues.append(
                        f"strict cache shard {shard_name} has shape {tuple(shard.shape)}; "
                        f"expected [N, {expected_grid[0]}, "
                        f"{expected_grid[1]}, {expected_grid[2]}]"
                    )
                    continue
                if shard.dtype != torch.float32:
                    structural_issues.append(
                        f"strict cache shard {shard_name} has dtype {shard.dtype}; expected float32"
                    )
                    continue
                self._shards[shard_name] = shard
            for row, key in enumerate(keys):
                self._index[key] = (shard_name, row)
            rank_rows[rank] = rank_rows.get(rank, 0) + len(keys)
            rank_sequences.setdefault(rank, set()).add(seq)
            n_shards += 1
        if not self._index:
            if self.require_complete and structural_issues:
                raise ValueError(
                    f"Teacher grid cache {self.cache_dir} failed strict shard validation:\n  "
                    + "\n  ".join(structural_issues)
                )
            raise ValueError(
                f"Teacher grid cache {self.cache_dir} has a meta.json but no readable "
                "shards/keys — precompute likely produced nothing."
            )
        completion_issues = structural_issues + self._completion_issues(
            rank_rows, rank_sequences
        )
        if completion_issues:
            message = (
                f"Teacher grid cache {self.cache_dir} failed completion validation:\n  "
                + "\n  ".join(completion_issues)
            )
            if self.require_complete:
                raise ValueError(message)
            logger.warning("%s", message)
        logger.info(
            "Loaded teacher grid cache %s: %d grids across %d shard(s) (signature=%s).",
            self.cache_dir,
            len(self._index),
            n_shards,
            {
                k: self.signature.get(k)
                for k in ("teacher_class", "model_id", "input_size", "multicam")
            },
        )

    def _completion_issues(
        self,
        rank_rows: Dict[int, int],
        rank_sequences: Dict[int, set[int]],
    ) -> List[str]:
        """Return marker/shard consistency errors; callers choose warn vs fail."""
        issues: List[str] = []
        markers = sorted(self.cache_dir.glob("done_r*.json"))
        if not markers:
            return ["no completion markers (done_r*.json)"]

        marker_info: Dict[int, Dict[str, int]] = {}
        world_sizes: set[int] = set()
        for marker in markers:
            try:
                payload = json.loads(marker.read_text(encoding="utf-8"))
                info = {
                    key: int(payload[key])
                    for key in ("rank", "world_size", "n_written", "n_shards")
                }
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                issues.append(f"unreadable completion marker {marker.name}: {exc}")
                continue
            filename_rank = marker.stem[len("done_r") :]
            if not filename_rank.isdigit() or int(filename_rank) != info["rank"]:
                issues.append(
                    f"marker {marker.name} disagrees with payload rank={info['rank']}"
                )
            rank = info["rank"]
            if rank in marker_info:
                issues.append(f"duplicate completion payload for rank {rank}")
            marker_info[rank] = info
            world_sizes.add(info["world_size"])
            if info["world_size"] <= 0:
                issues.append(
                    f"rank {rank} has invalid world_size={info['world_size']}"
                )
            if info["n_written"] < 0 or info["n_shards"] < 0:
                issues.append(f"rank {rank} has negative n_written/n_shards: {info}")

        if len(world_sizes) != 1:
            issues.append(
                f"completion markers disagree on world_size: {sorted(world_sizes)}"
            )
            return issues

        world_size = next(iter(world_sizes))
        expected_ranks = set(range(world_size))
        observed_ranks = set(marker_info)
        missing = sorted(expected_ranks - observed_ranks)
        extra = sorted(observed_ranks - expected_ranks)
        if missing:
            issues.append(f"missing completion marker rank(s) {missing}")
        if extra:
            issues.append(f"completion marker rank(s) outside world_size: {extra}")
        data_without_markers = sorted(set(rank_rows) - observed_ranks)
        if data_without_markers:
            issues.append(
                f"cache data exists without completion markers: {data_without_markers}"
            )

        for rank, info in marker_info.items():
            rows = rank_rows.get(rank, 0)
            sequences = rank_sequences.get(rank, set())
            if info["n_written"] != rows:
                issues.append(
                    f"rank {rank} marker n_written={info['n_written']} but keys contain {rows} rows"
                )
            if info["n_shards"] != len(sequences):
                issues.append(
                    f"rank {rank} marker n_shards={info['n_shards']} but found "
                    f"{len(sequences)} key/shard pairs"
                )
            expected_sequences = set(range(info["n_shards"]))
            if sequences != expected_sequences:
                issues.append(
                    f"rank {rank} shard sequence mismatch: expected "
                    f"{sorted(expected_sequences)}, found {sorted(sequences)}"
                )
        return issues

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def _shard(self, shard_name: str) -> torch.Tensor:
        t = self._shards.get(shard_name)
        if t is None:
            t = torch.load(
                str(self.cache_dir / shard_name), map_location="cpu", mmap=True
            )
            self._shards[shard_name] = t
        return t

    def get(self, key: str) -> Optional[torch.Tensor]:
        """Return the ``[d, ph, pw]`` fp32 grid for ``key``, or ``None`` on a miss."""
        loc = self._index.get(key)
        if loc is None:
            return None
        shard_name, row = loc
        shard = self._shard(shard_name)
        if row >= shard.shape[0]:
            # Torn keys/shard pair (e.g. a rerun overwrote a shard with a shorter one):
            # degrade to a graceful miss rather than IndexError mid-training.
            message = (
                f"Torn cache pair {shard_name}: row {row} >= {shard.shape[0]} rows; "
                "rebuild the cache."
            )
            if self.require_complete:
                raise ValueError(message)
            logger.warning("%s Treating it as a miss.", message)
            return None
        return shard[row]

    def adopt_into(self, teacher) -> None:
        """Adopt cache-recorded backbone params a read can't infer onto ``teacher``.

        ``num_register_tokens`` is normally inferred from the backbone config at
        ``load()``; in cache-read mode the backbone is not loaded, so set it from
        the signature recorded at precompute time. This keeps a (rare) miss-fallback
        ``_backbone_patch_grid`` call correct.
        """
        nreg = self.signature.get("num_register_tokens")
        if nreg is not None and getattr(teacher, "num_register_tokens", None) is None:
            teacher.num_register_tokens = int(nreg)
