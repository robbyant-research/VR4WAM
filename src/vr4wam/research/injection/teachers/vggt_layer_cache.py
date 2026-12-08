# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Content-addressed multi-view layer-bank cache for VGGT-Omega.

VGGT-Omega is not compatible with the per-crop cache used by DINO/SigLIP: one
view's feature depends on the other views through global attention. This cache
therefore keys one ordered, concatenated multi-camera frame and stores a
configured subset of Omega's 24 post-LayerNorm aggregator states. Values are
resampled and assembled directly on the runtime DiT token grid. The cache
signature pins both the layer set and grid so training cannot silently consume
targets with a different feature contract.

Layout::

    <cache_dir>/
      meta.json
      COMPLETE.json
      keys_r0_000000.json
      layer_04/shard_r0_000000.pt
      layer_11/shard_r0_000000.pt
      layer_17/shard_r0_000000.pt
      layer_23/shard_r0_000000.pt
      done_r0.json

Layer files are separate so a single-layer experiment mmaps and reads only the
requested layer. Values are stored as fp16: the real Omega aggregator emits
fp32 post-LN features even with a bf16 backbone, and fp16 is much more accurate
than bf16 for those normalized values at the same two-byte storage cost.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

SCHEMA = "vggt-omega-multiview-layer-bank-v1"
KEY_LEN = 32
META_FILENAME = "meta.json"
COMPLETE_FILENAME = "COMPLETE.json"
DEFAULT_AVAILABLE_LAYERS = (4, 11, 17, 23)
STORAGE_DTYPE = torch.float16
STORAGE_DTYPE_NAME = "float16"

_SIGNATURE_KEYS = (
    "schema",
    "teacher_class",
    "model_id",
    "model_fingerprint",
    "base_feature_dim",
    "input_size",
    "patch_size",
    "multicam",
    "num_cameras",
    "camera_layout",
    "input_range",
    "image_mean",
    "image_std",
    "available_layers",
    "normalize_target",
    "compute_dtype",
    "target_grid_size",
    "storage_dtype",
    "key_len",
)


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    tmp = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _json_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def frame_group_sha256(frame: torch.Tensor) -> str:
    """Hash one ordered concatenated multi-camera frame.

    Accepts ``[3,H,W]`` or ``[1,3,H,W]``. Camera order is encoded in the
    concatenated bytes, while shape and dtype tags prevent accidental
    cross-contract collisions.
    """

    if frame.ndim == 4:
        if int(frame.shape[0]) != 1:
            raise ValueError(
                "frame_group_sha256 accepts at most one batch row; "
                f"got shape {tuple(frame.shape)}."
            )
        frame = frame[0]
    if frame.ndim != 3 or int(frame.shape[0]) != 3:
        raise ValueError(f"Expected frame [3,H,W], got {tuple(frame.shape)}.")
    canonical = frame.detach().to(device="cpu", dtype=torch.float32).contiguous()
    header = f"ordered-concat|float32|shape={tuple(canonical.shape)}|".encode("ascii")
    return hashlib.sha256(header + canonical.numpy().tobytes()).hexdigest()[:KEY_LEN]


def vggt_layer_cache_signature(teacher) -> Dict[str, object]:
    """Build the cache signature independent of the selected output layer(s)."""

    preprocess = teacher.preprocess_signature_fields()
    model_fingerprint = str(teacher.cache_model_fingerprint)
    if preprocess:
        # Old readers compare model_fingerprint but do not know the newer
        # top-level preprocess field. Decorating it makes them fail closed too.
        encoded = json.dumps(preprocess, sort_keys=True, separators=(",", ":"))
        model_fingerprint = f"{model_fingerprint}|preprocess={encoded}"
    signature = {
        "schema": SCHEMA,
        "teacher_class": type(teacher).__name__,
        "model_id": str(teacher.model_id),
        "model_fingerprint": model_fingerprint,
        "base_feature_dim": int(teacher.base_feature_dim),
        "input_size": int(teacher.input_size),
        "patch_size": int(teacher.patch_size),
        "multicam": str(teacher.multicam),
        "num_cameras": int(teacher.num_cameras),
        "camera_layout": str(teacher.camera_layout),
        "input_range": str(teacher.input_range),
        "image_mean": [round(float(x), 6) for x in teacher.image_mean.flatten().tolist()],
        "image_std": [round(float(x), 6) for x in teacher.image_std.flatten().tolist()],
        "available_layers": [int(x) for x in teacher.available_feature_layers],
        "normalize_target": bool(teacher.normalize_target),
        "compute_dtype": str(teacher.compute_dtype),
        "target_grid_size": [int(x) for x in teacher.cache_grid_size],
        "storage_dtype": STORAGE_DTYPE_NAME,
        "key_len": KEY_LEN,
    }
    if preprocess:
        signature["preprocess"] = preprocess
    return signature


def _signature_mismatch(
    expected: Mapping[str, object], found: Mapping[str, object]
) -> list[str]:
    diffs = []
    for key in _SIGNATURE_KEYS:
        if expected.get(key) != found.get(key):
            diffs.append(f"{key}: expected {expected.get(key)!r} != cache {found.get(key)!r}")
    if expected.get("preprocess") != found.get("preprocess"):
        diffs.append(
            "preprocess: expected "
            f"{expected.get('preprocess')!r} != cache {found.get('preprocess')!r}"
        )
    return diffs


def _layer_shard_path(root: Path, layer: int, base: str) -> Path:
    return root / f"layer_{int(layer):02d}" / f"shard_{base}.pt"


class VGGTOmegaLayerCacheWriter:
    """Streaming sharded writer for aligned VGGT layer banks."""

    def __init__(
        self,
        out_dir: str | os.PathLike,
        signature: Mapping[str, object],
        *,
        rank: int = 0,
        world_size: int = 1,
        flush_rows: int = 2048,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.signature = dict(signature)
        if self.signature.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported VGGT cache schema: {self.signature.get('schema')!r}.")
        self.layers = tuple(int(x) for x in self.signature["available_layers"])
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError(f"available_layers must be unique and non-empty, got {self.layers}.")
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.flush_rows = int(flush_rows)
        if self.flush_rows <= 0:
            raise ValueError(f"flush_rows must be positive, got {self.flush_rows}.")
        self._seen: set[str] = set()
        self._buf_keys: list[str] = []
        self._buf_layers: Dict[int, list[torch.Tensor]] = {layer: [] for layer in self.layers}
        self._seq = 0
        self.n_written = 0
        self._closed = False
        self._write_meta()
        for layer in self.layers:
            (self.out_dir / f"layer_{layer:02d}").mkdir(parents=True, exist_ok=True)

    def _write_meta(self) -> None:
        path = self.out_dir / META_FILENAME
        if path.exists():
            found = json.loads(path.read_text(encoding="utf-8"))
            diffs = _signature_mismatch(self.signature, found)
            if diffs:
                raise ValueError(
                    "Existing VGGT cache metadata disagrees with this writer:\n  "
                    + "\n  ".join(diffs)
                )
            return
        _atomic_write_json(path, self.signature)

    def add(self, key: str, layer_grids: Mapping[int, torch.Tensor]) -> bool:
        if key in self._seen:
            return False
        if set(layer_grids) != set(self.layers):
            raise ValueError(
                f"Layer bank keys {sorted(layer_grids)} != expected {list(self.layers)}."
            )
        expected_dim = int(self.signature["base_feature_dim"])
        expected_h, expected_w = (int(x) for x in self.signature["target_grid_size"])
        for layer in self.layers:
            grid = layer_grids[layer]
            if tuple(grid.shape) != (expected_dim, expected_h, expected_w):
                raise ValueError(
                    f"Layer {layer} grid shape {tuple(grid.shape)} != "
                    f"{(expected_dim, expected_h, expected_w)}."
                )
        self._seen.add(key)
        self._buf_keys.append(str(key))
        for layer in self.layers:
            self._buf_layers[layer].append(
                layer_grids[layer]
                .detach()
                .to(device="cpu", dtype=STORAGE_DTYPE)
                .contiguous()
            )
        if len(self._buf_keys) >= self.flush_rows:
            self.flush()
        return True

    def add_batch(self, keys: Sequence[str], layer_grids: Mapping[int, torch.Tensor]) -> int:
        if set(layer_grids) != set(self.layers):
            raise ValueError(
                f"Layer bank keys {sorted(layer_grids)} != expected {list(self.layers)}."
            )
        if any(int(layer_grids[layer].shape[0]) != len(keys) for layer in self.layers):
            shapes = {layer: tuple(layer_grids[layer].shape) for layer in self.layers}
            raise ValueError(f"Batch rows do not match {len(keys)} keys: {shapes}.")
        added = 0
        for row, key in enumerate(keys):
            if self.add(key, {layer: layer_grids[layer][row] for layer in self.layers}):
                added += 1
        return added

    def flush(self) -> None:
        if not self._buf_keys:
            return
        base = f"r{self.rank}_{self._seq:06d}"
        for layer in self.layers:
            shard = torch.stack(self._buf_layers[layer], dim=0).contiguous()
            final_path = _layer_shard_path(self.out_dir, layer, base)
            tmp_path = final_path.parent / f".{final_path.name}.tmp.{uuid.uuid4().hex}"
            torch.save(shard, str(tmp_path))
            os.replace(tmp_path, final_path)
        keys_path = self.out_dir / f"keys_{base}.json"
        _atomic_write_json(keys_path, {"keys": list(self._buf_keys)})
        self.n_written += len(self._buf_keys)
        self._seq += 1
        self._buf_keys = []
        self._buf_layers = {layer: [] for layer in self.layers}

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        done = {
            "rank": self.rank,
            "world_size": self.world_size,
            "n_written": self.n_written,
            "n_shards": self._seq,
            "signature_sha256": _json_sha256(self.signature),
        }
        _atomic_write_json(self.out_dir / f"done_r{self.rank}.json", done)
        self._closed = True
        logger.info(
            "VGGTOmegaLayerCacheWriter[%d/%d] closed: %d frame groups, %d shards, layers=%s.",
            self.rank,
            self.world_size,
            self.n_written,
            self._seq,
            self.layers,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _read_keys_file(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    keys = payload.get("keys") if isinstance(payload, dict) else payload
    if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
        raise ValueError(f"Malformed key file {path}.")
    return keys


def finalize_vggt_layer_cache(cache_dir: str | os.PathLike) -> Dict[str, object]:
    """Validate every rank/shard and atomically write ``COMPLETE.json``."""

    root = Path(cache_dir)
    meta_path = root / META_FILENAME
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}.")
    signature = json.loads(meta_path.read_text(encoding="utf-8"))
    if signature.get("schema") != SCHEMA:
        raise ValueError(f"Unexpected cache schema {signature.get('schema')!r}.")
    layers = tuple(int(x) for x in signature["available_layers"])
    expected_dim = int(signature["base_feature_dim"])
    expected_h, expected_w = (int(x) for x in signature["target_grid_size"])

    markers = sorted(root.glob("done_r*.json"))
    if not markers:
        raise ValueError("No done_r*.json completion markers found.")
    done_by_rank = {}
    world_sizes = set()
    for marker in markers:
        info = json.loads(marker.read_text(encoding="utf-8"))
        rank = int(info["rank"])
        done_by_rank[rank] = info
        world_sizes.add(int(info["world_size"]))
    if len(world_sizes) != 1:
        raise ValueError(f"Completion markers disagree on world_size: {sorted(world_sizes)}.")
    world_size = world_sizes.pop()
    missing_ranks = sorted(set(range(world_size)) - set(done_by_rank))
    if missing_ranks:
        raise ValueError(f"VGGT cache is incomplete; missing rank(s) {missing_ranks}.")

    all_keys: set[str] = set()
    total_rows = 0
    shard_count = 0
    layer_bytes = {str(layer): 0 for layer in layers}
    for keys_path in sorted(root.glob("keys_r*_*.json")):
        keys = _read_keys_file(keys_path)
        base = keys_path.name[len("keys_") : -len(".json")]
        for layer in layers:
            shard_path = _layer_shard_path(root, layer, base)
            if not shard_path.exists():
                raise FileNotFoundError(f"Missing layer shard {shard_path} for {keys_path.name}.")
            try:
                shard = torch.load(str(shard_path), map_location="cpu", mmap=True, weights_only=True)
            except TypeError:  # torch versions before weights_only support
                shard = torch.load(str(shard_path), map_location="cpu", mmap=True)
            expected_shape = (len(keys), expected_dim, expected_h, expected_w)
            if tuple(shard.shape) != expected_shape:
                raise ValueError(
                    f"{shard_path} shape {tuple(shard.shape)} != {expected_shape}."
                )
            if shard.dtype != STORAGE_DTYPE:
                raise ValueError(f"{shard_path} dtype {shard.dtype} != {STORAGE_DTYPE}.")
            layer_bytes[str(layer)] += int(shard_path.stat().st_size)
        all_keys.update(keys)
        total_rows += len(keys)
        shard_count += 1

    expected_shards = sum(int(info["n_shards"]) for info in done_by_rank.values())
    expected_rows = sum(int(info["n_written"]) for info in done_by_rank.values())
    if shard_count != expected_shards or total_rows != expected_rows:
        raise ValueError(
            "Shard/key totals disagree with rank completion markers: "
            f"shards {shard_count}!={expected_shards}, rows {total_rows}!={expected_rows}."
        )
    if not all_keys:
        raise ValueError("VGGT cache contains zero keys.")
    key_set_sha256 = hashlib.sha256("\n".join(sorted(all_keys)).encode("ascii")).hexdigest()
    complete = {
        "schema": SCHEMA,
        "signature_sha256": _json_sha256(signature),
        "world_size": world_size,
        "shards": shard_count,
        "rows_total": total_rows,
        "keys_unique": len(all_keys),
        "duplicate_rows": total_rows - len(all_keys),
        "key_set_sha256": key_set_sha256,
        "layer_bytes": layer_bytes,
    }
    _atomic_write_json(root / COMPLETE_FILENAME, complete)
    return complete


class VGGTOmegaLayerCache:
    """Strict mmap reader for a finalized VGGT layer-bank cache."""

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        *,
        expected_signature: Optional[Mapping[str, object]] = None,
        require_complete: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / META_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing VGGT cache metadata: {meta_path}.")
        self.signature: Dict[str, object] = json.loads(meta_path.read_text(encoding="utf-8"))
        if expected_signature is not None:
            diffs = _signature_mismatch(expected_signature, self.signature)
            if diffs:
                raise ValueError(
                    "VGGT layer cache signature mismatch:\n  " + "\n  ".join(diffs)
                )
        self.layers = tuple(int(x) for x in self.signature["available_layers"])
        self.complete = None
        complete_path = self.cache_dir / COMPLETE_FILENAME
        if require_complete and not complete_path.exists():
            raise FileNotFoundError(
                f"Missing {complete_path}; partial VGGT caches are never readable in training."
            )
        if complete_path.exists():
            self.complete = json.loads(complete_path.read_text(encoding="utf-8"))
            expected_sha = _json_sha256(self.signature)
            if self.complete.get("signature_sha256") != expected_sha:
                raise ValueError("VGGT cache COMPLETE.json does not match meta.json.")

        self._index: Dict[str, Tuple[str, int]] = {}
        for keys_path in sorted(self.cache_dir.glob("keys_r*_*.json")):
            keys = _read_keys_file(keys_path)
            base = keys_path.name[len("keys_") : -len(".json")]
            for layer in self.layers:
                shard_path = _layer_shard_path(self.cache_dir, layer, base)
                if not shard_path.exists():
                    raise FileNotFoundError(f"Missing VGGT layer shard {shard_path}.")
            for row, key in enumerate(keys):
                self._index[key] = (base, row)
        if not self._index:
            raise ValueError(f"VGGT layer cache {self.cache_dir} contains no readable keys.")
        if self.complete is not None and int(self.complete["keys_unique"]) != len(self._index):
            raise ValueError(
                f"VGGT cache index has {len(self._index)} keys but COMPLETE.json records "
                f"{self.complete['keys_unique']}."
            )
        self._shards: Dict[Tuple[int, str], torch.Tensor] = {}
        logger.info(
            "Loaded finalized VGGT layer cache %s: %d frame groups, layers=%s.",
            self.cache_dir,
            len(self._index),
            self.layers,
        )

    def __len__(self) -> int:
        return len(self._index)

    def _shard(self, layer: int, base: str) -> torch.Tensor:
        cache_key = (int(layer), base)
        shard = self._shards.get(cache_key)
        if shard is None:
            path = _layer_shard_path(self.cache_dir, layer, base)
            try:
                shard = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
            except TypeError:
                shard = torch.load(str(path), map_location="cpu", mmap=True)
            self._shards[cache_key] = shard
        return shard

    def get(
        self, key: str, layers: Optional[Iterable[int]] = None
    ) -> Optional[Dict[int, torch.Tensor]]:
        location = self._index.get(key)
        if location is None:
            return None
        requested = tuple(dict.fromkeys(int(x) for x in (layers or self.layers)))
        unknown = sorted(set(requested) - set(self.layers))
        if unknown:
            raise ValueError(f"Requested uncached VGGT layer(s) {unknown}; available={self.layers}.")
        base, row = location
        out = {}
        for layer in requested:
            shard = self._shard(layer, base)
            if row >= int(shard.shape[0]):
                raise ValueError(
                    f"Torn VGGT cache shard layer={layer} base={base}: row {row} >= {shard.shape[0]}."
                )
            out[layer] = shard[row]
        return out
