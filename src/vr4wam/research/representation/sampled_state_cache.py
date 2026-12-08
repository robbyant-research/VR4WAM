# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Projected states for exactly the training windows one fixed-budget run visits.

A full projected cache costs one teacher pass per legal window. On AgiBot (about
90.4M windows) a 40k-step GB128 run reads only the prefix of the epoch-0
``ResumableEpochSampler`` permutation (5.12M windows), and every run with the same
dataset, seed and global batch reads the same prefix. This module builds and reads
that prefix for one frozen composition space:

* rows are exactly what ``FrozenCompositionSpace.targets`` returns online
  (``[3*H*W, 32]`` in bf16), stored in blocks of consecutive permutation
  positions, so one optimizer step reads one block;
* only the training dataset is wrapped: validation and inference keep encoding
  online, and a training window outside the prefix fails closed instead of
  silently falling back to the teacher.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

SAMPLED_FORMAT = "fastwam_sampled_projected_state_cache_v1"
SAMPLER_IMPLEMENTATION = "vr4wam.utils.samplers.ResumableEpochSampler/epoch0_randperm"
COMPLETE_FILENAME = "COMPLETE.json"
PREFIX_FILENAME = "prefix_indices.npy"
SORTED_FILENAME = "sorted_indices.npy"
SORTED_POSITIONS_FILENAME = "sorted_positions.npy"
STATE_DTYPE = torch.bfloat16
KEY_PREFIX = "sampled_projected_state/"


def sampled_state_outside_key(profile_name: str) -> str:
    """Marks a served window outside the cache prefix; training refuses a marked sample."""
    return sampled_state_key(profile_name) + "/outside_prefix"


def sampled_state_key(profile_name: str) -> str:
    """Sample key that carries one profile's cached state (training data only)."""
    return KEY_PREFIX + str(profile_name)


def sampler_prefix(dataset_length: int, *, seed: int, positions: int) -> torch.Tensor:
    """The first ``positions`` indices ``ResumableEpochSampler`` yields in epoch 0."""
    dataset_length, positions = int(dataset_length), int(positions)
    if not 0 < positions <= dataset_length:
        raise ValueError("A sampled cache covers a non-empty prefix of one epoch.")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return torch.randperm(dataset_length, generator=generator)[:positions].contiguous()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sampler_contract(
    *, dataset_length: int, seed: int, global_batch: int, optimizer_steps: int,
    prefix: torch.Tensor,
) -> dict[str, Any]:
    positions = int(global_batch) * int(optimizer_steps)
    if prefix.ndim != 1 or int(prefix.numel()) != positions:
        raise ValueError("Sampler prefix length differs from global_batch * optimizer_steps.")
    return {
        "implementation": SAMPLER_IMPLEMENTATION,
        "dataset_length": int(dataset_length),
        "seed": int(seed),
        "global_batch": int(global_batch),
        "optimizer_steps": int(optimizer_steps),
        "positions": positions,
        "prefix_sha256": _sha256_bytes(prefix.to(torch.int64).numpy().tobytes()),
    }


def block_name(block: int) -> str:
    return f"block_{int(block):06d}.pt"


def _load_index(path: Path) -> np.ndarray:
    # Memory-map when the filesystem allows it (shared page cache across workers).
    try:
        return np.load(path, mmap_mode="r")
    except (OSError, ValueError):
        return np.load(path)


def _load_block(path: Path) -> dict[str, Any]:
    # mmap reads only the served rows; fall back to a full read on filesystems without mmap.
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except (OSError, RuntimeError):
        return torch.load(path, map_location="cpu", weights_only=True)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_bytes(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())


class SampledStateWriter:
    """Write one block of consecutive permutation positions at a time (resumable)."""

    def __init__(self, root: str | os.PathLike, *, prefix: torch.Tensor, block_size: int,
                 row_shape: tuple[int, ...]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix.to(torch.int64)
        self.block_size = int(block_size)
        if self.block_size <= 0:
            raise ValueError("block_size must be positive.")
        self.row_shape = tuple(int(v) for v in row_shape)
        self.num_blocks = (int(self.prefix.numel()) + self.block_size - 1) // self.block_size

    def span(self, block: int) -> tuple[int, int]:
        if not 0 <= int(block) < self.num_blocks:
            raise IndexError(f"Block {block} outside [0, {self.num_blocks}).")
        start = int(block) * self.block_size
        return start, min(start + self.block_size, int(self.prefix.numel()))

    def indices(self, block: int) -> torch.Tensor:
        start, end = self.span(block)
        return self.prefix[start:end]

    def sidecar(self, block: int) -> Path:
        return self.root / (block_name(block) + ".json")

    def done(self, block: int) -> bool:
        side = self.sidecar(block)
        if not side.exists():
            return False
        meta = json.loads(side.read_text())
        path = self.root / block_name(block)
        return path.exists() and path.stat().st_size == int(meta["bytes"])

    def write(self, block: int, rows: torch.Tensor) -> dict[str, Any]:
        start, end = self.span(block)
        expected = (end - start, *self.row_shape)
        if tuple(rows.shape) != expected:
            raise ValueError(f"Block {block} rows {tuple(rows.shape)} != {expected}.")
        if not torch.isfinite(rows.float()).all():
            raise ValueError(f"Block {block} has non-finite states.")
        path = self.root / block_name(block)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save({"block": int(block), "start": start, "indices": self.prefix[start:end].clone(),
                    "rows": rows.detach().to(device="cpu", dtype=STATE_DTYPE).contiguous()}, tmp)
        with tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        meta = {"block": int(block), "start": start, "end": end, "rows": end - start,
                "bytes": path.stat().st_size, "sha256": _file_sha256(path)}
        _atomic_json(self.sidecar(block), meta)
        return meta


def finalize_sampled_state_cache(
    root: str | os.PathLike, *, signature: Mapping[str, Any], prefix: torch.Tensor,
    block_size: int, row_shape: tuple[int, ...],
) -> dict[str, Any]:
    """Seal a fully written prefix: every block present, sizes recorded, index maps written."""
    root = Path(root)
    writer = SampledStateWriter(root, prefix=prefix, block_size=block_size, row_shape=row_shape)
    blocks = []
    for block in range(writer.num_blocks):
        if not writer.done(block):
            raise RuntimeError(f"Sampled cache block {block} is missing or incomplete.")
        meta = json.loads(writer.sidecar(block).read_text())
        if (int(meta["start"]), int(meta["end"])) != writer.span(block):
            raise RuntimeError(f"Sampled cache block {block} covers the wrong positions.")
        blocks.append({"name": block_name(block), **meta})
    prefix64 = prefix.to(torch.int64).numpy()
    order = np.argsort(prefix64, kind="stable")
    sorted_indices = prefix64[order]
    if np.any(sorted_indices[1:] == sorted_indices[:-1]):
        raise RuntimeError("Sampler prefix repeats a window; one epoch never does.")
    for name, array in ((PREFIX_FILENAME, prefix64), (SORTED_FILENAME, sorted_indices),
                        (SORTED_POSITIONS_FILENAME, order.astype(np.int64))):
        tmp = root / f".{name}.{os.getpid()}.tmp.npy"
        np.save(tmp, array)
        os.replace(tmp, root / name)
    complete = {
        "format": SAMPLED_FORMAT, "signature": dict(signature), "block_size": int(block_size),
        "row_shape": list(row_shape), "storage_dtype": str(STATE_DTYPE),
        "positions": int(prefix64.size), "blocks": blocks,
        "index_files": {name: _file_sha256(root / name)
                        for name in (PREFIX_FILENAME, SORTED_FILENAME, SORTED_POSITIONS_FILENAME)},
    }
    _atomic_json(root / COMPLETE_FILENAME, complete)
    return complete


class SampledStateCache:
    """Read rows by dataset index; an index outside the cached prefix raises KeyError."""

    def __init__(self, root: str | os.PathLike, *, expected_signature: Mapping[str, Any],
                 max_open_blocks: int = 4, verify_files: bool = True) -> None:
        self.root = Path(root)
        complete_path = self.root / COMPLETE_FILENAME
        if not complete_path.exists():
            raise FileNotFoundError(f"Sampled cache is not sealed: {complete_path}")
        complete = json.loads(complete_path.read_text())
        if complete.get("format") != SAMPLED_FORMAT:
            raise ValueError("Unsupported sampled cache format.")
        if complete.get("storage_dtype") != str(STATE_DTYPE):
            raise ValueError("Sampled cache storage dtype differs.")
        signature = complete["signature"]
        for key, value in expected_signature.items():
            if json.loads(json.dumps(signature.get(key))) != json.loads(json.dumps(value)):
                raise ValueError(f"Sampled cache {key} differs from this run.")
        self.signature = signature
        self.block_size = int(complete["block_size"])
        self.row_shape = tuple(int(v) for v in complete["row_shape"])
        self.positions = int(complete["positions"])
        self.blocks = complete["blocks"]
        if len(self.blocks) != (self.positions + self.block_size - 1) // self.block_size:
            raise ValueError("Sampled cache block count differs from its positions.")
        if verify_files:
            for block in self.blocks:
                path = self.root / block["name"]
                if not path.exists() or path.stat().st_size != int(block["bytes"]):
                    raise ValueError(f"Sampled cache block is missing or truncated: {path}")
            for name, digest in complete["index_files"].items():
                if _file_sha256(self.root / name) != digest:
                    raise ValueError(f"Sampled cache index file changed: {name}")
        self._sorted = _load_index(self.root / SORTED_FILENAME)
        self._sorted_positions = _load_index(self.root / SORTED_POSITIONS_FILENAME)
        if self._sorted.shape != (self.positions,) or self._sorted_positions.shape != (self.positions,):
            raise ValueError("Sampled cache index maps differ from its positions.")
        self.max_open_blocks = int(max_open_blocks)
        self._open: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def __len__(self) -> int:
        return self.positions

    def position(self, index: int) -> int:
        index = int(index)
        slot = int(np.searchsorted(self._sorted, index))
        if slot >= self.positions or int(self._sorted[slot]) != index:
            raise KeyError(
                f"Window {index} is outside the sampled cache prefix; this run's sampler, "
                "budget or dataset differs from the cache."
            )
        return int(self._sorted_positions[slot])

    def _block(self, block: int) -> dict[str, Any]:
        if block in self._open:
            self._open.move_to_end(block)
            return self._open[block]
        payload = _load_block(self.root / block_name(block))
        if int(payload["block"]) != block or int(payload["start"]) != block * self.block_size:
            raise ValueError(f"Sampled cache block {block} holds the wrong positions.")
        if tuple(payload["rows"].shape[1:]) != self.row_shape or payload["rows"].dtype != STATE_DTYPE:
            raise ValueError(f"Sampled cache block {block} has the wrong row shape or dtype.")
        self._open[block] = payload
        while len(self._open) > self.max_open_blocks:
            self._open.popitem(last=False)
        return payload

    def get_row(self, index: int) -> torch.Tensor:
        position = self.position(index)
        block, row = divmod(position, self.block_size)
        payload = self._block(block)
        if int(payload["indices"][row]) != int(index):
            raise ValueError(f"Sampled cache block {block} row {row} is not window {index}.")
        return payload["rows"][row].clone()

    def __getstate__(self):
        state = self.__dict__.copy()
        # Workers reopen memory maps and blocks lazily after fork/spawn.
        state["_open"] = OrderedDict()
        state["_sorted"] = None
        state["_sorted_positions"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._sorted = _load_index(self.root / SORTED_FILENAME)
        self._sorted_positions = _load_index(self.root / SORTED_POSITIONS_FILENAME)


class SampledStateDataset(Dataset):
    """Training-only wrapper: adds each served window's cached state; misses fail closed."""

    def __init__(self, dataset: Dataset, cache: SampledStateCache, profile_name: str) -> None:
        enable_index = getattr(dataset, "enable_video_latent_cache_index", None)
        if not callable(enable_index):
            raise TypeError("A sampled state cache requires actual dataset indices.")
        enable_index()
        self.dataset = dataset
        self.cache = cache
        self.key = sampled_state_key(profile_name)
        self.outside_key = sampled_state_outside_key(profile_name)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getattr__(self, name: str):
        if name in {"dataset", "cache", "key", "outside_key"}:
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        if not isinstance(sample, dict) or CACHE_INDEX_KEY not in sample:
            raise KeyError("Sampled state cache requires dictionary samples with the served index.")
        served = int(sample[CACHE_INDEX_KEY])
        if served != int(index):
            # AgiBot windows load strictly; a substituted window is outside the sampler contract.
            raise ValueError(f"Dataset served window {served} for requested {index}.")
        sample = dict(sample)
        try:
            sample[self.key] = self.cache.get_row(served)
        except KeyError:
            # The loader looks one batch past the last optimizer step (accelerate's end-of-data
            # check); that batch is never trained on. A marked window that reaches training, or a
            # batch mixing marked and cached windows (collate fails), still fails closed.
            sample[self.outside_key] = True
        return sample


def cache_signature(*, space: Any, dataset_contract: Mapping[str, Any],
                    sampler: Mapping[str, Any]) -> dict[str, Any]:
    """What the cache holds: profile, interface, grid, dataset and sampler prefix.

    It does not record which PCA file the states were computed with: rebuild the cache
    after refitting the PCA.
    """
    from vr4wam.research.single_space_profiles import profile_contract

    return {
        "profile": profile_contract(space.profile),
        "interface": str(space.projection_kind),
        "target_grid": list(space.target_grid),
        "state_dim": int(space.state_dim),
        "dataset": json.loads(json.dumps(dict(dataset_contract))),
        "sampler": dict(sampler),
    }


def sampled_cache_entries(settings: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(profile, dir) per cache: one ``profile``/``dir`` pair or ``caches: {profile: dir}``."""
    caches = settings.get("caches")
    single = "profile" in settings or "dir" in settings
    if caches is None:
        if not single:
            raise ValueError("sampled_state_cache needs profile/dir or caches.")
        return [(str(settings["profile"]), str(settings["dir"]))]
    if single:
        raise ValueError("Use sampled_state_cache.profile/dir or .caches, not both.")
    if not isinstance(caches, Mapping) or not caches:
        raise ValueError("sampled_state_cache.caches must map each profile to its cache dir.")
    return [(str(profile), str(root)) for profile, root in caches.items()]


def attach_sampled_state_cache(model: Any, dataset: Dataset, cfg: Any, *, seed: int,
                               global_batch: int, max_steps: int) -> SampledStateDataset:
    """Wrap the training dataset after proving this run reads only cached windows.

    Each configured cache serves one frozen online space; several caches wrap in turn.
    """
    from omegaconf import OmegaConf

    from vr4wam.utils.video_latent_cache import build_dataset_index_contract

    settings = OmegaConf.to_container(cfg.sampled_state_cache, resolve=True)
    dataset_contract = build_dataset_index_contract(cfg.data.train, dataset)
    for profile, root in sampled_cache_entries(settings):
        dataset = _attach_one(model, dataset, profile, root, dataset_contract, seed=seed,
                              global_batch=global_batch, max_steps=max_steps)
    return dataset


def _attach_one(model: Any, dataset: Dataset, profile: str, root: str,
                dataset_contract: Mapping[str, Any], *, seed: int, global_batch: int,
                max_steps: int) -> SampledStateDataset:
    spaces = [space for space in getattr(model, "_frozen_spaces", ()) or ()
              if space is not None and space.profile.name == profile]
    if len(spaces) != 1:
        raise ValueError(f"Sampled cache profile {profile!r} is not one frozen composition space.")
    space = spaces[0]
    if space.target_mode != "online":
        raise ValueError("A sampled cache replaces online training encoding only.")
    expected = cache_signature(space=space, dataset_contract=dataset_contract, sampler={})
    expected.pop("sampler")
    cache = SampledStateCache(root, expected_signature=expected)
    sampler = cache.signature["sampler"]
    wanted = {"implementation": SAMPLER_IMPLEMENTATION, "dataset_length": len(dataset),
              "seed": int(seed), "global_batch": int(global_batch)}
    for key, value in wanted.items():
        if sampler.get(key) != value:
            raise ValueError(f"Sampled cache sampler {key} {sampler.get(key)!r} != run {value!r}.")
    if int(max_steps) > int(sampler["optimizer_steps"]):
        raise ValueError(f"The run needs {max_steps} steps; the cache covers {sampler['optimizer_steps']}.")
    prefix = sampler_prefix(len(dataset), seed=int(seed), positions=int(sampler["positions"]))
    if sampler_contract(dataset_length=len(dataset), seed=int(seed), global_batch=int(global_batch),
                        optimizer_steps=int(sampler["optimizer_steps"]), prefix=prefix) != sampler:
        raise ValueError("Sampled cache prefix differs from this run's sampler permutation.")
    if tuple(cache.row_shape) != (space.target_grid[0] * space.target_grid[1] * space.target_grid[2],
                                  int(space.state_dim)):
        raise ValueError("Sampled cache row shape differs from the composition space.")
    space.sampled_state_key = sampled_state_key(profile)
    return SampledStateDataset(dataset, cache, profile)
