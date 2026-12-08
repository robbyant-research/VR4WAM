# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Caches for single-space interfaces.

Two kinds of caches live here:

* raw teacher features (``RawFeatureCacheWriter`` / ``RawFeatureDataset``), read to fit a PCA or
  train an S-VAE, optionally with the action chunk of every window (``RawActionCacheWriter``);
* projected states (``ProjectedStateCacheWriter`` / ``ProjectedStateCache``): the 32-D state of
  every training window, indexed by dataset row, read in place of running the teacher.

Every cache directory holds ``meta.json`` (what was cached: profile, dataset, sizes) and
``COMPLETE.json`` (the shards), written last. Readers check that the cache describes the same
profile, dataset and sizes as the run that reads it, and that every shard has its recorded shape.
"""

from __future__ import annotations

import json
import os
import uuid
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from vr4wam.checkpoint_io import resolve_artifact_path
from vr4wam.models.wan22.state_projection import FrozenPCAProjection
from vr4wam.research.representation.semantic_vae import FrozenSemanticVAEEncoder
from vr4wam.research.single_space_profiles import (
    SingleSpaceProfile,
    check_recorded_profile,
    get_single_space_profile,
    profile_contract,
)
from vr4wam.utils.video_latent_cache import (
    CACHE_INDEX_KEY,
    build_dataset_index_contract,
)

RAW_FORMAT = "fastwam_single_space_raw_feature_cache_v1"
RAW_ACTION_FORMAT = "fastwam_single_space_raw_action_sidecar_v1"
PROJECTED_FORMAT = "fastwam_single_space_projected_state_cache_v1"
# Completion format of a cache with NaN placeholder rows. Readers that predate
# placeholders reject it instead of serving those rows.
PROJECTED_PLACEHOLDER_FORMAT = (
    "fastwam_single_space_projected_state_cache_v1_decode_placeholders"
)
DECODE_FAILURE_POLICY_FORMAT = "fastwam_single_space_decode_failure_placeholder_v1"
PROJECTED_STATE_KEY = "single_space_projected_state"
META_FILENAME = "meta.json"
COMPLETE_FILENAME = "COMPLETE.json"
RAW_DTYPE = torch.float16
PROJECTED_DTYPE = torch.bfloat16
SingleSpaceProjection = FrozenSemanticVAEEncoder | FrozenPCAProjection

# Fields of meta.json that a reader compares with the run that reads the cache.
_RAW_CHECKED_FIELDS = (
    "format",
    "train_windows",
    "validation_windows",
    "rows_per_window",
    "dataset_seed",
    "val_fraction",
    "storage_dtype",
    "datasets",
    "action_sidecar",
)
_PROJECTED_CHECKED_FIELDS = (
    "format",
    "dataset",
    "latent_dim",
    "target_grid",
    "projection_kind",
    "storage_dtype",
)


def single_space_projection_kind(projection: SingleSpaceProjection) -> str:
    if isinstance(projection, FrozenSemanticVAEEncoder):
        return "semantic_vae"
    if isinstance(projection, FrozenPCAProjection):
        return "pca"
    raise TypeError(
        "Single-space projection must be FrozenSemanticVAEEncoder or "
        f"FrozenPCAProjection, got {type(projection).__name__}."
    )


def load_single_space_projection(
    artifact: str | os.PathLike,
    *,
    mode: str,
) -> SingleSpaceProjection:
    mode = str(mode).strip().lower()
    if mode == "semantic_vae":
        return FrozenSemanticVAEEncoder.from_artifact(artifact)
    if mode == "pca":
        # A config naming encoder.pt also finds the released encoder.safetensors.
        return FrozenPCAProjection.from_artifact(resolve_artifact_path(artifact) or artifact)
    raise ValueError("Single-space projection mode must be semantic_vae or pca.")


def check_projection_artifact(
    projection: SingleSpaceProjection,
    *,
    profile: SingleSpaceProfile,
) -> dict[str, Any]:
    """Check that a fitted PCA/S-VAE file belongs to ``profile``; return its metadata.

    The file must take the profile's feature width, and, when recorded in the file, its
    profile and projection kind must match.
    """

    projection_kind = single_space_projection_kind(projection)
    metadata = projection.artifact_metadata
    recorded = metadata.get("profile_contract")
    if recorded is not None:
        check_recorded_profile(recorded, profile, what="Projection artifact")
    declared_kind = str(metadata.get("projection_kind", projection_kind)).lower()
    if declared_kind != projection_kind:
        raise ValueError(
            "Projection artifact kind mismatch: "
            f"file={declared_kind!r}, loaded as {projection_kind!r}."
        )
    if int(projection.input_dim) != int(profile.input_dim):
        raise ValueError(
            f"Projection artifact takes {projection.input_dim}-D features, "
            f"profile {profile.name!r} has {profile.input_dim}-D features."
        )
    return metadata


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _plain_json(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _check_description(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    fields: Sequence[str],
    what: str,
) -> None:
    """Compare the profile name and width and the listed fields of two cache descriptions."""

    actual_profile = actual.get("profile")
    expected_profile = expected["profile"]
    for key in ("name", "input_dim"):
        if not isinstance(actual_profile, Mapping) or (
            actual_profile.get(key) != expected_profile.get(key)
        ):
            raise ValueError(
                f"{what} profile {key} differs from this run: "
                f"cache={None if not isinstance(actual_profile, Mapping) else actual_profile.get(key)!r}, "
                f"expected={expected_profile.get(key)!r}."
            )
    for field in fields:
        if _plain_json(actual.get(field)) != _plain_json(expected.get(field)):
            raise ValueError(
                f"{what} {field} differs from this run: "
                f"cache={actual.get(field)!r}, expected={expected.get(field)!r}."
            )


def raw_cache_description(
    *,
    profile: SingleSpaceProfile,
    train_windows: int,
    validation_windows: int,
    dataset_seed: int,
    val_fraction: float,
    dataset_contracts: Mapping[str, Mapping[str, Any]],
    action_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """meta.json of a raw feature cache: three state rows per window and camera."""

    description = {
        "format": RAW_FORMAT,
        "profile": profile_contract(profile),
        "train_windows": int(train_windows),
        "validation_windows": int(validation_windows),
        "rows_per_window": 3 * profile.num_views,
        "dataset_seed": int(dataset_seed),
        "val_fraction": float(val_fraction),
        "storage_dtype": str(RAW_DTYPE),
        "datasets": {
            str(split): dict(contract)
            for split, contract in sorted(dataset_contracts.items())
        },
    }
    if action_contract is not None:
        contract = dict(action_contract)
        if contract.get("format") != RAW_ACTION_FORMAT:
            raise ValueError("Raw action sidecar has an unsupported format.")
        if (
            int(contract.get("horizon", 0)) <= 0
            or int(contract.get("action_dim", 0)) <= 0
        ):
            raise ValueError("Raw action sidecar horizon/action_dim must be positive.")
        state_slots = int(contract.get("state_slots", 0))
        actions_per_transition = int(contract.get("actions_per_transition", 0))
        if state_slots != 3:
            raise ValueError("Raw action sidecar requires exactly three state slots.")
        if actions_per_transition * (state_slots - 1) != int(contract["horizon"]):
            raise ValueError(
                "Raw action sidecar does not align actions with its state transitions."
            )
        description["action_sidecar"] = contract
    return _plain_json(description)


def projected_cache_description(
    *,
    profile: SingleSpaceProfile,
    dataset_contract: Mapping[str, Any],
    latent_dim: int,
    target_grid: tuple[int, int, int] = (3, 7, 14),
    projection_kind: str = "semantic_vae",
    encoder_artifact: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """meta.json of a projected-state cache: one state canvas per dataset row."""

    projection_kind = str(projection_kind).strip().lower()
    if projection_kind not in {"semantic_vae", "pca"}:
        raise ValueError("projection_kind must be semantic_vae or pca.")
    pca = projection_kind == "pca"
    description = {
        "format": PROJECTED_FORMAT,
        "profile": profile_contract(profile),
        "dataset": dict(dataset_contract),
        "projection_kind": projection_kind,
        "encoder_compute_dtype": str(torch.float32 if pca else torch.bfloat16),
        "posterior_readout": "deterministic" if pca else "mean",
        "normalization": "per_channel_training_distribution_zscore",
        "spatial_resample": (
            "adaptive_avg_per_view_after_pca" if pca else "adaptive_avg_per_view_after_svae"
        ),
        "target_grid": [int(value) for value in target_grid],
        "latent_dim": int(latent_dim),
        "storage_dtype": str(PROJECTED_DTYPE),
    }
    if encoder_artifact is not None:
        # The file name only, for the reader's information.
        description["encoder_artifact_name"] = Path(encoder_artifact).name
    return _plain_json(description)


def check_projected_cache_description(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    _check_description(
        actual, expected, fields=_PROJECTED_CHECKED_FIELDS, what="Projected state cache"
    )


def single_space_dataset_contract(data_cfg: Any, dataset: Any) -> dict[str, Any]:
    """Dataset description shared by the projected-cache builder and reader.

    Configs with explicit ``dataset_dirs`` use the generic description. RoboTwin C2R
    resolves its roots from its clean manifest, so its config holds null; record the
    resolved roots and the video decoder instead.
    """

    plain = (
        OmegaConf.to_container(data_cfg, resolve=True)
        if OmegaConf.is_config(data_cfg)
        else dict(data_cfg)
    )
    protocol = getattr(dataset, "c2r_protocol", None)
    if plain.get("dataset_dirs") is not None or not isinstance(protocol, Mapping):
        return build_dataset_index_contract(data_cfg, dataset)
    roots = [str(entry["path"]) for entry in protocol.get("datasets", [])]
    source = getattr(dataset, "lerobot_dataset", None)
    loaded = getattr(source, "dataset_dirs", None)
    if not roots or loaded is None or [str(root) for root in loaded] != roots:
        raise ValueError(
            "The C2R dataset description requires the dataset's manifest roots."
        )
    # The decoder defines both the cached pixels and which windows fail.
    backend = getattr(source, "video_backend", None)
    if not isinstance(backend, str) or not backend:
        raise ValueError("The C2R dataset description requires an explicit video backend.")
    plain["dataset_dirs"] = roots
    contract = build_dataset_index_contract(plain, dataset)
    contract["c2r_protocol"] = str(protocol.get("protocol"))
    contract["video_backend"] = backend
    return contract


class RawActionCacheWriter:
    """Write one normalized action chunk for each cached feature window."""

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        description: Mapping[str, Any],
        split: str,
        rank: int,
    ) -> None:
        self.root = Path(root)
        self.description = dict(description)
        self.split = str(split)
        self.rank = int(rank)
        self.contract = self.description.get("action_sidecar")
        if not isinstance(self.contract, Mapping):
            raise ValueError("Raw action writer requires an action-sidecar contract.")
        if self.contract.get("format") != RAW_ACTION_FORMAT:
            raise ValueError("Raw action writer received the wrong sidecar format.")
        if self.split not in {"train", "validation"}:
            raise ValueError("Raw action split must be train or validation.")
        self.horizon = int(self.contract["horizon"])
        self.action_dim = int(self.contract["action_dim"])
        self._dataset_indices: list[int] = []
        self._actions: list[torch.Tensor] = []
        self._action_is_pad: list[torch.Tensor] = []
        self._action_dim_is_pad: list[torch.Tensor] = []

    def add(
        self,
        *,
        dataset_index: int,
        action: torch.Tensor,
        action_is_pad: torch.Tensor,
        action_dim_is_pad: torch.Tensor,
    ) -> None:
        action = torch.as_tensor(action).detach().cpu()
        action_is_pad = torch.as_tensor(action_is_pad, dtype=torch.bool).detach().cpu()
        action_dim_is_pad = (
            torch.as_tensor(action_dim_is_pad, dtype=torch.bool).detach().cpu()
        )
        if tuple(action.shape) != (self.horizon, self.action_dim):
            raise ValueError(
                f"Raw action shape {tuple(action.shape)} != "
                f"({self.horizon}, {self.action_dim})."
            )
        if tuple(action_is_pad.shape) != (self.horizon,):
            raise ValueError("Raw action padding mask has the wrong shape.")
        if tuple(action_dim_is_pad.shape) != (self.action_dim,):
            raise ValueError("Raw action-dimension mask has the wrong shape.")
        self._dataset_indices.append(int(dataset_index))
        self._actions.append(action.float().contiguous())
        self._action_is_pad.append(action_is_pad.contiguous())
        self._action_dim_is_pad.append(action_dim_is_pad.contiguous())

    def close(self) -> dict[str, Any]:
        if not self._actions:
            raise RuntimeError("Raw action sidecar cannot be empty.")
        payload = {
            "format": RAW_ACTION_FORMAT,
            "split": self.split,
            "rank": self.rank,
            "dataset_indices": torch.tensor(self._dataset_indices, dtype=torch.int64),
            "actions": torch.stack(self._actions, dim=0),
            "action_is_pad": torch.stack(self._action_is_pad, dim=0),
            "action_dim_is_pad": torch.stack(self._action_dim_is_pad, dim=0),
        }
        name = f"actions_r{self.rank:03d}.pt"
        path = self.root / self.split / name
        _atomic_torch_save(path, payload)
        return {
            "path": f"{self.split}/{name}",
            "rank": self.rank,
            "windows": len(self._actions),
            "action_shape": [self.horizon, self.action_dim],
            "action_dtype": str(payload["actions"].dtype),
            "bytes": path.stat().st_size,
        }


class RawFeatureCacheWriter:
    """Write bounded raw teacher rows in mmap-friendly tensor shards."""

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        description: Mapping[str, Any],
        split: str,
        rank: int,
        rows_per_shard: int = 48,
    ) -> None:
        self.root = Path(root)
        self.description = dict(description)
        self.split = str(split)
        self.rank = int(rank)
        self.rows_per_shard = int(rows_per_shard)
        if self.description.get("format") != RAW_FORMAT:
            raise ValueError("Raw feature writer received the wrong cache description.")
        if self.split not in {"train", "validation"}:
            raise ValueError("Raw feature split must be train or validation.")
        if self.rows_per_shard <= 0:
            raise ValueError("rows_per_shard must be positive.")
        self.output_dir = self.root / self.split
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._rows: list[torch.Tensor] = []
        self._shards: list[dict[str, Any]] = []
        self._sequence = 0

    def add(self, rows: torch.Tensor) -> None:
        if rows.ndim != 3:
            raise ValueError(
                f"Raw feature rows must be [M,N,D], got {tuple(rows.shape)}."
            )
        for row in rows.detach().to(device="cpu", dtype=RAW_DTYPE):
            self._rows.append(row.contiguous())
            if len(self._rows) >= self.rows_per_shard:
                self.flush()

    def flush(self) -> None:
        if not self._rows:
            return
        values = torch.stack(self._rows, dim=0).contiguous()
        name = f"shard_r{self.rank:03d}_{self._sequence:05d}.pt"
        path = self.output_dir / name
        torch.save(values, path)
        self._shards.append(
            {
                "path": f"{self.split}/{name}",
                "rows": int(values.shape[0]),
                "shape": list(values.shape[1:]),
                "dtype": str(values.dtype),
                "bytes": path.stat().st_size,
            }
        )
        self._rows.clear()
        self._sequence += 1

    def close(self, *, action_shard: Mapping[str, Any] | None = None) -> Path:
        self.flush()
        expects_actions = isinstance(self.description.get("action_sidecar"), Mapping)
        if expects_actions != (action_shard is not None):
            raise ValueError(
                "Raw feature/action sidecar completion does not match the description."
            )
        done = self.root / f"done_{self.split}_r{self.rank:03d}.json"
        payload: dict[str, Any] = {
            "format": RAW_FORMAT,
            "description": self.description,
            "split": self.split,
            "rank": self.rank,
            "shards": self._shards,
            "rows": sum(int(shard["rows"]) for shard in self._shards),
        }
        if action_shard is not None:
            payload["action_shard"] = dict(action_shard)
        _atomic_json(done, payload)
        return done


def finalize_raw_feature_cache(
    root: str | os.PathLike,
    *,
    description: Mapping[str, Any],
    world_size: int,
) -> Path:
    """Merge the per-rank completion files into meta.json and COMPLETE.json."""

    root = Path(root)
    description = _plain_json(dict(description))
    split_payloads: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation"):
        payloads = []
        for rank in range(int(world_size)):
            path = root / f"done_{split}_r{rank:03d}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing raw-cache completion file: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("description") != description:
                raise ValueError(f"{path} was written for another cache description.")
            payloads.append(payload)
        split_payloads[split] = payloads
    expected_rows = {
        "train": int(description["train_windows"]) * int(description["rows_per_window"]),
        "validation": int(description["validation_windows"])
        * int(description["rows_per_window"]),
    }
    splits: dict[str, Any] = {}
    for split, payloads in split_payloads.items():
        shards = [shard for payload in payloads for shard in payload["shards"]]
        rows = sum(int(shard["rows"]) for shard in shards)
        if rows != expected_rows[split]:
            raise ValueError(
                f"Raw-cache {split} rows {rows} != expected {expected_rows[split]}."
            )
        split_entry: dict[str, Any] = {"rows": rows, "shards": shards}
        if isinstance(description.get("action_sidecar"), Mapping):
            action_shards = []
            for payload in payloads:
                action_shard = payload.get("action_shard")
                if not isinstance(action_shard, Mapping):
                    raise ValueError(
                        f"Raw-cache {split} rank {payload.get('rank')} has no "
                        "action sidecar."
                    )
                if int(action_shard.get("windows", -1)) * int(
                    description["rows_per_window"]
                ) != int(payload["rows"]):
                    raise ValueError(
                        f"Raw-cache {split} feature/action window counts disagree."
                    )
                action_shards.append(dict(action_shard))
            expected_windows = int(description[f"{split}_windows"])
            if (
                sum(int(shard["windows"]) for shard in action_shards)
                != expected_windows
            ):
                raise ValueError(
                    f"Raw-cache {split} action windows do not match {expected_windows}."
                )
            split_entry["action_shards"] = action_shards
        elif any(payload.get("action_shard") is not None for payload in payloads):
            raise ValueError(
                "Unexpected raw action sidecar in a cache described without actions."
            )
        splits[split] = split_entry
    _atomic_json(root / META_FILENAME, description)
    complete = root / COMPLETE_FILENAME
    _atomic_json(complete, {"format": RAW_FORMAT, "splits": splits})
    validate_raw_feature_cache(root, expected=description)
    return complete


def _check_cache_file(root: Path, shard: Mapping[str, Any]) -> None:
    path = root / str(shard["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Cache shard is missing: {path}")
    if path.stat().st_size != int(shard["bytes"]):
        raise ValueError(f"Cache shard size differs from its record: {path}")


def _check_action_cache_file(
    root: Path,
    shard: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
    split: str,
) -> None:
    _check_cache_file(root, shard)
    payload = torch.load(
        root / str(shard["path"]),
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(payload, Mapping) or payload.get("format") != RAW_ACTION_FORMAT:
        raise ValueError(f"Unsupported raw action sidecar: {shard['path']}")
    windows = int(shard["windows"])
    horizon = int(contract["horizon"])
    action_dim = int(contract["action_dim"])
    expected = {
        "dataset_indices": (torch.int64, (windows,)),
        "actions": (torch.float32, (windows, horizon, action_dim)),
        "action_is_pad": (torch.bool, (windows, horizon)),
        "action_dim_is_pad": (torch.bool, (windows, action_dim)),
    }
    for name, (dtype, shape) in expected.items():
        value = payload.get(name)
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Raw action sidecar {shard['path']} has no {name} tensor.")
        if value.dtype is not dtype or tuple(value.shape) != shape:
            raise ValueError(
                f"Raw action sidecar {name} is {value.dtype}/{tuple(value.shape)}, "
                f"expected {dtype}/{shape}."
            )
    if payload.get("split") != str(split):
        raise ValueError(f"Raw action sidecar split mismatch: {shard['path']}")
    if int(payload.get("rank", -1)) != int(shard.get("rank", -2)):
        raise ValueError(f"Raw action sidecar rank mismatch: {shard['path']}")


def validate_raw_feature_cache(
    root: str | os.PathLike,
    *,
    expected: Mapping[str, Any] | None = None,
    check_action_files: bool = False,
) -> dict[str, Any]:
    """Check a finished raw cache (and, if given, that it matches ``expected``); return COMPLETE.json."""

    root = Path(root)
    meta = json.loads((root / META_FILENAME).read_text(encoding="utf-8"))
    complete = json.loads((root / COMPLETE_FILENAME).read_text(encoding="utf-8"))
    if meta.get("format") != RAW_FORMAT or complete.get("format") != RAW_FORMAT:
        raise ValueError(f"Unsupported raw feature cache format in {root}.")
    if expected is not None:
        _check_description(
            meta, expected, fields=_RAW_CHECKED_FIELDS, what="Raw feature cache"
        )
    expected_rows = {
        "train": int(meta["train_windows"]) * int(meta["rows_per_window"]),
        "validation": int(meta["validation_windows"]) * int(meta["rows_per_window"]),
    }
    action_contract = meta.get("action_sidecar")
    for split, row_count in expected_rows.items():
        split_meta = complete.get("splits", {}).get(split)
        if (
            not isinstance(split_meta, dict)
            or int(split_meta.get("rows", -1)) != row_count
        ):
            raise ValueError(f"Raw feature cache {split} row count mismatch.")
        shards = split_meta.get("shards")
        if not isinstance(shards, list):
            raise TypeError(f"Raw feature cache {split} shards must be a list.")
        if sum(int(shard["rows"]) for shard in shards) != row_count:
            raise ValueError(f"Raw feature cache {split} shard rows mismatch.")
        for shard in shards:
            _check_cache_file(root, shard)
        if isinstance(action_contract, Mapping):
            action_shards = split_meta.get("action_shards")
            if not isinstance(action_shards, list):
                raise TypeError(
                    f"Raw feature cache {split} action_shards must be a list."
                )
            expected_windows = int(meta[f"{split}_windows"])
            if (
                sum(int(shard["windows"]) for shard in action_shards)
                != expected_windows
            ):
                raise ValueError(f"Raw feature cache {split} action windows mismatch.")
            for shard in action_shards:
                if check_action_files:
                    _check_action_cache_file(
                        root, shard, contract=action_contract, split=split
                    )
                else:
                    _check_cache_file(root, shard)
        elif split_meta.get("action_shards") is not None:
            raise ValueError("Unexpected action sidecars in a visual-only raw cache.")
    return complete


class RawFeatureDataset(Dataset):
    """Lazy mmap reader over a finished raw teacher feature cache."""

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        split: str,
        expected_profile: str | None = None,
        max_open_shards: int = 2,
    ) -> None:
        self.root = Path(root)
        self.split = str(split)
        if self.split not in {"train", "validation"}:
            raise ValueError("Raw feature split must be train or validation.")
        self.meta = json.loads((self.root / META_FILENAME).read_text(encoding="utf-8"))
        complete = validate_raw_feature_cache(self.root)
        if expected_profile is not None and self.meta["profile"]["name"] != str(
            expected_profile
        ):
            raise ValueError(
                f"Raw cache profile {self.meta['profile']['name']!r} != "
                f"{expected_profile!r}."
            )
        split_meta = complete["splits"][self.split]
        self.shards = list(split_meta["shards"])
        self._ends: list[int] = []
        total = 0
        for shard in self.shards:
            total += int(shard["rows"])
            self._ends.append(total)
        self.num_rows = total
        self.max_open_shards = int(max_open_shards)
        if self.max_open_shards <= 0:
            raise ValueError("max_open_shards must be positive.")
        self._open: OrderedDict[int, torch.Tensor] = OrderedDict()

    def __len__(self) -> int:
        return self.num_rows

    def _load_shard(self, shard_index: int) -> torch.Tensor:
        values = self._open.pop(shard_index, None)
        if values is None:
            shard = self.shards[shard_index]
            values = torch.load(
                self.root / shard["path"],
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            expected = (int(shard["rows"]), *[int(x) for x in shard["shape"]])
            if values.dtype is not RAW_DTYPE or tuple(values.shape) != expected:
                raise ValueError(
                    f"Raw shard {shard['path']} has {values.dtype}/{tuple(values.shape)}, "
                    f"expected {RAW_DTYPE}/{expected}."
                )
        self._open[shard_index] = values
        while len(self._open) > self.max_open_shards:
            self._open.popitem(last=False)
        return values

    def __getitem__(self, index: int) -> torch.Tensor:
        index = int(index)
        if index < 0:
            index += self.num_rows
        if index < 0 or index >= self.num_rows:
            raise IndexError(index)
        shard_index = bisect_right(self._ends, index)
        start = 0 if shard_index == 0 else self._ends[shard_index - 1]
        return self._load_shard(shard_index)[index - start]


class RawActionWindowDataset(Dataset):
    """Lazy reader over action chunks aligned one-to-one with raw-cache windows."""

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        split: str,
        max_open_shards: int = 2,
    ) -> None:
        self.root = Path(root)
        self.split = str(split)
        self.meta = json.loads((self.root / META_FILENAME).read_text(encoding="utf-8"))
        self.contract = self.meta.get("action_sidecar")
        if not isinstance(self.contract, Mapping):
            raise ValueError("Raw cache does not contain an action sidecar.")
        complete = validate_raw_feature_cache(self.root, check_action_files=True)
        split_meta = complete.get("splits", {}).get(self.split)
        if not isinstance(split_meta, Mapping):
            raise ValueError(f"Unknown raw action split {self.split!r}.")
        self.shards = list(split_meta["action_shards"])
        self._ends: list[int] = []
        total = 0
        for shard in self.shards:
            total += int(shard["windows"])
            self._ends.append(total)
        self.num_windows = total
        self.horizon = int(self.contract["horizon"])
        self.action_dim = int(self.contract["action_dim"])
        self.max_open_shards = int(max_open_shards)
        if self.max_open_shards <= 0:
            raise ValueError("max_open_shards must be positive.")
        self._open: OrderedDict[int, Mapping[str, Any]] = OrderedDict()

    def __len__(self) -> int:
        return self.num_windows

    def _load_shard(self, shard_index: int) -> Mapping[str, Any]:
        payload = self._open.pop(shard_index, None)
        if payload is None:
            payload = torch.load(
                self.root / str(self.shards[shard_index]["path"]),
                map_location="cpu",
                weights_only=True,
            )
            if not isinstance(payload, Mapping):
                raise TypeError("Raw action shard payload must be a mapping.")
        self._open[shard_index] = payload
        while len(self._open) > self.max_open_shards:
            self._open.popitem(last=False)
        return payload

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        index = int(index)
        if index < 0:
            index += self.num_windows
        if index < 0 or index >= self.num_windows:
            raise IndexError(index)
        shard_index = bisect_right(self._ends, index)
        start = 0 if shard_index == 0 else self._ends[shard_index - 1]
        local_index = index - start
        payload = self._load_shard(shard_index)
        return {
            "dataset_index": payload["dataset_indices"][local_index],
            "action": payload["actions"][local_index],
            "action_is_pad": payload["action_is_pad"][local_index],
            "action_dim_is_pad": payload["action_dim_is_pad"][local_index],
        }


class RawFeatureIDMDataset(Dataset):
    """Preserve row-wise visual sampling and attach IDM only to each window anchor."""

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        split: str,
        expected_profile: str | None = None,
        max_open_shards: int = 2,
    ) -> None:
        self.features = RawFeatureDataset(
            root,
            split=split,
            expected_profile=expected_profile,
            max_open_shards=max_open_shards,
        )
        self.actions = RawActionWindowDataset(
            root,
            split=split,
            max_open_shards=max_open_shards,
        )
        self.meta = self.features.meta
        self.rows_per_window = int(self.meta["rows_per_window"])
        if len(self.features) != len(self.actions) * self.rows_per_window:
            raise ValueError("Raw feature rows and action windows are not aligned.")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = int(index)
        if index < 0:
            index += len(self)
        tokens = self.features[index]
        is_anchor = index % self.rows_per_window == 0
        result: dict[str, Any] = {
            "tokens": tokens,
            "row_index": index,
            "rows_per_window": self.rows_per_window,
            "action_horizon": self.actions.horizon,
            "action_dim": self.actions.action_dim,
            "window_tokens": None,
            "action": None,
            "action_is_pad": None,
            "action_dim_is_pad": None,
        }
        if is_anchor:
            result["window_tokens"] = torch.stack(
                [
                    self.features[index + offset]
                    for offset in range(self.rows_per_window)
                ],
                dim=0,
            )
            action = self.actions[index // self.rows_per_window]
            result.update(action)
        return result


def collate_raw_feature_idm(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, torch.Tensor]:
    """Collate sparse anchor windows without materializing dummy feature grids."""
    if not records:
        raise ValueError("Cannot collate an empty raw-feature batch.")
    tokens = torch.stack([record["tokens"] for record in records], dim=0)
    rows_per_window = int(records[0]["rows_per_window"])
    action_horizon = int(records[0]["action_horizon"])
    action_dim = int(records[0]["action_dim"])
    for record in records[1:]:
        if (
            int(record["rows_per_window"]) != rows_per_window
            or int(record["action_horizon"]) != action_horizon
            or int(record["action_dim"]) != action_dim
        ):
            raise ValueError("Raw-feature IDM batch mixes incompatible caches.")
    anchors = [record for record in records if record["window_tokens"] is not None]
    if anchors:
        window_tokens = torch.stack(
            [record["window_tokens"] for record in anchors], dim=0
        )
        actions = torch.stack([record["action"] for record in anchors], dim=0)
        action_is_pad = torch.stack(
            [record["action_is_pad"] for record in anchors], dim=0
        )
        action_dim_is_pad = torch.stack(
            [record["action_dim_is_pad"] for record in anchors], dim=0
        )
    else:
        window_tokens = tokens.new_empty(
            (0, rows_per_window, int(tokens.shape[1]), int(tokens.shape[2]))
        )
        actions = torch.empty((0, action_horizon, action_dim), dtype=torch.float32)
        action_is_pad = torch.empty((0, action_horizon), dtype=torch.bool)
        action_dim_is_pad = torch.empty((0, action_dim), dtype=torch.bool)
    return {
        "tokens": tokens,
        "row_indices": torch.tensor(
            [int(record["row_index"]) for record in records], dtype=torch.int64
        ),
        "window_tokens": window_tokens,
        "action": actions,
        "action_is_pad": action_is_pad,
        "action_dim_is_pad": action_dim_is_pad,
        "rows_per_window": torch.tensor(rows_per_window, dtype=torch.int64),
    }


class ProjectedStatePlaceholderError(RuntimeError):
    """A cache lookup reached a decode-failure placeholder row."""


def decode_failure_policy_contract(
    allowed_videos: Sequence[str],
    max_invalid_windows: int,
) -> dict[str, Any]:
    """Opt-in policy for placeholder rows of undecodable windows.

    Videos are named ``<dataset root name>/<video path inside that root>``.
    """

    if isinstance(allowed_videos, (str, bytes)):
        raise TypeError("allowed_videos must be a sequence of video keys.")
    videos = sorted({str(video) for video in allowed_videos})
    if not videos:
        raise ValueError("Decode-failure policy requires a non-empty video allowlist.")
    for video in videos:
        path = PurePosixPath(video)
        if path.is_absolute() or len(path.parts) < 2 or ".." in path.parts:
            raise ValueError(f"Invalid allowlisted video key: {video!r}.")
    if (
        not isinstance(max_invalid_windows, int)
        or isinstance(max_invalid_windows, bool)
        or max_invalid_windows <= 0
    ):
        raise ValueError("max_invalid_windows must be a positive integer.")
    return {
        "format": DECODE_FAILURE_POLICY_FORMAT,
        "allowed_videos": videos,
        "max_invalid_windows": int(max_invalid_windows),
    }


def _canonical_decode_failure_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(policy, Mapping):
        raise TypeError("Decode-failure policy must be a mapping.")
    canonical = decode_failure_policy_contract(
        policy.get("allowed_videos", ()), policy.get("max_invalid_windows")
    )
    if canonical != dict(policy):
        raise ValueError("Decode-failure policy is not in its canonical form.")
    return canonical


def _placeholder_record(
    index: int,
    videos: Sequence[str],
    error: str,
    *,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(videos, (str, bytes)):
        raise TypeError("Placeholder videos must be a sequence of video keys.")
    names = sorted({str(video) for video in videos})
    outside = sorted(set(names) - set(policy["allowed_videos"]))
    if not names or outside:
        raise ValueError(
            f"Window {int(index)} failed to decode outside the allowlist: "
            f"{outside or 'no failing video identified'}."
        )
    error = str(error).strip()
    if not error:
        raise ValueError("Placeholder rows must record their decode error.")
    return {"index": int(index), "videos": names, "error": error[:300]}


def _validate_invalid_rows(invalid_rows: Any, *, dataset_size: int) -> list[int]:
    """Check the placeholder block of a completion marker; return its indices."""

    if not isinstance(invalid_rows, Mapping):
        raise TypeError("Projected placeholder metadata must be a mapping.")
    if invalid_rows.get("placeholder") != "nan":
        raise ValueError("Projected placeholder rows must be NaN-filled.")
    policy = _canonical_decode_failure_policy(invalid_rows.get("policy"))
    indices = invalid_rows.get("indices")
    records = invalid_rows.get("records")
    if not isinstance(indices, list) or not isinstance(records, list) or not indices:
        raise ValueError("Projected placeholder indices/records are malformed.")
    if any(type(index) is not int for index in indices) or indices != sorted(
        set(indices)
    ):
        raise ValueError("Projected placeholder indices must be sorted and unique.")
    if indices[0] < 0 or indices[-1] >= int(dataset_size):
        raise ValueError("Projected placeholder index lies outside the dataset.")
    if len(indices) > int(policy["max_invalid_windows"]):
        raise ValueError(
            f"{len(indices)} placeholder rows exceed max_invalid_windows="
            f"{policy['max_invalid_windows']}."
        )
    if len(records) != len(indices):
        raise ValueError("Projected placeholder records do not match their indices.")
    for index, record in zip(indices, records):
        if not isinstance(record, Mapping):
            raise TypeError("Projected placeholder records must be mappings.")
        canonical = _placeholder_record(
            record.get("index", -1),
            record.get("videos", ()),
            record.get("error", ""),
            policy=policy,
        )
        if dict(record) != canonical or canonical["index"] != index:
            raise ValueError(f"Projected placeholder record for row {index} is invalid.")
    return indices


def _verify_placeholder_rows(
    root: Path, shards: Sequence[Mapping[str, Any]], indices: Sequence[int]
) -> None:
    starts = [int(shard["start"]) for shard in shards]
    by_shard: dict[int, list[int]] = {}
    for index in indices:
        by_shard.setdefault(bisect_right(starts, int(index)) - 1, []).append(int(index))
    for position, values in by_shard.items():
        shard = shards[position]
        states = torch.load(
            root / str(shard["path"]), map_location="cpu", mmap=True, weights_only=True
        )
        rows = states[torch.as_tensor(values) - int(shard["start"])]
        if not bool(torch.isnan(rows).all()):
            raise ValueError("Projected placeholder rows must be entirely NaN.")


class ProjectedStateCacheWriter:
    """Write a dataset-indexed cache of frozen PCA/S-VAE state canvases."""

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        description: Mapping[str, Any],
        rank: int,
        decode_failure_policy: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.description = _plain_json(dict(description))
        self.rank = int(rank)
        # Off by default: without a policy, placeholder rows are refused.
        self.decode_failure_policy = (
            None
            if decode_failure_policy is None
            else _canonical_decode_failure_policy(decode_failure_policy)
        )
        self._indices: list[int] = []
        self._states: list[torch.Tensor] = []
        self._invalid: list[dict[str, Any]] = []

    def add(self, indices: Sequence[int], states: torch.Tensor) -> None:
        if states.ndim != 5:
            raise ValueError(
                f"Projected states must be [B,F,H,W,D], got {tuple(states.shape)}."
            )
        if len(indices) != int(states.shape[0]):
            raise ValueError("Projected state index/batch mismatch.")
        if not bool(torch.isfinite(states).all()):
            raise ValueError(
                "Projected states must be finite; NaN marks placeholder rows."
            )
        self._indices.extend(int(index) for index in indices)
        self._states.extend(
            state.contiguous()
            for state in states.detach().to(device="cpu", dtype=PROJECTED_DTYPE)
        )

    def add_placeholder(
        self,
        index: int,
        *,
        shape: Sequence[int],
        videos: Sequence[str],
        error: str,
    ) -> None:
        """Keep a NaN row for a window whose own video cannot be decoded."""

        policy = self.decode_failure_policy
        if policy is None:
            raise RuntimeError(
                "Placeholder rows require an explicit decode-failure policy."
            )
        record = _placeholder_record(index, videos, error, policy=policy)
        if len(self._invalid) >= int(policy["max_invalid_windows"]):
            raise RuntimeError(
                f"More than {policy['max_invalid_windows']} windows failed to decode."
            )
        self._indices.append(record["index"])
        self._states.append(
            torch.full(
                tuple(int(value) for value in shape),
                float("nan"),
                dtype=PROJECTED_DTYPE,
            )
        )
        self._invalid.append(record)

    def close(self) -> Path:
        if not self._indices:
            raise RuntimeError("Projected cache rank produced no rows.")
        order = sorted(range(len(self._indices)), key=self._indices.__getitem__)
        indices = [self._indices[position] for position in order]
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(
                "Projected cache rank indices must form one contiguous range."
            )
        states = torch.stack([self._states[position] for position in order], dim=0)
        path = self.root / f"shard_r{self.rank:03d}.pt"
        torch.save(states, path)
        done = self.root / f"done_r{self.rank:03d}.json"
        payload: dict[str, Any] = {
            "format": PROJECTED_FORMAT,
            "description": self.description,
            "rank": self.rank,
            "path": path.name,
            "start": indices[0],
            "end": indices[-1] + 1,
            "shape": list(states.shape[1:]),
            "dtype": str(states.dtype),
            "bytes": path.stat().st_size,
        }
        if self.decode_failure_policy is not None:
            payload["decode_failure_policy"] = self.decode_failure_policy
            payload["invalid_records"] = sorted(
                self._invalid, key=lambda record: record["index"]
            )
        _atomic_json(done, payload)
        return done


def finalize_projected_state_cache(
    root: str | os.PathLike,
    *,
    description: Mapping[str, Any],
    world_size: int,
    dataset_size: int,
    decode_failure_policy: Mapping[str, Any] | None = None,
) -> Path:
    """Merge the per-rank completion files into meta.json and COMPLETE.json."""

    root = Path(root)
    description = _plain_json(dict(description))
    policy = (
        None
        if decode_failure_policy is None
        else _canonical_decode_failure_policy(decode_failure_policy)
    )
    shards = []
    records: list[dict[str, Any]] = []
    for rank in range(int(world_size)):
        done = root / f"done_r{rank:03d}.json"
        if not done.is_file():
            raise FileNotFoundError(f"Missing projected-cache completion file: {done}")
        payload = json.loads(done.read_text(encoding="utf-8"))
        if payload.pop("description", None) != description:
            raise ValueError(f"{done} was written for another cache description.")
        rank_records = payload.pop("invalid_records", None)
        rank_policy = payload.pop("decode_failure_policy", None)
        if policy is None:
            if rank_records is not None or rank_policy is not None:
                raise ValueError(
                    f"{done} holds placeholder rows, but no decode-failure policy "
                    "was declared."
                )
        else:
            if rank_policy != policy or not isinstance(rank_records, list):
                raise ValueError(f"{done} was written under another decode policy.")
            for record in rank_records:
                if not int(payload["start"]) <= int(record["index"]) < int(
                    payload["end"]
                ):
                    raise ValueError(f"A placeholder in {done} lies outside its shard.")
            records.extend(rank_records)
        shards.append(payload)
    shards.sort(key=lambda value: int(value["start"]))
    cursor = 0
    for shard in shards:
        if int(shard["start"]) != cursor:
            raise ValueError("Projected cache has a gap or overlap in dataset indices.")
        cursor = int(shard["end"])
    if cursor != int(dataset_size):
        raise ValueError(
            f"Projected cache covers {cursor} rows, expected {dataset_size}."
        )
    completion: dict[str, Any] = {
        "format": PROJECTED_FORMAT,
        "dataset_size": int(dataset_size),
        "shards": shards,
    }
    if records:
        # Placeholders are global state: enforce the cap across all ranks.
        records.sort(key=lambda record: int(record["index"]))
        invalid_rows = {
            "placeholder": "nan",
            "policy": policy,
            "indices": [int(record["index"]) for record in records],
            "records": records,
        }
        indices = _validate_invalid_rows(invalid_rows, dataset_size=int(dataset_size))
        _verify_placeholder_rows(root, shards, indices)
        completion["format"] = PROJECTED_PLACEHOLDER_FORMAT
        completion["invalid_rows"] = invalid_rows
    _atomic_json(root / META_FILENAME, description)
    complete = root / COMPLETE_FILENAME
    _atomic_json(complete, completion)
    validate_projected_state_cache(root, expected=description)
    return complete


def validate_projected_state_cache(
    root: str | os.PathLike,
    *,
    expected: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check a finished projected cache (and, if given, that it matches ``expected``); return COMPLETE.json."""

    root = Path(root)
    meta = json.loads((root / META_FILENAME).read_text(encoding="utf-8"))
    complete = json.loads((root / COMPLETE_FILENAME).read_text(encoding="utf-8"))
    if meta.get("format") != PROJECTED_FORMAT:
        raise ValueError(f"Unsupported projected state cache format in {root}.")
    if expected is not None:
        check_projected_cache_description(meta, expected)
    complete_format = complete.get("format")
    if complete_format not in {PROJECTED_FORMAT, PROJECTED_PLACEHOLDER_FORMAT}:
        raise ValueError("Unsupported projected state cache format.")
    shards = complete.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("Projected state cache has no shards.")
    cursor = 0
    for shard in shards:
        if int(shard["start"]) != cursor:
            raise ValueError("Projected state cache has a gap or overlap.")
        cursor = int(shard["end"])
        _check_cache_file(root, shard)
    if cursor != int(complete.get("dataset_size", -1)):
        raise ValueError("Projected state cache dataset coverage mismatch.")
    if complete_format == PROJECTED_PLACEHOLDER_FORMAT:
        _validate_invalid_rows(complete.get("invalid_rows"), dataset_size=cursor)
    elif "invalid_rows" in complete:
        raise ValueError("Plain projected cache must not declare placeholder rows.")
    return complete


class ProjectedStateCache:
    """Indexed reader for projected state targets used in policy training."""

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        expected: Mapping[str, Any] | None = None,
        max_open_shards: int = 2,
    ) -> None:
        self.root = Path(root)
        self.meta = json.loads((self.root / META_FILENAME).read_text(encoding="utf-8"))
        complete = validate_projected_state_cache(self.root, expected=expected)
        self.shards = list(complete["shards"])
        self.dataset_size = int(complete["dataset_size"])
        self._starts = [int(shard["start"]) for shard in self.shards]
        records = (complete.get("invalid_rows") or {}).get("records", [])
        self._placeholders = {
            int(record["index"]): list(record["videos"]) for record in records
        }
        self.invalid_indices = frozenset(self._placeholders)
        self.max_open_shards = int(max_open_shards)
        if self.max_open_shards <= 0:
            raise ValueError("max_open_shards must be positive.")
        self._open: OrderedDict[int, torch.Tensor] = OrderedDict()

    def __len__(self) -> int:
        return self.dataset_size

    def _load(self, shard_index: int) -> torch.Tensor:
        states = self._open.pop(shard_index, None)
        if states is None:
            shard = self.shards[shard_index]
            states = torch.load(
                self.root / shard["path"],
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            expected_rows = int(shard["end"]) - int(shard["start"])
            expected_shape = (expected_rows, *[int(x) for x in shard["shape"]])
            if (
                states.dtype is not PROJECTED_DTYPE
                or tuple(states.shape) != expected_shape
            ):
                raise ValueError(
                    f"Projected shard {shard['path']} has "
                    f"{states.dtype}/{tuple(states.shape)}, expected "
                    f"{PROJECTED_DTYPE}/{expected_shape}."
                )
        self._open[shard_index] = states
        while len(self._open) > self.max_open_shards:
            self._open.popitem(last=False)
        return states

    def get_row(self, index: int) -> torch.Tensor:
        index = int(index)
        if index < 0 or index >= self.dataset_size:
            raise IndexError(index)
        if index in self.invalid_indices:
            # Training decodes raw video, so this window's decode failure takes the
            # dataset's retry and the lookup uses the replacement index.
            raise ProjectedStatePlaceholderError(
                f"Projected state row {index} is a decode-failure placeholder for "
                f"{self._placeholders[index]}; a lookup can reach it only if the "
                "window decoded at training time but not at cache build time."
            )
        shard_index = bisect_right(self._starts, index) - 1
        shard = self.shards[shard_index]
        row = self._load(shard_index)[index - int(shard["start"])]
        if not bool(torch.isfinite(row).all()):
            raise ValueError(
                f"Projected state row {index} is non-finite but not a declared "
                "placeholder."
            )
        return row


class ProjectedStateDataset(Dataset):
    def __init__(self, dataset: Dataset, cache: ProjectedStateCache) -> None:
        if len(dataset) != len(cache):
            raise ValueError(
                f"Dataset/cache length mismatch: {len(dataset)} != {len(cache)}."
            )
        self.dataset = dataset
        self.cache = cache

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        if not isinstance(sample, dict):
            raise TypeError("Projected-state cache requires dictionary samples.")
        sample = dict(sample)
        if CACHE_INDEX_KEY not in sample:
            raise KeyError(
                "Projected-state cache requires the actual post-retry dataset index."
            )
        sample[PROJECTED_STATE_KEY] = self.cache.get_row(int(sample[CACHE_INDEX_KEY]))
        return sample


def maybe_attach_single_space_state_cache(
    model: Any,
    train_dataset: Dataset,
    cfg: Any,
) -> Dataset:
    """Read projected training states from ``single_space_state_cache.dir`` when its mode is ``read``."""
    cache_cfg = OmegaConf.select(cfg, "single_space_state_cache", default=None)
    if cache_cfg is None:
        return train_dataset
    mode = str(cache_cfg.get("mode", "off")).strip().lower()
    if mode in {"", "off", "none", "false"}:
        return train_dataset
    if mode != "read":
        raise ValueError("single_space_state_cache.mode must be off or read.")
    profile = get_single_space_profile(str(cache_cfg.profile))
    model_profile = getattr(model, "state_profile_name", None)
    if model_profile != profile.name:
        raise ValueError(
            "Projected cache/model profile mismatch: "
            f"cache={profile.name!r}, model={model_profile!r}."
        )
    projection = getattr(model, "state_projection", None)
    if not isinstance(projection, (FrozenSemanticVAEEncoder, FrozenPCAProjection)):
        raise TypeError(
            "Projected single-space cache requires a frozen S-VAE or PCA projection."
        )
    projection_kind = single_space_projection_kind(projection)
    model_state_dim = int(getattr(model, "state_dim", 0))
    if (
        projection.input_dim != profile.input_dim
        or model_state_dim <= 0
        or projection.output_dim != model_state_dim
    ):
        raise ValueError(
            "Projected cache/profile/model dimensions disagree: "
            f"profile={profile.input_dim}, encoder="
            f"{projection.input_dim}->{projection.output_dim}, "
            f"model_state={model_state_dim}."
        )
    # The cached states were computed in the policy's precision: an S-VAE in bfloat16,
    # a PCA in float32.
    if isinstance(projection, FrozenSemanticVAEEncoder):
        if projection.resample_mode != "adaptive_avg":
            raise ValueError(
                "Single-space projected cache requires adaptive_avg resampling."
            )
        parameter_dtypes = {parameter.dtype for parameter in projection.parameters()}
        if parameter_dtypes != {torch.bfloat16}:
            raise ValueError(
                "Projected cache requires the frozen S-VAE encoder in bfloat16 (as in policy training), got "
                f"{sorted(str(dtype) for dtype in parameter_dtypes)}."
            )
    else:
        buffer_dtypes = {
            value.dtype for value in projection.buffers() if value.is_floating_point()
        }
        if buffer_dtypes != {torch.float32}:
            raise ValueError(
                "Projected cache requires PCA buffers in float32, got "
                f"{sorted(str(dtype) for dtype in buffer_dtypes)}."
            )
    enable_cache_index = getattr(train_dataset, "enable_video_latent_cache_index", None)
    if not callable(enable_cache_index):
        raise TypeError(
            "Projected-state cache requires a dataset that can emit its actual index."
        )
    enable_cache_index()
    expected = projected_cache_description(
        profile=profile,
        dataset_contract=single_space_dataset_contract(cfg.data.train, train_dataset),
        latent_dim=projection.output_dim,
        projection_kind=projection_kind,
        # Same grid as the builder; AgiBot camera profiles pool to 12x10.
        target_grid=(3, *(profile.policy_grid or (7, 14))),
    )
    cache = ProjectedStateCache(
        str(cache_cfg.dir),
        expected=expected,
        max_open_shards=int(cache_cfg.get("max_open_shards", 2)),
    )
    if cache.invalid_indices and not getattr(
        getattr(train_dataset, "lerobot_dataset", None), "return_images", True
    ):
        raise ValueError(
            "Projected-cache placeholders are skipped only by the raw-video decode "
            "retry; image-free loading (video_latent_cache.omit_raw_video) would "
            "look them up."
        )
    model.set_single_space_projected_cache_profile(profile.name)
    return ProjectedStateDataset(train_dataset, cache)
