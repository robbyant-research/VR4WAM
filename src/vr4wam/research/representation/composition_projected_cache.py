# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Full projected-state caches as training targets for online composition spaces.

RoboTwin C2R builds one single-space projected cache per frozen VFM profile: for every
dataset window, the PCA32 state that profile's online path computes (``[3, H, W, 32]``
bf16 rows by dataset index). A composition policy whose frozen space has the same
profile, PCA artifact, grid and dataset can train on those rows instead of running
its teacher:

* only the training dataset is wrapped. Each served window carries its row under the
  space's ``sampled_state_key``, which ``FrozenCompositionSpace.targets`` reads in
  place of online encoding. The row is looked up by the actual post-retry index,
  because C2R keeps the legacy whole-sample decode retry. Inference and any
  validation keep encoding online, so the policy config stays the online one;
* the cache must describe the same profile, dataset, grid, width and dtype as the
  space it replaces, as for the single-space reader. It does not record which PCA
  file it was built with: rebuild it after refitting the PCA.

The single-space builder wrote these rows, not this space's ``targets``. Both run the
same FP32 project -> per-camera pool code but batch the teacher differently, so rows
agree with the online targets to bf16/kernel tolerance, not bitwise; check that agreement
on real windows before training on a cache.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch.utils.data import Dataset

from vr4wam.models.wan22.state_projection import FrozenPCAProjection
from vr4wam.research.representation.single_space_state_cache import (
    ProjectedStateCache,
    projected_cache_description,
    single_space_dataset_contract,
)
from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

KEY_PREFIX = "composition_projected_state/"


def composition_state_key(profile_name: str) -> str:
    """Sample key that carries one profile's cached state (training data only)."""
    return KEY_PREFIX + str(profile_name)


def composition_cache_entries(settings: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(profile, dir) per configured cache: ``caches: {profile: dir}``."""
    caches = settings.get("caches")
    if not isinstance(caches, Mapping) or not caches:
        raise ValueError("composition_state_cache.caches must map each profile to its cache dir.")
    return [(str(profile), str(root)) for profile, root in caches.items()]


class CompositionProjectedStateDataset(Dataset):
    """Training-only wrapper: adds each served window's cached state under one key."""

    def __init__(self, dataset: Dataset, cache: ProjectedStateCache, key: str,
                 row_shape: tuple[int, int]) -> None:
        if len(dataset) != len(cache):
            raise ValueError(f"Dataset/cache length mismatch: {len(dataset)} != {len(cache)}.")
        self.dataset = dataset
        self.cache = cache
        self.key = str(key)
        self.row_shape = tuple(int(value) for value in row_shape)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getattr__(self, name: str):
        if name in {"dataset", "cache", "key", "row_shape"}:
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        if not isinstance(sample, dict) or CACHE_INDEX_KEY not in sample:
            raise KeyError("Composition state cache requires dictionary samples with the served index.")
        sample = dict(sample)
        # The legacy decode retry may serve another window: read the row it actually served.
        row = self.cache.get_row(int(sample[CACHE_INDEX_KEY]))
        sample[self.key] = row.reshape(self.row_shape)
        return sample


def attach_composition_projected_cache(model: Any, dataset: Dataset, cfg: Any) -> Dataset:
    """Wrap the training dataset once per configured cache after checking that it matches."""
    from omegaconf import OmegaConf

    settings = OmegaConf.to_container(cfg.composition_state_cache, resolve=True)
    entries = composition_cache_entries(settings)
    enable_index = getattr(dataset, "enable_video_latent_cache_index", None)
    if not callable(enable_index):
        raise TypeError("Composition state cache requires a dataset that can emit its actual index.")
    enable_index()
    dataset_contract = single_space_dataset_contract(cfg.data.train, dataset)
    max_open_shards = int(settings.get("max_open_shards", 2))
    for profile, root in entries:
        dataset = _attach_one(model, dataset, profile, root, dataset_contract,
                              max_open_shards=max_open_shards)
    return dataset


def _attach_one(model: Any, dataset: Dataset, profile: str, root: str,
                dataset_contract: Mapping[str, Any], *, max_open_shards: int) -> Dataset:
    spaces = [
        space
        for space in getattr(model, "_frozen_spaces", ()) or ()
        if space is not None and space.profile.name == profile
    ]
    if len(spaces) != 1:
        raise ValueError(f"Composition cache profile {profile!r} is not one frozen composition space.")
    space = spaces[0]
    if space.target_mode != "online" or getattr(space, "projection_kind", None) != "pca":
        raise ValueError("A composition projected cache replaces online PCA training encoding only.")
    if space.sampled_state_key is not None:
        raise ValueError(f"Space {profile!r} already reads a training-state cache.")
    encoder = space.encoder
    if not isinstance(encoder, FrozenPCAProjection):
        raise TypeError("Composition projected cache requires a frozen PCA projection.")
    buffer_dtypes = {value.dtype for value in encoder.buffers() if value.is_floating_point()}
    if buffer_dtypes != {torch.float32}:
        raise ValueError(f"Composition projected cache requires FP32 PCA buffers, got {sorted(map(str, buffer_dtypes))}.")
    state_dim = int(space.state_dim)
    target_grid = tuple(int(value) for value in space.target_grid)
    if encoder.output_dim != state_dim:
        raise ValueError("Composition cache space width differs from its PCA output.")

    expected = projected_cache_description(
        profile=space.profile,
        dataset_contract=dataset_contract,
        latent_dim=state_dim,
        projection_kind="pca",
        target_grid=target_grid,
    )
    cache = ProjectedStateCache(root, expected=expected, max_open_shards=max_open_shards)
    if len(cache) != len(dataset):
        raise ValueError(f"Composition cache covers {len(cache)} windows, the dataset has {len(dataset)}.")
    if any(list(shard["shape"]) != [*target_grid, state_dim] for shard in cache.shards):
        raise ValueError("Composition cache shard shape differs from the space grid.")
    if cache.invalid_indices and not getattr(getattr(dataset, "lerobot_dataset", None), "return_images", True):
        raise ValueError(
            "Projected-cache placeholders are skipped only by the raw-video decode retry; "
            "image-free loading would look them up."
        )
    key = composition_state_key(profile)
    space.sampled_state_key = key
    return CompositionProjectedStateDataset(dataset, cache, key, (math.prod(target_grid), state_dim))
