# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Raw-feature and projected-state caches: write, finish, read, and refuse other runs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from vr4wam.models.wan22.state_projection import FrozenPCAProjection
from vr4wam.research.representation import single_space_state_cache as cache
from vr4wam.research.single_space_profiles import get_single_space_profile
from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

_ACTIONS = {
    "format": cache.RAW_ACTION_FORMAT,
    "horizon": 32,
    "action_dim": 26,
    "normalization": "dataset_processor_normalized_action",
    "state_slots": 3,
    "actions_per_transition": 16,
}


def _raw_description(**overrides):
    arguments = {
        "profile": get_single_space_profile("dinov3"),
        "train_windows": 2,
        "validation_windows": 1,
        "dataset_seed": 42,
        "val_fraction": 0.5,
        "dataset_contracts": {"train": {"length": 10}, "validation": {"length": 4}},
        **overrides,
    }
    return cache.raw_cache_description(**arguments)


def _write_raw(root, description, *, actions=False):
    rows_per_window = description["rows_per_window"]
    windows = {"train": description["train_windows"], "validation": description["validation_windows"]}
    for split, count in windows.items():
        writer = cache.RawFeatureCacheWriter(
            root, description=description, split=split, rank=0, rows_per_shard=4
        )
        action_writer = (
            cache.RawActionCacheWriter(root, description=description, split=split, rank=0)
            if actions
            else None
        )
        for window in range(count):
            writer.add(torch.full((rows_per_window, 4, 8), float(window)))
            if action_writer is not None:
                action_writer.add(
                    dataset_index=window,
                    action=torch.full((32, 26), float(window)),
                    action_is_pad=torch.zeros(32, dtype=torch.bool),
                    action_dim_is_pad=torch.zeros(26, dtype=torch.bool),
                )
        writer.close(action_shard=None if action_writer is None else action_writer.close())
    cache.finalize_raw_feature_cache(root, description=description, world_size=1)


def test_raw_cache_round_trip_and_refusal_of_other_runs(tmp_path):
    """A finished raw cache reads back its rows and refuses a run with other windows or profile."""
    description = _raw_description()
    _write_raw(tmp_path, description)
    cache.validate_raw_feature_cache(tmp_path, expected=description)
    rows = cache.RawFeatureDataset(tmp_path, split="train", expected_profile="dinov3")
    assert len(rows) == 2 * description["rows_per_window"]
    assert rows[0].dtype == cache.RAW_DTYPE and float(rows[-1][0, 0]) == 1.0
    with pytest.raises(ValueError, match="train_windows"):
        cache.validate_raw_feature_cache(tmp_path, expected=_raw_description(train_windows=3))
    other = _raw_description(profile=get_single_space_profile("siglip"))
    with pytest.raises(ValueError, match="profile name"):
        cache.validate_raw_feature_cache(tmp_path, expected=other)
    (tmp_path / "train" / "shard_r000_00000.pt").unlink()
    with pytest.raises(FileNotFoundError):
        cache.RawFeatureDataset(tmp_path, split="train")


def test_raw_cache_with_actions_aligns_windows_and_rows(tmp_path):
    """Every window's action chunk sits next to its feature rows."""
    description = _raw_description(action_contract=_ACTIONS)
    _write_raw(tmp_path, description, actions=True)
    dataset = cache.RawFeatureIDMDataset(tmp_path, split="train")
    anchor = dataset[description["rows_per_window"]]
    assert anchor["window_tokens"].shape == (description["rows_per_window"], 4, 8)
    assert float(anchor["action"][0, 0]) == 1.0 and int(anchor["dataset_index"]) == 1
    assert dataset[1]["action"] is None


def _projected_description(dataset_length=4, profile="agibot_vjepa21"):
    profile = get_single_space_profile(profile)
    return cache.projected_cache_description(
        profile=profile,
        dataset_contract={"dataset_length": dataset_length},
        latent_dim=32,
        target_grid=(3, *profile.policy_grid),
        projection_kind="pca",
    )


def _write_projected(root, description, *, placeholder=False):
    policy = (
        cache.decode_failure_policy_contract(["episode/video.mp4"], 1) if placeholder else None
    )
    writer = cache.ProjectedStateCacheWriter(
        root, description=description, rank=0, decode_failure_policy=policy
    )
    shape = (3, 12, 10, 32)
    for index in range(description["dataset"]["dataset_length"]):
        if placeholder and index == 2:
            writer.add_placeholder(
                index, shape=shape, videos=["episode/video.mp4"], error="truncated stream"
            )
        else:
            writer.add([index], torch.full((1, *shape), float(index)))
    writer.close()
    cache.finalize_projected_state_cache(
        root,
        description=description,
        world_size=1,
        dataset_size=description["dataset"]["dataset_length"],
        decode_failure_policy=policy,
    )


def test_projected_cache_round_trip_placeholders_and_refusals(tmp_path):
    """Rows come back by dataset index; placeholder rows and other datasets are refused."""
    description = _projected_description()
    _write_projected(tmp_path, description, placeholder=True)
    states = cache.ProjectedStateCache(tmp_path, expected=description)
    assert len(states) == 4 and float(states.get_row(3).flatten()[0]) == 3.0
    with pytest.raises(cache.ProjectedStatePlaceholderError):
        states.get_row(2)
    with pytest.raises(ValueError, match="dataset"):
        cache.ProjectedStateCache(tmp_path, expected=_projected_description(dataset_length=5))
    with pytest.raises(ValueError, match="profile name"):
        cache.ProjectedStateCache(
            tmp_path, expected=_projected_description(profile="agibot_dinov3_4l")
        )


class _Windows(Dataset):
    def __init__(self, length):
        self.length = length
        self.indexed = False

    def enable_video_latent_cache_index(self):
        self.indexed = True

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return {CACHE_INDEX_KEY: torch.tensor(index), "value": index}


def test_training_reads_projected_states_of_its_own_profile(tmp_path, monkeypatch):
    """The cache attaches to a PCA model of the same profile and serves rows by actual index."""
    description = _projected_description(dataset_length=3)
    _write_projected(tmp_path, description)
    monkeypatch.setattr(
        cache, "single_space_dataset_contract", lambda cfg, dataset: {"dataset_length": len(dataset)}
    )
    attached = []
    model = SimpleNamespace(
        state_profile_name="agibot_vjepa21",
        state_projection=FrozenPCAProjection(
            mean=torch.zeros(1408), components=torch.eye(32, 1408)
        ),
        state_dim=32,
        set_single_space_projected_cache_profile=attached.append,
    )
    cfg = OmegaConf.create(
        {
            "data": {"train": {}},
            "single_space_state_cache": {
                "mode": "read",
                "profile": "agibot_vjepa21",
                "dir": str(tmp_path),
            },
        }
    )
    dataset = _Windows(3)
    wrapped = cache.maybe_attach_single_space_state_cache(model, dataset, cfg)
    assert dataset.indexed and attached == ["agibot_vjepa21"]
    assert float(wrapped[1][cache.PROJECTED_STATE_KEY].flatten()[0]) == 1.0
    with pytest.raises(ValueError, match="dataset"):
        cache.maybe_attach_single_space_state_cache(model, _Windows(4), cfg)
