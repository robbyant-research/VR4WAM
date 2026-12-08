# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Fixed, metadata-only AgiBot windows shared by PCA and S-VAE fits."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import PurePath

_FORMAT = "fastwam_agibot_codec_windows_v1"
_SPLITS = ("train", "validation")
_OBS_FRAMES = 33
_FRAME_OFFSETS = tuple(range(0, _OBS_FRAMES, 4))


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")  # noqa: TRY004 - Invalid manifest schema.
    return value


def _sequence(value, name):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence")  # noqa: TRY004 - Invalid manifest schema.
    return value


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _dataset_name(value):
    if (
        not isinstance(value, str)
        or not value
        or value in (".", "..")
        or PurePath(value).name != value
    ):
        raise ValueError(f"Invalid task directory: {value!r}")
    return value


def _settings(seed, obs_frames):
    _integer(seed, "seed")
    if type(obs_frames) is not int or obs_frames != _OBS_FRAMES:
        raise ValueError("AgiBot codec sampling requires obs_frames=33")


def _check_count(mapping, field, expected, context):
    if field in mapping:
        actual = _integer(mapping[field], f"{context}.{field}")
        if actual != expected:
            raise ValueError(
                f"{context}.{field} mismatch: declared {actual}, expected {expected}"
            )


def build_codec_window_manifest(
    source_manifest: Mapping, *, seed: int = 42, obs_frames: int = 33
) -> dict:
    """Select one uniform legal start per frozen episode, in manifest order.

    Each split has its own local RNG and zero-based dataset index space. Work and
    storage scale with episode count, never with the number of legal windows.
    Declared counts/totals are checked, but small manifests need not declare them.
    Reuse this selection across codec fits; validation remains held out.
    """
    _settings(seed, obs_frames)
    source = _mapping(source_manifest, "source_manifest")
    tasks = _sequence(source.get("tasks"), "tasks")
    if not tasks:
        raise ValueError("Empty AgiBot manifest")
    _check_count(source, "task_count", len(tasks), "manifest")
    _check_count(source, "minimum_frames", obs_frames, "manifest")
    declared_totals = _mapping(source.get("totals", {}), "totals")
    totals = {
        split: {"episodes": 0, "frames": 0, "unpadded_window_starts": 0}
        for split in _SPLITS
    }
    selections = {split: [] for split in _SPLITS}
    rngs = {split: random.Random(f"{_FORMAT}:{seed}:{split}") for split in _SPLITS}
    task_names, seen = set(), set()
    for task in tasks:
        task = _mapping(task, "task")
        name = _dataset_name(task.get("dataset"))
        if name in task_names:
            raise ValueError(f"Repeated task directory: {name}")
        task_names.add(name)
        selected_episodes = 0
        for split, count_field in zip(_SPLITS, ("train_per_task", "val_per_task")):
            episodes = _sequence(task.get(split), f"{name}.{split}")
            _check_count(source, count_field, len(episodes), name)
            selected_episodes += len(episodes)
            for episode in episodes:
                episode = _mapping(episode, f"{name}.{split} episode")
                episode_index = _integer(episode.get("episode_index"), "episode_index")
                key = name, episode_index
                if key in seen:
                    raise ValueError(
                        f"Repeated episode or train/validation overlap: {key}"
                    )
                seen.add(key)
                frames = _integer(episode.get("length"), f"{key} length")
                if frames < obs_frames:
                    raise ValueError(
                        f"Episode length must be at least {obs_frames}: {key}"
                    )
                if "tasks" in episode:
                    labels = _sequence(episode["tasks"], f"{key} tasks")
                    if len(labels) != 1:
                        raise ValueError(f"Ambiguous episode task: {key}")
                starts = frames - obs_frames + 1
                start = rngs[split].randrange(starts)
                counts = totals[split]
                selections[split].append(
                    {
                        "dataset": name,
                        "episode_index": episode_index,
                        "start": start,
                        "dataset_index": counts["unpadded_window_starts"] + start,
                    }
                )
                counts["episodes"] += 1
                counts["frames"] += frames
                counts["unpadded_window_starts"] += starts
        if "available_episodes" in task:
            available = _integer(
                task["available_episodes"], f"{name}.available_episodes"
            )
            if available < selected_episodes:
                raise ValueError(
                    f"{name}.available_episodes is smaller than the selection"
                )
    for split in _SPLITS:
        if not selections[split]:
            raise ValueError(f"No episodes in {split} split")
        declared = _mapping(declared_totals.get(split, {}), f"totals.{split}")
        for field, expected in totals[split].items():
            _check_count(declared, field, expected, f"totals.{split}")
    return {
        "format": _FORMAT,
        "seed": seed,
        "obs_frames": obs_frames,
        "frame_offsets": list(_FRAME_OFFSETS),
        "splits": selections,
    }


def codec_window_indices(selection: Mapping, split: str) -> list[int]:
    """Extract split-local indices after checking structure and episode isolation.

    Source lengths and declared totals are validated by the builder; they cannot
    be recovered from the compact selection rows alone.
    """
    if split not in _SPLITS:
        raise ValueError("split must be train or validation")
    selection = _mapping(selection, "selection")
    if selection.get("format") != _FORMAT:
        raise ValueError(f"selection format must be {_FORMAT}")
    _settings(selection.get("seed"), selection.get("obs_frames"))
    offsets = _sequence(selection.get("frame_offsets"), "frame_offsets")
    if tuple(offsets) != _FRAME_OFFSETS or any(
        type(value) is not int for value in offsets
    ):
        raise ValueError("frame_offsets must be [0, 4, ..., 32]")
    splits = _mapping(selection.get("splits"), "splits")
    if set(splits) != set(_SPLITS):
        raise ValueError("selection splits must be train and validation")
    seen, indices = set(), []
    for side in _SPLITS:
        rows = _sequence(splits[side], f"splits.{side}")
        if not rows:
            raise ValueError(f"No episodes in {side} split")
        previous_index = -1
        for row in rows:
            row = _mapping(row, f"splits.{side} row")
            name = _dataset_name(row.get("dataset"))
            key = name, _integer(row.get("episode_index"), "episode_index")
            if key in seen:
                raise ValueError(f"Repeated episode or train/validation overlap: {key}")
            seen.add(key)
            start = _integer(row.get("start"), "start")
            index = _integer(row.get("dataset_index"), "dataset_index")
            if index < start or index <= previous_index:
                raise ValueError(
                    f"Invalid or unordered dataset_index in {side}: {index}"
                )
            previous_index = index
            if side == split:
                indices.append(index)
    return indices
