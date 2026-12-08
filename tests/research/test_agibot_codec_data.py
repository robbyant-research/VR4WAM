# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""In-memory checks for the fixed AGIbot codec window selection."""

import importlib.util
import json
import random
from bisect import bisect_right
from copy import deepcopy
from itertools import accumulate
from pathlib import Path
from types import MappingProxyType

import pytest

_spec = importlib.util.spec_from_file_location(
    "agibot_codec_data",
    Path(__file__).parents[2]
    / "src/vr4wam/research/representation/agibot_codec_data.py",
)
_module = importlib.util.module_from_spec(_spec)
# Load the pure helper without representation.__init__ importing torch codecs.
_spec.loader.exec_module(_module)
build_codec_window_manifest = _module.build_codec_window_manifest
codec_window_indices = _module.codec_window_indices


def _episode(index, length):
    return {"episode_index": index, "length": length, "tasks": ["Pick up the cup."]}


def _manifest():
    # Deliberately unsorted IDs distinguish dataset order from lexical order.
    source = {
        "task_count": 2,
        "train_per_task": 2,
        "val_per_task": 1,
        "minimum_frames": 33,
        "tasks": [
            {
                "dataset": "task_9",
                "available_episodes": 10,
                "train": [_episode(8, 33), _episode(2, 89)],
                "validation": [_episode(7, 101)],
            },
            {
                "dataset": "task_1",
                "available_episodes": 10,
                "train": [_episode(8, 54), _episode(1, 112)],
                "validation": [_episode(3, 46)],
            },
        ],
    }
    _refresh_totals(source)
    return source


def _refresh_totals(source):
    source["totals"] = {}
    for split in ("train", "validation"):
        episodes = [episode for task in source["tasks"] for episode in task[split]]
        frames = sum(episode["length"] for episode in episodes)
        source["totals"][split] = {
            "episodes": len(episodes),
            "frames": frames,
            "unpadded_window_starts": frames - 32 * len(episodes),
        }


def test_deterministic_selection_covers_each_episode_without_mutating_inputs():
    """One reusable JSON selection preserves every episode and caller RNG state."""
    source = _manifest()
    original = deepcopy(source)
    rng_state = random.getstate()
    selection = build_codec_window_manifest(MappingProxyType(source))

    assert selection == build_codec_window_manifest(source, seed=42)
    assert source == original
    assert random.getstate() == rng_state
    assert json.loads(json.dumps(selection)) == selection
    assert set(selection) == {"format", "seed", "obs_frames", "frame_offsets", "splits"}
    assert selection["format"] == "fastwam_agibot_codec_windows_v1"
    assert selection["seed"] == 42
    assert selection["obs_frames"] == 33
    assert selection["frame_offsets"] == [0, 4, 8, 12, 16, 20, 24, 28, 32]
    identities = {}
    for split in ("train", "validation"):
        rows = selection["splits"][split]
        identities[split] = [(row["dataset"], row["episode_index"]) for row in rows]
        assert identities[split] == [
            (task["dataset"], episode["episode_index"])
            for task in source["tasks"]
            for episode in task[split]
        ]
        assert len(rows) == source["totals"][split]["episodes"]
        assert len(set(identities[split])) == len(rows)
        assert all(
            set(row) == {"dataset", "episode_index", "start", "dataset_index"}
            for row in rows
        )
    assert set(identities["train"]).isdisjoint(identities["validation"])


def test_seed42_v1_window_sequence_is_frozen():
    """The format version fixes the split seed scheme and resulting starts."""
    selection = build_codec_window_manifest(_manifest())

    assert [row["start"] for row in selection["splits"]["train"]] == [0, 14, 10, 1]
    assert [row["start"] for row in selection["splits"]["validation"]] == [64, 11]
    assert codec_window_indices(selection, "train") == [0, 15, 68, 81]
    assert codec_window_indices(selection, "validation") == [64, 80]


@pytest.mark.parametrize("seed", [0, 42, 43, 1234])
@pytest.mark.parametrize("split", ["train", "validation"])
def test_indices_match_locate_arithmetic_in_manifest_order(seed, split):
    """Cumulative legal starts and bisect_right recover each selected window."""
    source = _manifest()
    selection = build_codec_window_manifest(source, seed=seed)
    episodes = [episode for task in source["tasks"] for episode in task[split]]
    ends = list(accumulate(episode["length"] - 33 + 1 for episode in episodes))
    indices = codec_window_indices(selection, split)

    assert indices == [row["dataset_index"] for row in selection["splits"][split]]
    for position, (episode, row, index) in enumerate(
        zip(episodes, selection["splits"][split], indices)
    ):
        base = ends[position - 1] if position else 0
        located_episode = bisect_right(ends, index)
        located_start = index - (ends[located_episode - 1] if located_episode else 0)
        assert (located_episode, located_start) == (position, row["start"])
        assert base + row["start"] == index
        assert 0 <= row["start"] <= episode["length"] - 33
        assert row["start"] + selection["frame_offsets"][-1] < episode["length"]
    assert selection["splits"]["train"][0]["start"] == 0


@pytest.mark.parametrize(
    "changed,untouched", [("train", "validation"), ("validation", "train")]
)
def test_splits_have_independent_random_streams_and_index_spaces(changed, untouched):
    """Changes to one split cannot shift the other split's draws or offsets."""
    source = _manifest()
    expected = build_codec_window_manifest(source)
    for task in source["tasks"]:
        task[changed].insert(0, _episode(99, 1000))
        task[changed][-1]["length"] += 500
    source["train_per_task" if changed == "train" else "val_per_task"] += 1
    _refresh_totals(source)

    actual = build_codec_window_manifest(source)

    assert actual["splits"][untouched] == expected["splits"][untouched]
    assert codec_window_indices(actual, untouched) == codec_window_indices(
        expected, untouched
    )
    first = actual["splits"][untouched][0]
    assert first["dataset_index"] == first["start"]


def test_seed_changes_windows_without_changing_episode_coverage():
    """The seed controls legal starts, not which frozen episodes are retained."""
    first = build_codec_window_manifest(_manifest(), seed=42)
    second = build_codec_window_manifest(_manifest(), seed=43)

    for split in ("train", "validation"):
        assert [row["start"] for row in first["splits"][split]] != [
            row["start"] for row in second["splits"][split]
        ]
        assert [
            (row["dataset"], row["episode_index"]) for row in first["splits"][split]
        ] == [(row["dataset"], row["episode_index"]) for row in second["splits"][split]]


def test_sampling_uses_one_scalar_draw_per_episode_even_for_huge_windows(monkeypatch):
    """A large legal-start population is never materialized or permuted."""
    source = _manifest()
    for task in source["tasks"]:
        for split in ("train", "validation"):
            for episode in task[split]:
                episode["length"] = 90_000_033
    _refresh_totals(source)
    calls = []

    def last_start(self, stop):
        calls.append(stop)
        return stop - 1

    monkeypatch.setattr(random.Random, "randrange", last_start)
    selection = build_codec_window_manifest(source)

    assert calls == [90_000_001] * 6
    for split in ("train", "validation"):
        rows = selection["splits"][split]
        assert all(row["start"] == 90_000_000 for row in rows)
        assert codec_window_indices(selection, split) == [
            (i + 1) * 90_000_001 - 1 for i in range(len(rows))
        ]


def test_counts_and_episode_labels_are_optional_but_checked_when_declared():
    """Minimal in-memory manifests need no source files or provenance fields."""
    source = _manifest()
    expected = build_codec_window_manifest(source)
    source = {"tasks": source["tasks"], "totals": {"train": {"episodes": 4}}}
    for task in source["tasks"]:
        del task["available_episodes"]
        for split in ("train", "validation"):
            for episode in task[split]:
                del episode["tasks"]

    assert build_codec_window_manifest(source) == expected


@pytest.mark.parametrize("split", ["train", "validation"])
@pytest.mark.parametrize("length", [0, 32, -1, 33.0, True, "33"])
def test_short_or_invalid_lengths_are_rejected_in_either_split(split, length):
    """Every trajectory needs a genuine integer length covering 33 frames."""
    source = _manifest()
    source["tasks"][0][split][0]["length"] = length

    with pytest.raises(ValueError, match="length"):
        build_codec_window_manifest(source)


@pytest.mark.parametrize("problem", ["task", "train", "validation", "overlap"])
def test_duplicate_tasks_episodes_and_cross_split_overlap_are_rejected(problem):
    """Episode identity is task-local and must be unique across both splits."""
    source = _manifest()
    task = source["tasks"][0]
    if problem == "task":
        source["tasks"][1]["dataset"] = task["dataset"]
    elif problem == "overlap":
        task["validation"][0] = deepcopy(task["train"][0])
    else:
        task[problem].append(deepcopy(task[problem][0]))
        del source["train_per_task" if problem == "train" else "val_per_task"]

    with pytest.raises(ValueError, match="Repeated"):
        build_codec_window_manifest(source)


@pytest.mark.parametrize(
    "name", ["", ".", "..", "/task_9", "parent/task_9", "task_9/", None]
)
def test_invalid_task_directories_are_rejected(name):
    """Task identities follow the loader's single-directory-name contract."""
    source = _manifest()
    source["tasks"][0]["dataset"] = name

    with pytest.raises(ValueError, match="task directory"):
        build_codec_window_manifest(source)


@pytest.mark.parametrize("index", [-1, True, 8.0, "8", None])
def test_invalid_episode_ids_are_rejected(index):
    """No lossy integer coercion may alias distinct episode identifiers."""
    source = _manifest()
    source["tasks"][0]["train"][0]["episode_index"] = index

    with pytest.raises(ValueError, match="episode_index"):
        build_codec_window_manifest(source)


@pytest.mark.parametrize("labels", [[], ["one", "two"], "one"])
def test_ambiguous_episode_tasks_are_rejected(labels):
    """Declared task labels must identify one task as required by the loader."""
    source = _manifest()
    source["tasks"][0]["validation"][0]["tasks"] = labels

    with pytest.raises(ValueError, match="task"):
        build_codec_window_manifest(source)


@pytest.mark.parametrize(
    "field", ["task_count", "train_per_task", "val_per_task", "minimum_frames"]
)
@pytest.mark.parametrize("value", [99, True, "2"])
def test_bad_declared_manifest_counts_are_rejected(field, value):
    """Counts describe the frozen records and cannot silently be ignored."""
    source = _manifest()
    source[field] = value

    with pytest.raises(ValueError, match=field):
        build_codec_window_manifest(source)


@pytest.mark.parametrize("split", ["train", "validation"])
@pytest.mark.parametrize("field", ["episodes", "frames", "unpadded_window_starts"])
def test_bad_declared_split_totals_are_rejected(split, field):
    """Validate episode, frame and window totals independently in both splits."""
    source = _manifest()
    source["totals"][split][field] += 1

    with pytest.raises(ValueError, match=rf"totals\.{split}\.{field}"):
        build_codec_window_manifest(source)


def test_per_task_counts_cannot_hide_behind_correct_global_totals():
    """Moving an episode between tasks violates the declared balanced split."""
    source = _manifest()
    source["tasks"][1]["train"].append(source["tasks"][0]["train"].pop())

    with pytest.raises(ValueError, match="train_per_task"):
        build_codec_window_manifest(source)


def test_insufficient_declared_available_episodes_are_rejected():
    """A task cannot supply fewer episodes than the two splits selected."""
    source = _manifest()
    source["tasks"][0]["available_episodes"] = 2

    with pytest.raises(ValueError, match="available_episodes"):
        build_codec_window_manifest(source)


@pytest.mark.parametrize("split", ["train", "validation"])
def test_empty_splits_are_rejected(split):
    """Both dataset index spaces must contain at least one whole episode."""
    source = {"tasks": _manifest()["tasks"]}
    for task in source["tasks"]:
        task[split] = []

    with pytest.raises(ValueError, match=f"No episodes in {split}"):
        build_codec_window_manifest(source)


@pytest.mark.parametrize("source", [None, {}, {"tasks": []}, {"tasks": "task_9"}])
def test_invalid_manifest_structure_is_rejected(source):
    """Malformed manifests fail with a validation error before sampling."""
    with pytest.raises(ValueError):
        build_codec_window_manifest(source)


@pytest.mark.parametrize(
    "options",
    [
        {"seed": True},
        {"seed": -1},
        {"seed": "42"},
        {"obs_frames": 32},
        {"obs_frames": 33.0},
    ],
)
def test_invalid_sampling_settings_are_rejected(options):
    """The fixed frame contract and integer seed are explicit in the API."""
    with pytest.raises(ValueError):
        build_codec_window_manifest(_manifest(), **options)


@pytest.mark.parametrize("split", ["val", "test", "", None])
def test_index_extraction_rejects_unknown_splits(split):
    """Split aliases cannot accidentally request a different index space."""
    selection = build_codec_window_manifest(_manifest())

    with pytest.raises(ValueError, match="split must be"):
        codec_window_indices(selection, split)


@pytest.mark.parametrize(
    "problem",
    [
        "format",
        "offsets",
        "missing_split",
        "negative",
        "unordered",
        "overlap",
        "duplicate",
    ],
)
def test_index_extraction_validates_loaded_selection_and_both_splits(problem):
    """Malformed saved rows, including errors in validation, fail closed."""
    selection = build_codec_window_manifest(_manifest())
    if problem == "format":
        selection["format"] = "unknown"
    elif problem == "offsets":
        selection["frame_offsets"][-1] = 33
    elif problem == "missing_split":
        del selection["splits"]["validation"]
    elif problem == "negative":
        selection["splits"]["validation"][0]["start"] = -1
    elif problem == "unordered":
        selection["splits"]["validation"].reverse()
    elif problem == "overlap":
        selection["splits"]["validation"][0] = deepcopy(selection["splits"]["train"][0])
    else:
        selection["splits"]["validation"].append(
            deepcopy(selection["splits"]["validation"][0])
        )

    with pytest.raises(ValueError):
        codec_window_indices(selection, "train")
