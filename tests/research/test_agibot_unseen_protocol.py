# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Pure metadata and scheduling tests; no model or GPU dependency."""

import importlib.util
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from vr4wam.research.agibot_unseen_protocol import (
    build_split,
    select_windows,
    validate_split,
)


def inputs():
    training = {"tasks": [{"dataset": "task_1", "train": [
        {"episode_index": 0, "length": 100, "tasks": ["Training goal | context"]},
    ], "validation": []}]}
    population = {
        f"task_{index}": [{"episode_index": episode, "length": 65 + episode,
                            "tasks": [f"Heldout goal {index} | context"]}
                           for episode in range(25)]
        for index in range(100, 120)
    }
    selection = {"policy": "Reviewed before evaluation", "tasks": [
        {"dataset": name, "goal": name, "category": "test",
         "closest_training_tasks": ["task_1"], "difference": "New task goal"}
        for name in population
    ]}
    return population, training, selection


def test_fixed_cardinality_sampling_and_no_train_mutation():
    """Freeze exactly 400 episodes and 1600 distinct windows without new training."""
    population, training, selection = inputs()
    original = deepcopy(training)
    first = build_split(population, training, selection)
    assert first == build_split(population, training, selection)
    assert training == original
    assert first["totals"]["validation"]["episodes"] == 400
    assert first["totals"]["train"]["episodes"] == 0
    assert len(first["panels"]) == 1600
    assert len({row["dataset_index"] for row in first["panels"]}) == 1600
    assert set(Counter(row["dataset"] for row in first["panels"]).values()) == {80}
    assert set(Counter((row["dataset"], row["episode_index"]) for row in first["panels"]).values()) == {4}


def test_physical_windows_independent_of_manifest_order():
    """Reordering changes storage indices but not physical window choices."""
    manifest = build_split(*inputs())
    before = manifest["panels"]
    manifest["tasks"].reverse()
    for task in manifest["tasks"]:
        task["validation"].reverse()
    after = select_windows(manifest)
    for first, second in zip(before, after):
        assert {k: v for k, v in first.items() if k != "dataset_index"} == {
            k: v for k, v in second.items() if k != "dataset_index"
        }
