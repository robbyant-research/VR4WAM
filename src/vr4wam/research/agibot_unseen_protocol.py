# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Metadata-only contract for additive held-out-task action validation."""

from __future__ import annotations

import hashlib
import json
import random
import re

PROTOCOL = "agibot_unseen_tasks_20x20x4_v1"
TASK_COUNT = 20
EPISODES_PER_TASK = 20
WINDOWS_PER_EPISODE = 4
SEED = 1729


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def seed_for(*identity):
    return int(digest([SEED, *identity])[:15], 16)


def title(text):
    return re.sub(r"[^a-z0-9]+", " ", text.partition("|")[0].lower()).strip()


def validate_split(manifest, training_manifest):
    """Check directory/episode exclusion; semantic review is recorded, not inferred."""
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("Unexpected unseen-task protocol")
    if manifest["training_manifest_sha256"] != digest(training_manifest):
        raise ValueError("Different original training split")
    training_names = {task["dataset"] for task in training_manifest["tasks"]}
    training_titles = {
        title(text) for task in training_manifest["tasks"]
        for episode in task["train"] for text in episode["tasks"]
    }
    if len(manifest["tasks"]) != TASK_COUNT:
        raise ValueError("Unseen panel requires 20 tasks")
    names, titles, goals = set(), set(), set()
    for task in manifest["tasks"]:
        name = task["dataset"]
        if not re.fullmatch(r"task_[0-9]+", name) or name in names | training_names:
            raise ValueError("Repeated or seen task directory")
        names.add(name)
        if task["train"] or len(task["validation"]) != EPISODES_PER_TASK:
            raise ValueError("Unseen tasks are evaluation-only, 20 episodes each")
        review = task["semantic_review"]
        if not review["difference"] or not review["closest_training_tasks"]:
            raise ValueError("Missing task-level semantic review")
        if not set(review["closest_training_tasks"]) <= training_names:
            raise ValueError("Semantic review references a nontraining task")
        if review["goal"] in goals:
            raise ValueError("Repeated held-out task goal")
        goals.add(review["goal"])
        episode_ids, instructions = set(), set()
        for row in task["validation"]:
            if row["episode_index"] < 0 or row["episode_index"] in episode_ids:
                raise ValueError("Repeated or invalid episode")
            episode_ids.add(row["episode_index"])
            if row["length"] < 36 or len(row["tasks"]) != 1:
                raise ValueError("Each episode needs four distinct unpadded starts")
            instructions.update(row["tasks"])
        if len(instructions) != 1:
            raise ValueError("One instruction per selected task required")
        label = title(next(iter(instructions)))
        if label in titles | training_titles:
            raise ValueError("Repeated or seen task title")
        titles.add(label)
    rows = [row for task in manifest["tasks"] for row in task["validation"]]
    expected = {
        "episodes": len(rows), "frames": sum(row["length"] for row in rows),
        "unpadded_window_starts": sum(row["length"] - 32 for row in rows),
    }
    if manifest["totals"]["validation"] != expected:
        raise ValueError("Unseen manifest totals do not match")
    if manifest["panels"] != select_windows(manifest):
        raise ValueError("Frozen windows differ from the agreed sampling rule")


def select_windows(manifest):
    offsets, cursor = {}, 0
    for task in manifest["tasks"]:
        for row in task["validation"]:
            offsets[task["dataset"], row["episode_index"]] = cursor
            cursor += row["length"] - 32
    panel = []
    for task in sorted(manifest["tasks"], key=lambda row: row["dataset"]):
        name = task["dataset"]
        for row in sorted(task["validation"], key=lambda row: row["episode_index"]):
            episode = row["episode_index"]
            starts = row["length"] - 32
            rng = random.Random(seed_for("unseen_task", name, episode, "windows"))
            for stratum in range(WINDOWS_PER_EPISODE):
                start = rng.randrange(stratum * starts // 4, (stratum + 1) * starts // 4)
                panel.append({
                    "split": "unseen_task", "dataset": name, "episode_index": episode,
                    "frame_start": start, "dataset_index": offsets[name, episode] + start,
                })
    return panel


def build_split(population, training_manifest, selection):
    tasks = []
    for review in sorted(selection["tasks"], key=lambda row: row["dataset"]):
        name = review["dataset"]
        rows = sorted(
            (row for row in population[name] if row["length"] >= 36 and len(row["tasks"]) == 1),
            key=lambda row: row["episode_index"],
        )
        if len({row["episode_index"] for row in rows}) != len(rows):
            raise ValueError("Duplicate population episode IDs")
        if len(rows) < EPISODES_PER_TASK:
            raise ValueError(f"Too few episodes: {name}")
        sampled = random.Random(seed_for("unseen_task", name, "episodes")).sample(rows, 20)
        tasks.append({
            "dataset": name, "available_episodes": len(rows), "train": [],
            "validation": sorted(sampled, key=lambda row: row["episode_index"]),
            "semantic_review": {key: value for key, value in review.items() if key != "dataset"},
        })
    rows = [row for task in tasks for row in task["validation"]]
    manifest = {
        "version": 1, "protocol": PROTOCOL, "seed": SEED,
        "scope": "held-out task goals/object-goal combinations; primitives and scenes may overlap training; not closed-loop success",
        "selection": selection["policy"], "training_manifest_sha256": digest(training_manifest),
        "task_count": TASK_COUNT, "train_per_task": 0, "val_per_task": EPISODES_PER_TASK,
        "minimum_frames": 36, "window_frames": 33, "windows_per_episode": 4,
        "tasks": tasks,
        "totals": {
            "train": {"episodes": 0, "frames": 0, "unpadded_window_starts": 0},
            "validation": {
                "episodes": len(rows), "frames": sum(row["length"] for row in rows),
                "unpadded_window_starts": sum(row["length"] - 32 for row in rows),
            },
        },
    }
    manifest["panels"] = select_windows(manifest)
    validate_split(manifest, training_manifest)
    return manifest
