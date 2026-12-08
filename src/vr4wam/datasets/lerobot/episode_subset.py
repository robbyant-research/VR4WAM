# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Deterministic, task-balanced episode selection for limited-data studies."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


PROTOCOL_VERSION = 1
SELECTION_STRATEGY = "sha256_rank_per_task"


def _canonical_task(tasks: Any, *, episode_index: int) -> tuple[str, list[str]]:
    if not isinstance(tasks, list) or not tasks or not all(
        isinstance(task, str) and task for task in tasks
    ):
        raise ValueError(
            f"Episode {episode_index} needs a non-empty string list in `tasks`, got {tasks!r}."
        )
    canonical = json.dumps(tasks, ensure_ascii=True, separators=(",", ":"))
    return canonical, list(tasks)


def _episode_rank(
    *,
    seed: int,
    dataset_name: str,
    task_key: str,
    episode_index: int,
) -> bytes:
    identity = (
        f"vr4wam-limited-data-v{PROTOCOL_VERSION}\n{seed}\n{dataset_name}\n"
        f"{task_key}\n{episode_index}"
    )
    return hashlib.sha256(identity.encode("utf-8")).digest()


def select_episodes_per_task(
    episodes: Mapping[int, Mapping[str, Any]],
    candidate_indices: Sequence[int],
    *,
    episodes_per_task: int,
    seed: int,
    dataset_name: str,
) -> tuple[list[int], dict[str, Any]]:
    """Select exactly ``episodes_per_task`` candidates for every task.

    SHA-256 ranking makes the selection independent of Python RNG versions and
    candidate ordering. Taking the first K ranked episodes also makes smaller
    K-shot protocols strict subsets of larger ones under the same seed.
    """

    episodes_per_task = int(episodes_per_task)
    seed = int(seed)
    if episodes_per_task <= 0:
        raise ValueError(
            f"episodes_per_task must be positive, got {episodes_per_task}."
        )
    if not dataset_name:
        raise ValueError("dataset_name must be non-empty.")

    grouped: defaultdict[str, list[int]] = defaultdict(list)
    task_values: dict[str, list[str]] = {}
    candidate_ids = sorted({int(index) for index in candidate_indices})
    for episode_index in candidate_ids:
        if episode_index not in episodes:
            raise ValueError(
                f"Candidate episode {episode_index} is absent from metadata for {dataset_name}."
            )
        task_key, tasks = _canonical_task(
            episodes[episode_index].get("tasks"), episode_index=episode_index
        )
        grouped[task_key].append(episode_index)
        task_values[task_key] = tasks

    if not grouped:
        raise ValueError(f"No candidate episodes available for {dataset_name}.")

    selected_all: list[int] = []
    task_records = []
    for task_key in sorted(grouped):
        available = grouped[task_key]
        if len(available) < episodes_per_task:
            raise ValueError(
                f"Task {task_values[task_key]!r} in {dataset_name} has only "
                f"{len(available)} candidate episodes, fewer than requested "
                f"episodes_per_task={episodes_per_task}."
            )
        ranked = sorted(
            available,
            key=lambda episode_index: (
                _episode_rank(
                    seed=seed,
                    dataset_name=dataset_name,
                    task_key=task_key,
                    episode_index=episode_index,
                ),
                episode_index,
            ),
        )
        selected = sorted(ranked[:episodes_per_task])
        selected_all.extend(selected)
        task_records.append(
            {
                "tasks": task_values[task_key],
                "available_episodes": len(available),
                "selected_episode_indices": selected,
            }
        )

    selected_all.sort()
    record = {
        "dataset_name": dataset_name,
        "candidate_episode_count": len(candidate_ids),
        "task_count": len(task_records),
        "selected_episode_count": len(selected_all),
        "tasks": task_records,
    }
    return selected_all, record


def build_subset_protocol(
    dataset_records: Sequence[Mapping[str, Any]],
    *,
    episodes_per_task: int,
    seed: int,
    expected_selection_sha256: str | None = None,
) -> dict[str, Any]:
    """Build and optionally verify the provenance payload for a balanced subset."""

    payload: dict[str, Any] = {
        "version": PROTOCOL_VERSION,
        "strategy": SELECTION_STRATEGY,
        "episodes_per_task": int(episodes_per_task),
        "episode_subset_seed": int(seed),
        "datasets": deepcopy(list(dataset_records)),
    }
    canonical = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    selection_sha256 = hashlib.sha256(canonical).hexdigest()
    if expected_selection_sha256 is not None:
        expected = str(expected_selection_sha256).strip().lower()
        if selection_sha256 != expected:
            raise ValueError(
                "Limited-data subset hash mismatch: "
                f"expected {expected}, got {selection_sha256}. "
                "Refusing to train on a different episode set."
            )
    payload["selection_sha256"] = selection_sha256
    payload["total_selected_episodes"] = sum(
        int(record["selected_episode_count"]) for record in dataset_records
    )
    payload["total_tasks"] = sum(int(record["task_count"]) for record in dataset_records)
    return payload
