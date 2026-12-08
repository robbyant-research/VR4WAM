# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Tests for deterministic task-balanced limited-data selection."""

from __future__ import annotations

from collections import Counter

import pytest

from vr4wam.datasets.lerobot.episode_subset import (
    build_subset_protocol,
    select_episodes_per_task,
)


def _episodes(tasks: int = 3, episodes_per_task: int = 12) -> dict[int, dict]:
    payload = {}
    episode_index = 0
    for task_index in range(tasks):
        for _ in range(episodes_per_task):
            payload[episode_index] = {"tasks": [f"task-{task_index}"]}
            episode_index += 1
    return payload


def test_balanced_selection_is_deterministic_and_exact() -> None:
    """The same protocol must choose exactly K episodes per task on every call."""

    episodes = _episodes()
    first, first_record = select_episodes_per_task(
        episodes,
        list(reversed(episodes)),
        episodes_per_task=5,
        seed=20260713,
        dataset_name="suite",
    )
    second, second_record = select_episodes_per_task(
        episodes,
        list(episodes),
        episodes_per_task=5,
        seed=20260713,
        dataset_name="suite",
    )

    assert first == second
    assert first_record == second_record
    assert len(first) == 15
    assert Counter(episodes[index]["tasks"][0] for index in first) == {
        "task-0": 5,
        "task-1": 5,
        "task-2": 5,
    }


def test_smaller_k_is_nested_and_seed_changes_selection() -> None:
    """K-shot ladders stay nested while a different subset seed changes membership."""

    episodes = _episodes(episodes_per_task=20)
    five, _ = select_episodes_per_task(
        episodes,
        list(episodes),
        episodes_per_task=5,
        seed=7,
        dataset_name="suite",
    )
    ten, _ = select_episodes_per_task(
        episodes,
        list(episodes),
        episodes_per_task=10,
        seed=7,
        dataset_name="suite",
    )
    other_seed, _ = select_episodes_per_task(
        episodes,
        list(episodes),
        episodes_per_task=5,
        seed=8,
        dataset_name="suite",
    )

    assert set(five) < set(ten)
    assert five != other_seed


def test_selection_respects_candidates_and_rejects_short_tasks() -> None:
    """Selection may not leak outside a split or silently underfill a task."""

    episodes = _episodes(tasks=2, episodes_per_task=6)
    candidates = [0, 1, 2, 6, 7, 8]
    selected, _ = select_episodes_per_task(
        episodes,
        candidates,
        episodes_per_task=3,
        seed=1,
        dataset_name="suite",
    )
    assert set(selected) == set(candidates)

    with pytest.raises(ValueError, match="fewer than requested"):
        select_episodes_per_task(
            episodes,
            candidates,
            episodes_per_task=4,
            seed=1,
            dataset_name="suite",
        )


def test_protocol_hash_covers_exact_episode_membership() -> None:
    """Changing one selected episode must change the archived protocol hash."""

    record = {
        "dataset_name": "suite",
        "candidate_episode_count": 4,
        "task_count": 1,
        "selected_episode_count": 2,
        "tasks": [
            {
                "tasks": ["task"],
                "available_episodes": 4,
                "selected_episode_indices": [0, 1],
            }
        ],
    }
    first = build_subset_protocol([record], episodes_per_task=2, seed=9)
    record["tasks"][0]["selected_episode_indices"] = [0, 2]
    second = build_subset_protocol([record], episodes_per_task=2, seed=9)

    assert first["selection_sha256"] != second["selection_sha256"]
    assert first["datasets"][0]["tasks"][0]["selected_episode_indices"] == [0, 1]
    assert first["total_selected_episodes"] == 2
    assert first["total_tasks"] == 1


def test_protocol_can_fail_closed_on_an_expected_hash() -> None:
    """Formal runs must refuse a subset that differs from the frozen manifest."""

    record = {
        "dataset_name": "suite",
        "candidate_episode_count": 4,
        "task_count": 1,
        "selected_episode_count": 2,
        "tasks": [
            {
                "tasks": ["task"],
                "available_episodes": 4,
                "selected_episode_indices": [0, 1],
            }
        ],
    }
    protocol = build_subset_protocol([record], episodes_per_task=2, seed=9)

    verified = build_subset_protocol(
        [record],
        episodes_per_task=2,
        seed=9,
        expected_selection_sha256=protocol["selection_sha256"],
    )
    assert verified == protocol

    with pytest.raises(ValueError, match="subset hash mismatch"):
        build_subset_protocol(
            [record],
            episodes_per_task=2,
            seed=9,
            expected_selection_sha256="0" * 64,
        )
