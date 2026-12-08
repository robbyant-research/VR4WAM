#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Freeze a task-balanced AgiBot train/validation split from metadata only."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_population(root: Path) -> dict:
    population = {}
    for directory in sorted(root.glob("task_*")):
        metadata = directory / "meta/episodes.jsonl"
        if not metadata.is_file():
            continue
        episodes = {}
        with metadata.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                index, length = int(row["episode_index"]), int(row["length"])
                if index in episodes or index < 0 or length < 1:
                    raise ValueError(f"Invalid episode metadata: {directory.name}/{index}")
                episodes[index] = {
                    "episode_index": index,
                    "length": length,
                    "tasks": row["tasks"],
                    "skills": sorted(
                        {entry["skill"] for entry in row.get("action_config", [])}
                    ),
                }
        population[directory.name] = sorted(
            episodes.values(), key=lambda row: row["episode_index"]
        )
    return population


def select_split(
    population: dict,
    *,
    seed: int = 42,
    task_count: int = 100,
    train_per_task: int = 20,
    val_per_task: int = 5,
    minimum_frames: int = 33,
) -> dict:
    if min(task_count, train_per_task, val_per_task, minimum_frames) < 1:
        raise ValueError("Task counts, split sizes and minimum_frames must be positive")
    eligible, excluded = {}, {}
    for name in sorted(population):
        records = sorted(population[name], key=lambda row: row["episode_index"])
        if len({row["episode_index"] for row in records}) != len(records):
            raise ValueError(f"Duplicate episode IDs in {name}")
        records = [row for row in records if row["length"] >= minimum_frames]
        if len(records) >= train_per_task + val_per_task:
            eligible[name] = records
        else:
            excluded[name] = {"eligible_episodes": len(records)}
    if len(eligible) < task_count:
        raise ValueError(f"Need {task_count} task directories; only {len(eligible)} eligible")

    selected_tasks = sorted(random.Random(seed).sample(sorted(eligible), task_count))
    tasks = []
    for name in selected_tasks:
        ordered = list(eligible[name])
        random.Random(f"agibot-split-v1:{seed}:{name}").shuffle(ordered)
        # Reserve validation first; changing the training count cannot move these IDs.
        validation = ordered[:val_per_task]
        training = ordered[val_per_task : val_per_task + train_per_task]
        tasks.append(
            {
                "dataset": name,
                "available_episodes": len(eligible[name]),
                "train": sorted(training, key=lambda row: row["episode_index"]),
                "validation": sorted(validation, key=lambda row: row["episode_index"]),
            }
        )
    totals = {}
    for split in ("train", "validation"):
        rows = [row for task in tasks for row in task[split]]
        totals[split] = {
            "episodes": len(rows),
            "frames": sum(row["length"] for row in rows),
            "unpadded_window_starts": sum(row["length"] - minimum_frames + 1 for row in rows),
        }
    return {
        "version": 1,
        "seed": seed,
        "task_count": task_count,
        "train_per_task": train_per_task,
        "val_per_task": val_per_task,
        "minimum_frames": minimum_frames,
        "selection": "uniform task directories, uniform whole episodes within each task",
        "scope": "held-out episodes within seen tasks; not held-out scenes or acquisition groups",
        "source_task_count": len(population),
        "eligible_task_count": len(eligible),
        "excluded_tasks": excluded,
        "totals": totals,
        "tasks": tasks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-count", type=int, default=100)
    parser.add_argument("--train-per-task", type=int, default=20)
    parser.add_argument("--val-per-task", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace frozen split: {args.output}")
    manifest = select_split(
        read_population(args.data_root), seed=args.seed, task_count=args.task_count,
        train_per_task=args.train_per_task, val_per_task=args.val_per_task,
    )
    manifest["source_root"] = str(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "totals": manifest["totals"]}))


if __name__ == "__main__":
    main()
