# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU-only tests for the frozen AgiBot split."""

import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "agibot_split", Path(__file__).parents[2] / "scripts/data/build_agibot_split.py"
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def population(task_count=110, episodes_per_task=30):
    return {
        f"task_{task}": [
            {"episode_index": i, "length": 100 + i, "tasks": [f"task {task}"], "skills": []}
            for i in range(episodes_per_task)
        ]
        for task in range(task_count)
    }


class AgibotSplitTests(unittest.TestCase):
    def test_scale_split_has_exact_disjoint_whole_episode_counts(self):
        result = study.select_split(population(101, 525), train_per_task=500, val_per_task=20)
        self.assertEqual(result["totals"]["train"]["episodes"], 50000)
        self.assertEqual(result["totals"]["validation"]["episodes"], 2000)
        for task in result["tasks"]:
            train = {row["episode_index"] for row in task["train"]}
            val = {row["episode_index"] for row in task["validation"]}
            self.assertEqual((len(train), len(val), len(train & val)), (500, 20, 0))

    def test_exact_counts_disjoint_and_reproducible(self):
        """Select 2000/500 whole episodes without touching the caller's RNG."""
        source = population()
        rng_state = random.getstate()
        result = study.select_split(source)
        reversed_source = {k: list(reversed(v)) for k, v in reversed(list(source.items()))}
        self.assertEqual(result, study.select_split(reversed_source))
        self.assertEqual(random.getstate(), rng_state)
        self.assertEqual(result["totals"]["train"]["episodes"], 2000)
        self.assertEqual(result["totals"]["validation"]["episodes"], 500)
        for task in result["tasks"]:
            train = {r["episode_index"] for r in task["train"]}
            val = {r["episode_index"] for r in task["validation"]}
            self.assertEqual((len(train), len(val), len(train & val)), (20, 5, 0))
        for split in ("train", "validation"):
            rows = [r for task in result["tasks"] for r in task[split]]
            self.assertEqual(result["totals"][split]["frames"], sum(r["length"] for r in rows))

    def test_validation_ids_survive_training_count_change(self):
        """Reserve validation before drawing training examples."""
        first = study.select_split(population(), train_per_task=10)
        second = study.select_split(population(), train_per_task=20)
        self.assertEqual(
            [(t["dataset"], t["validation"]) for t in first["tasks"]],
            [(t["dataset"], t["validation"]) for t in second["tasks"]],
        )

    def test_small_tasks_and_short_episodes_are_explicitly_excluded(self):
        """No padding-only episode silently enters the split."""
        source = population()
        source["tiny"] = [{"episode_index": 0, "length": 100}]
        source["short"] = [{"episode_index": i, "length": 32} for i in range(30)]
        result = study.select_split(source)
        self.assertEqual(result["excluded_tasks"]["tiny"]["eligible_episodes"], 1)
        self.assertEqual(result["excluded_tasks"]["short"]["eligible_episodes"], 0)
        with self.assertRaisesRegex(ValueError, "only 2 eligible"):
            study.select_split(population(task_count=2))

    def test_duplicate_episode_ids_are_rejected(self):
        """Repeated IDs cannot inflate the number of independent trajectories."""
        source = population()
        source["task_0"].append(dict(source["task_0"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate episode"):
            study.select_split(source)

    def test_metadata_reader_preserves_labels_and_rejects_duplicate_ids(self):
        """Read only metadata, retaining task/skill labels for coverage reports."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "task_1/meta/episodes.jsonl"
            path.parent.mkdir(parents=True)
            row = {"episode_index": 7, "length": 99, "tasks": ["pick"],
                   "action_config": [{"skill": "Pick"}, {"skill": "Pick"}]}
            path.write_text(json.dumps(row) + "\n")
            loaded = study.read_population(root)
            self.assertEqual(loaded["task_1"][0]["skills"], ["Pick"])
            path.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Invalid episode"):
                study.read_population(root)


if __name__ == "__main__":
    unittest.main()
