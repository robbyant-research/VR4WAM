# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARIZER_PATH = REPO_ROOT / "benchmarks" / "robotwin" / "summarize_results.py"


def _load_summarizer_module():
    spec = importlib.util.spec_from_file_location("robotwin_summarizer", SUMMARIZER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_summary(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "per_task": rows,
        "overall": {
            "clean_mean_success_rate": 0.0,
            "random_mean_success_rate": 0.0,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_run_dir_merges_shards_and_recomputes_task_weighted_overall(
    tmp_path: Path,
) -> None:
    summarizer = _load_summarizer_module()
    _write_summary(
        tmp_path / "shard0" / "summary.json",
        [
            {
                "task_name": "task_a",
                "clean_success_rate": 0.5,
                "random_success_rate": 0.7,
            }
        ],
    )
    _write_summary(
        tmp_path / "shard1" / "summary.json",
        [
            {
                "task_name": "task_b",
                "clean_success_rate": 0.8,
                "random_success_rate": 0.9,
            },
            {
                "task_name": "task_c",
                "clean_success_rate": 1.0,
                "random_success_rate": 0.8,
            },
        ],
    )

    run = summarizer.load_run_dir(
        tmp_path,
        expected_tasks=3,
        expected_shards=2,
        require_complete=True,
    )

    assert run is not None
    assert set(run["per_task"]) == {"task_a", "task_b", "task_c"}
    assert run["overall"]["clean"] == pytest.approx((50.0 + 80.0 + 100.0) / 3)
    assert run["overall"]["random"] == pytest.approx((70.0 + 90.0 + 80.0) / 3)


def test_load_run_dir_rejects_missing_shard_summary(tmp_path: Path) -> None:
    summarizer = _load_summarizer_module()
    _write_summary(
        tmp_path / "shard0" / "summary.json",
        [{"task_name": "task_a", "clean_success_rate": 1.0, "random_success_rate": 1.0}],
    )
    (tmp_path / "shard1").mkdir()

    with pytest.raises(ValueError, match="missing shard summaries"):
        summarizer.load_run_dir(tmp_path, expected_shards=2)


def test_load_run_dir_rejects_duplicate_tasks_across_shards(tmp_path: Path) -> None:
    summarizer = _load_summarizer_module()
    row = {"task_name": "task_a", "clean_success_rate": 1.0, "random_success_rate": 1.0}
    _write_summary(tmp_path / "shard0" / "summary.json", [row])
    _write_summary(tmp_path / "shard1" / "summary.json", [row])

    with pytest.raises(ValueError, match="multiple shard summaries"):
        summarizer.load_run_dir(tmp_path, expected_shards=2)


def test_load_run_dir_rejects_incomplete_task_values(tmp_path: Path) -> None:
    summarizer = _load_summarizer_module()
    _write_summary(
        tmp_path / "summary.json",
        [{"task_name": "task_a", "clean_success_rate": 1.0, "random_success_rate": None}],
    )

    with pytest.raises(ValueError, match="incomplete clean/random"):
        summarizer.load_run_dir(tmp_path, expected_tasks=1, require_complete=True)
