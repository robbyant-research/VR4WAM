# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Per-episode JSONL records: durable append, resume, per-node summary and cross-node aggregation."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

from . import protocol

SCHEMA = 1


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read_records(paths) -> tuple[list[dict], int]:
    files: list[Path] = []
    for path in map(Path, paths):
        if path.is_dir():
            files.extend(sorted(path.rglob("*.jsonl")))
        elif path.exists():
            files.append(path)
    records, skipped = [], 0
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if isinstance(record, dict) and "unit" in record:
                records.append(record)
            else:
                skipped += 1
    return records, skipped


def check_identity(records, identity_digest: str) -> None:
    foreign = sorted({r.get("identity") for r in records} - {identity_digest}, key=str)
    if foreign:
        raise ValueError(
            f"records from another run identity {foreign} (current {identity_digest}); "
            "use a new results directory"
        )


def completed(records) -> dict[str, dict]:
    done: dict[str, dict] = {}
    for record in sorted(
        (r for r in records if r.get("status") == "ok"),
        key=lambda r: (r.get("finished_unix", 0.0), r["unit"]),
    ):
        done.setdefault(record["unit"], record)
    return done


def pending_units(units, records) -> list:
    done = completed(records)
    return [unit for unit in units if unit.key not in done]


def summarize(units, records) -> dict:
    done = completed(records)
    expected = {unit.key for unit in units}
    per = defaultdict(lambda: {"episodes": 0, "successes": 0, "expected": 0})
    for unit in units:
        per[unit.task]["expected"] += 1
        record = done.get(unit.key)
        if record is not None:
            per[unit.task]["episodes"] += 1
            per[unit.task]["successes"] += int(bool(record["success"]))
    errors = defaultdict(int)
    for record in records:
        if record.get("status") == "error" and record["unit"] in expected and record["unit"] not in done:
            errors[record["unit"]] += 1
    episodes = sum(v["episodes"] for v in per.values())
    return {
        "expected_episodes": len(expected),
        "episodes": episodes,
        "successes": sum(v["successes"] for v in per.values()),
        "complete": episodes == len(expected),
        "missing": sorted(expected - set(done)),
        "unresolved_errors": dict(sorted(errors.items())),
        "duplicate_ok_records": sum(1 for r in records if r.get("status") == "ok") - len(done),
        "per_task": {task: value for task, value in sorted(per.items())},
    }


def aggregate(records, *, episodes_per_task: int = protocol.NUM_TRIALS_PER_TASK) -> dict:
    """Success rate per task over its episodes, and the plain mean over the 24 tasks."""
    units = protocol.all_units(episodes_per_task=episodes_per_task)
    summary = summarize(units, records)
    table = {}
    task_rates = []
    for task in protocol.TASKS:
        cell = summary["per_task"][task]
        rate = cell["successes"] / cell["episodes"] if cell["episodes"] else None
        full = cell["episodes"] == cell["expected"]
        table[task] = {**cell, "rate": rate, "complete": full}
        if full and rate is not None:
            task_rates.append(rate)
    average_success = (sum(task_rates) / len(task_rates)) if len(task_rates) == len(protocol.TASKS) else None
    return {
        "protocol": protocol.PROTOCOL_NAME,
        "complete": summary["complete"],
        "episodes": summary["episodes"],
        "expected_episodes": summary["expected_episodes"],
        "successes": summary["successes"],
        "average_success": average_success,
        "per_task": table,
        "missing": summary["missing"],
        "unresolved_errors": summary["unresolved_errors"],
        "duplicate_ok_records": summary["duplicate_ok_records"],
    }
