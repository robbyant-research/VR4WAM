# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Per-episode JSONL records: durable append, resume, per-node summary and cross-node aggregation.

One JSON object per line and per finished episode. ``status`` is ``ok`` (the episode ran to success or
to its step budget) or ``error`` (an exception; the unit is retried and never counted). Every record
carries the run ``identity`` digest (checkpoint, normalization stats, task, protocol), so results of
two checkpoints or protocols are never stitched; the eval-code digest is provenance only.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

from . import protocol

SCHEMA = 1


def append_record(path: Path, record: dict) -> None:
    """Append one line and fsync it, so a killed worker loses at most the episode in flight."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read_records(paths) -> tuple[list[dict], int]:
    """All parseable records of ``paths`` (files or directories of ``*.jsonl``) and the skipped-line count.

    A torn last line (worker killed mid-write) is skipped, never fatal.
    """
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
    """Fail closed if any record belongs to a different checkpoint, stats file, task or protocol."""
    foreign = sorted({r.get("identity") for r in records} - {identity_digest}, key=str)
    if foreign:
        raise ValueError(f"records from another run identity {foreign} (current {identity_digest}); "
                         "use a fresh result prefix instead of stitching")


def completed(records) -> dict[str, dict]:
    """First ``ok`` record per unit key, by finish time (duplicates are reported, never double counted)."""
    done: dict[str, dict] = {}
    for record in sorted((r for r in records if r.get("status") == "ok"),
                         key=lambda r: (r.get("finished_unix", 0.0), r["unit"])):
        done.setdefault(record["unit"], record)
    return done


def pending_units(units, records) -> list:
    done = completed(records)
    return [unit for unit in units if unit.key not in done]


def summarize(units, records) -> dict:
    """Success counts per (task, seed) over the given units, with coverage and error counts."""
    done = completed(records)
    expected = {unit.key for unit in units}
    per = defaultdict(lambda: {"episodes": 0, "successes": 0, "expected": 0})
    for unit in units:
        per[(unit.task, unit.seed)]["expected"] += 1
        record = done.get(unit.key)
        if record is not None:
            per[(unit.task, unit.seed)]["episodes"] += 1
            per[(unit.task, unit.seed)]["successes"] += int(bool(record["success"]))
    errors = defaultdict(int)
    for record in records:
        if record.get("status") == "error" and record["unit"] in expected and record["unit"] not in done:
            errors[record["unit"]] += 1
    episodes = sum(v["episodes"] for v in per.values())
    return {
        "expected_episodes": len(expected), "episodes": episodes,
        "successes": sum(v["successes"] for v in per.values()),
        "complete": episodes == len(expected),
        "missing": sorted(expected - set(done)),
        "unresolved_errors": dict(sorted(errors.items())),
        "duplicate_ok_records": sum(1 for r in records if r.get("status") == "ok") - len(done),
        "per_task_seed": {f"{task}/{seed}": value for (task, seed), value in sorted(per.items())},
    }


def aggregate(records) -> dict:
    """Cosmos-style table: per-task success per seed (out of 50), mean over seeds, average over tasks."""
    units = protocol.all_units()
    summary = summarize(units, records)
    table, per_seed_rates = {}, {seed: [] for seed in protocol.SEEDS}
    for task in protocol.TASKS:
        row = {}
        for seed in protocol.SEEDS:
            cell = summary["per_task_seed"][f"{task}/{seed}"]
            rate = cell["successes"] / cell["episodes"] if cell["episodes"] else None
            row[str(seed)] = {**cell, "rate": rate}
            if rate is not None and cell["episodes"] == cell["expected"]:
                per_seed_rates[seed].append(rate)
        rates = [row[str(s)]["rate"] for s in protocol.SEEDS]
        full = all(row[str(s)]["episodes"] == row[str(s)]["expected"] for s in protocol.SEEDS)
        row["mean"] = sum(rates) / len(rates) if full else None
        table[task] = row
    seed_average = {str(seed): (sum(v) / len(v) if len(v) == len(protocol.TASKS) else None)
                    for seed, v in per_seed_rates.items()}
    complete_seeds = [v for v in seed_average.values() if v is not None]
    mean = sum(complete_seeds) / len(complete_seeds) if len(complete_seeds) == len(protocol.SEEDS) else None
    sd = None
    if mean is not None:
        sd = (sum((v - mean) ** 2 for v in complete_seeds) / (len(complete_seeds) - 1)) ** 0.5
    return {"protocol": protocol.PROTOCOL_NAME, "complete": summary["complete"],
            "episodes": summary["episodes"], "expected_episodes": summary["expected_episodes"],
            "successes": summary["successes"], "average_success": mean, "seed_sd": sd,
            "per_seed_average": seed_average, "per_task": table, "missing": summary["missing"],
            "unresolved_errors": summary["unresolved_errors"],
            "duplicate_ok_records": summary["duplicate_ok_records"]}
