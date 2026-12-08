#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboTwin eval summarizer — per-subtask reading + aggregation across runs.

The manager (run_robotwin_manager.py) already writes, per eval run:
    summary.json  -> {"per_task": [{task_name, clean_success_rate, random_success_rate}, ...],
                      "overall":  {clean_mean_success_rate, random_mean_success_rate}}
    summary.csv   -> task_name, clean_success_rate, random_success_rate  (+ __overall__ row)

This tool adds two views on top of those:

  --run <dir>       Pretty-print ONE run's per-subtask table, sorted hardest-first
                    (lowest success = most resolvable headroom), + overall. The run
                    may be one summary.json or numbered shard0/.../shardN directories;
                    sharded overall metrics are recomputed across tasks, not shard means.

  --collect <dir>   Aggregate several runs (for example a baseline and the models compared with it)
                    into one table. Each immediate subdir of <dir> that contains a
                    summary.json, or a complete numbered shard set, is one run (labelled
                    by that subdir name = the eval tag).
                    Emits:
                      - <out>_wide.csv : rows = 50 subtasks, cols = runs, value = metric;
                                         + delta-vs-baseline cols; sorted by baseline ascending.
                      - <out>_long.csv : tidy (cell = run tag, subtask, clean, random, mean).
                    Any structure in the tag naming (e.g. <teacher>_<coupling>_<step>) is
                    decoded downstream — this tool keeps run tags opaque.

Metric (--metric): clean | random | mean(default). RoboTwin paper protocol = unseen/randomized;
`mean` averages the clean+random phases per subtask. Success rates are read as written by the
manager (fraction in [0,1] or percent — auto-detected and normalised to percent for display).

stdlib only (runs locally for analysis; no pandas dependency).
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional


def _pct(x):
    """Normalise a success rate to percent for display (accept fraction or percent or None)."""
    if x is None:
        return None
    x = float(x)
    if x <= 1.0:  # stored as fraction
        x *= 100.0
    return x


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def load_run(summary_json: Path) -> dict:
    """Parse one run's summary.json into {per_task:{task:{clean,random,mean}}, overall:{...}}."""
    data = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    per_task = {}
    for row in data.get("per_task", []):
        t = row["task_name"]
        if t in per_task:
            raise ValueError(f"duplicate task {t!r} in {summary_json}")
        c = _pct(row.get("clean_success_rate"))
        r = _pct(row.get("random_success_rate"))
        per_task[t] = {"clean": c, "random": r, "mean": _mean([c, r])}
    overall = _overall_from_tasks(per_task)
    return {"per_task": per_task, "overall": overall}


def _overall_from_tasks(per_task: dict) -> dict:
    overall = {
        "clean": _mean([row["clean"] for row in per_task.values()]),
        "random": _mean([row["random"] for row in per_task.values()]),
    }
    overall["mean"] = _mean([overall["clean"], overall["random"]])
    return overall


def _summary_paths(d: Path, *, expected_shards: int = 0) -> list[Path]:
    """Resolve one direct summary or a complete set of numbered shard summaries."""
    direct = d / "summary.json"
    if direct.is_file():
        if expected_shards not in (0, 1):
            raise ValueError(
                f"expected {expected_shards} shards under {d}, found one direct summary"
            )
        return [direct]

    shard_dirs = []
    for child in d.iterdir() if d.is_dir() else ():
        match = re.fullmatch(r"shard(\d+)", child.name)
        if child.is_dir() and match:
            shard_dirs.append((int(match.group(1)), child))
    if shard_dirs:
        shard_dirs.sort()
        indices = [index for index, _ in shard_dirs]
        required_count = expected_shards or (max(indices) + 1)
        expected_indices = list(range(required_count))
        if indices != expected_indices:
            raise ValueError(
                f"incomplete shard directories under {d}: found={indices}, "
                f"expected={expected_indices}"
            )
        missing = [
            child / "summary.json"
            for _, child in shard_dirs
            if not (child / "summary.json").is_file()
        ]
        if missing:
            raise ValueError(f"missing shard summaries: {missing}")
        return [child / "summary.json" for _, child in shard_dirs]

    cands = sorted(d.rglob("summary.json")) if d.is_dir() else []
    if len(cands) > 1:
        raise ValueError(f"ambiguous non-sharded summaries under {d}: {cands}")
    return cands


def load_run_dir(
    run_dir: Path,
    *,
    expected_tasks: int = 0,
    expected_shards: int = 0,
    require_complete: bool = False,
) -> Optional[dict]:
    summaries = _summary_paths(run_dir, expected_shards=expected_shards)
    if not summaries:
        return None

    per_task = {}
    for summary in summaries:
        part = load_run(summary)
        duplicates = sorted(set(per_task).intersection(part["per_task"]))
        if duplicates:
            raise ValueError(f"tasks appear in multiple shard summaries: {duplicates}")
        per_task.update(part["per_task"])

    if expected_tasks and len(per_task) != expected_tasks:
        raise ValueError(
            f"expected {expected_tasks} tasks under {run_dir}, found {len(per_task)}"
        )
    if require_complete:
        incomplete = sorted(
            task
            for task, row in per_task.items()
            if row["clean"] is None or row["random"] is None
        )
        if incomplete:
            raise ValueError(f"tasks with incomplete clean/random results: {incomplete}")

    return {
        "per_task": per_task,
        "overall": _overall_from_tasks(per_task),
        "summary_paths": summaries,
    }


def _fmt(x):
    return "  --  " if x is None else f"{x:6.2f}"


def cmd_run(args):
    run = load_run_dir(
        Path(args.run),
        expected_tasks=args.expected_tasks,
        expected_shards=args.expected_shards,
        require_complete=args.require_complete,
    )
    if run is None:
        sys.exit(f"no summary.json under {args.run}")
    metric = args.metric
    rows = [(t, v[metric]) for t, v in run["per_task"].items()]
    # hardest first (None sorts last)
    rows.sort(key=lambda kv: (kv[1] is None, kv[1] if kv[1] is not None else 0.0))
    print(f"\n=== {args.run} ({len(run['summary_paths'])} summary file(s)) ===")
    print(f"{'subtask':32s} {'clean':>7} {'random':>7} {'mean':>7}")
    print("-" * 58)
    for t, _ in rows:
        v = run["per_task"][t]
        print(f"{t:32s} {_fmt(v['clean']):>7} {_fmt(v['random']):>7} {_fmt(v['mean']):>7}")
    ov = run["overall"]
    print("-" * 58)
    print(f"{'OVERALL':32s} {_fmt(ov['clean']):>7} {_fmt(ov['random']):>7} {_fmt(ov['mean']):>7}")
    print(f"\n(metric for sorting = {metric}; hardest subtasks first = most resolvable headroom)")


def cmd_collect(args):
    root = Path(args.collect)
    cells = {}  # tag -> run dict
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        run = load_run_dir(
            sub,
            expected_tasks=args.expected_tasks,
            expected_shards=args.expected_shards,
            require_complete=args.require_complete,
        )
        if run is not None:
            cells[sub.name] = run
    if not cells:
        sys.exit(f"no runs (subdir with summary.json) found under {root}")

    tags = list(cells.keys())
    baseline = args.baseline if args.baseline in cells else None
    if args.baseline and baseline is None:
        print(f"WARNING: baseline '{args.baseline}' not among runs {tags}; skipping deltas", file=sys.stderr)
    # union of all subtasks, ordered by baseline ascending (hardest first) if baseline present
    all_tasks = sorted({t for c in cells.values() for t in c["per_task"]})
    m = args.metric
    if baseline:
        bt = cells[baseline]["per_task"]
        all_tasks.sort(key=lambda t: (bt.get(t, {}).get(m) is None, bt.get(t, {}).get(m) or 0.0))

    out = args.out or str(root / "cross_cell")
    # wide: subtask x run (+ delta vs baseline)
    wide_path = f"{out}_wide.csv"
    with open(wide_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["subtask"] + tags + ([f"d({t})" for t in tags if t != baseline] if baseline else [])
        w.writerow(header)
        for task in all_tasks + ["__overall__"]:
            def val(tag):
                src = cells[tag]["overall"] if task == "__overall__" else cells[tag]["per_task"].get(task, {})
                return src.get(m)
            row = [task] + [("" if val(t) is None else f"{val(t):.2f}") for t in tags]
            if baseline:
                bv = val(baseline)
                for t in tags:
                    if t == baseline:
                        continue
                    tv = val(t)
                    row.append("" if (tv is None or bv is None) else f"{tv - bv:+.2f}")
            w.writerow(row)
    # long/tidy: run tag (column 'cell'), subtask, clean, random, mean
    long_path = f"{out}_long.csv"
    with open(long_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cell", "subtask", "clean", "random", "mean"])
        for tag in tags:
            for task, v in cells[tag]["per_task"].items():
                w.writerow([tag, task,
                            "" if v["clean"] is None else f"{v['clean']:.4f}",
                            "" if v["random"] is None else f"{v['random']:.4f}",
                            "" if v["mean"] is None else f"{v['mean']:.4f}"])

    # console print (wide, metric)
    print(f"\n=== across runs ({m}) — {len(cells)} runs, {len(all_tasks)} subtasks; baseline={baseline} ===")
    print(f"{'subtask':28s} " + " ".join(f"{t[:12]:>12}" for t in tags))
    print("-" * (28 + 13 * len(tags)))
    for task in all_tasks + ["__overall__"]:
        def val(tag):
            src = cells[tag]["overall"] if task == "__overall__" else cells[tag]["per_task"].get(task, {})
            return src.get(m)
        cellstr = " ".join(f"{(_fmt(val(t))):>12}" for t in tags)
        print(f"{task:28s} {cellstr}")
    print(f"\nwrote: {wide_path}\n       {long_path}")
    print("long CSV is the tidy input for per-subtask statistics (one row per run tag and subtask)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="one eval run dir (contains summary.json) -> per-subtask table")
    g.add_argument("--collect", help="dir whose immediate subdirs are runs (each with summary.json) -> one table across runs")
    ap.add_argument("--metric", choices=["clean", "random", "mean"], default="mean")
    ap.add_argument("--baseline", default="", help="(collect) run tag to use as the baseline for deltas + hard-first sort")
    ap.add_argument("--out", default="", help="(collect) output CSV prefix (default <collect>/cross_cell)")
    ap.add_argument("--expected-tasks", type=int, default=0, help="fail unless each run has exactly N unique tasks")
    ap.add_argument("--expected-shards", type=int, default=0, help="fail unless numbered shard0..N-1 summaries are complete")
    ap.add_argument("--require-complete", action="store_true", help="fail if any task lacks clean or random success")
    args = ap.parse_args()
    if args.run:
        cmd_run(args)
    else:
        cmd_collect(args)


if __name__ == "__main__":
    main()
