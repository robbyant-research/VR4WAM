#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Aggregate RoboCasa eval records of all nodes: per-task success per seed and the seed-averaged mean.

Input: node result directories (``node1`` .. ``node4``) or their parent. All nodes must share one
run identity. The headline number is the Cosmos one: success per (task, seed) over 50 episodes, the mean
over the 24 tasks per seed, then the mean (and sample SD, n=3) over seeds 195/196/197. Incomplete
coverage is reported, never filled in.

usage: aggregate.py <results dir or node dirs ...> [--json out.json] [--markdown out.md]
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run by path: resolve the relative imports against this code root (PEP 366)
    sys.path[0:1] = [str(Path(__file__).resolve().parents[2])]
    __package__ = "benchmarks.robocasa"

import argparse
import json

from . import protocol, records


def node_dirs(paths) -> list[Path]:
    found = []
    for path in map(Path, paths):
        if (path / "identity.json").exists():
            found.append(path)
        else:
            found.extend(sorted(p for p in path.glob("node*") if (p / "identity.json").exists()))
    if not found:
        raise SystemExit(f"no node result directories (with identity.json) under {list(map(str, paths))}")
    return found


def load(paths) -> tuple[dict, list[dict], list[Path]]:
    nodes = node_dirs(paths)
    identities = {json.loads((node / "identity.json").read_text())["digest"]: node for node in nodes}
    if len(identities) != 1:
        raise SystemExit(f"nodes hold different run identities: { {k: str(v) for k, v in identities.items()} }")
    identity = json.loads((nodes[0] / "identity.json").read_text())
    recs, skipped = records.read_records([node / "records" for node in nodes])
    records.check_identity(recs, identity["digest"])
    if skipped:
        print(f"note: skipped {skipped} unparseable record lines", file=sys.stderr)
    return identity, recs, nodes


def percent(value) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def markdown(result: dict, identity: dict) -> str:
    seeds = [str(s) for s in protocol.SEEDS]
    lines = [f"RoboCasa ({protocol.PROTOCOL_NAME}), {identity.get('sink', '?')}: "
             f"{result['episodes']}/{result['expected_episodes']} episodes, "
             f"render {identity.get('render_backend', '?')}",
             "", "| Task | " + " | ".join(f"seed {s}" for s in seeds) + " | Mean (%) |",
             "|---|" + "---|" * (len(seeds) + 1)]
    for task in protocol.TASKS:
        row = result["per_task"][task]
        cells = [f"{row[s]['successes']}/{row[s]['episodes']}" for s in seeds]
        lines.append(f"| {task} | " + " | ".join(cells) + f" | {percent(row['mean'])} |")
    averages = [percent(result["per_seed_average"][s]) for s in seeds]
    lines.append("| Average (%) | " + " | ".join(averages) + f" | {percent(result['average_success'])} |")
    if result["seed_sd"] is not None:
        lines += ["", f"Mean over seeds {percent(result['average_success'])} %, sample SD "
                      f"{100 * result['seed_sd']:.1f} points (n=3 seeds, one checkpoint)."]
    if not result["complete"]:
        lines += ["", f"INCOMPLETE: {len(result['missing'])} episodes have no ok record; averages are only "
                      "reported for complete (task, seed) cells."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()
    identity, recs, nodes = load(args.paths)
    result = records.aggregate(recs)
    result["identity"] = identity["digest"]
    result["nodes"] = [str(node) for node in nodes]
    text = markdown(result, identity)
    print(text, end="")
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    if args.markdown is not None:
        args.markdown.write_text(text)
    return 0 if result["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
