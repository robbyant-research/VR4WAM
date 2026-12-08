#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Aggregate RoboCasa-GR1 eval records of all bins: success per task and the mean over the 24 tasks.

Input: bin result directories (``node1`` .. ``node4``) or their parent. All bins must share one run identity.
The average is reported only when every task has all its episodes.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path[0:1] = [str(Path(__file__).resolve().parents[2])]
    __package__ = "benchmarks.robocasa_gr1"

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
    ep_per_task = identity.get("protocol", {}).get("episodes_per_task", protocol.NUM_TRIALS_PER_TASK)
    lines = [
        f"RoboCasa-GR1 ({protocol.PROTOCOL_NAME}), {identity.get('sink', '?')}: "
        f"{result['episodes']}/{result['expected_episodes']} episodes ({ep_per_task}/task), "
        f"render {identity.get('render_backend', '?')}",
        "",
        "| Task | Success | SR (%) |",
        "|---|---:|---:|",
    ]
    for task in protocol.TASKS:
        row = result["per_task"][task]
        lines.append(f"| {task} | {row['successes']}/{row['episodes']} | {percent(row['rate'])} |")
    lines.append(
        f"| Average (24 tasks) | {result['successes']}/{result['episodes']} | "
        f"{percent(result['average_success'])} |"
    )
    if not result["complete"]:
        lines += [
            "",
            f"INCOMPLETE: {len(result['missing'])} episodes have no ok record; the average is reported "
            "only when all 24 tasks are complete.",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()
    identity, recs, nodes = load(args.paths)
    ep_per_task = int(identity.get("protocol", {}).get("episodes_per_task", protocol.NUM_TRIALS_PER_TASK))
    result = records.aggregate(recs, episodes_per_task=ep_per_task)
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
