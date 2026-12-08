#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Freeze reviewed held-out task IDs before reading any model results."""

import argparse
import json
from pathlib import Path

from build_agibot_split import read_population

from vr4wam.research.agibot_unseen_protocol import build_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_split(
        read_population(args.data_root), json.loads(args.training_manifest.read_text()),
        json.loads(args.selection.read_text()),
    )
    manifest["source_root"] = str(args.data_root)
    for task in manifest["tasks"]:
        directory = args.data_root / task["dataset"]
        info = json.loads((directory / "meta/info.json").read_text())
        if float(info["fps"]) != 30:
            raise ValueError(f"Unexpected FPS: {directory}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "totals": manifest["totals"],
                      "windows": len(manifest["panels"])}))


if __name__ == "__main__":
    main()
