#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Fit the RoboTwin normalization of ``benchmark=robotwin_finetune`` (relative canonical end-effector actions).

Composes the benchmark with no stats, so ``RobotVideoDataset`` fits them on the clean demonstrations after
``EEF16ToRelativeCanonical`` (per-step action q01/q99, global state), and copies ``dataset_stats.json`` with its
``.c2r.json`` contract (which records the action convention) to the path the benchmark reads. An existing output
with the same contract is reused.

    python scripts/data/fit_robotwin_relative_stats.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

for _key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK",
             "ROLE_RANK", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE"):
    os.environ.pop(_key, None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="robotwin_finetune", help="a benchmark with relative canonical actions")
    parser.add_argument("--output", type=Path, default=None,
                        help="dataset_stats.json to write (default: the benchmark's data.train.pretrained_norm_stats)")
    args = parser.parse_args()

    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    from vr4wam.datasets.lerobot.robotwin_c2r import audit_manifest, stats_contract
    from vr4wam.utils import misc

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        configured = compose(config_name="train", overrides=[f"benchmark={args.benchmark}"])
        cfg = compose(config_name="train", overrides=[f"benchmark={args.benchmark}", "data.train.pretrained_norm_stats=null"])
    if args.output is None:
        args.output = ROOT / str(configured.data.train.pretrained_norm_stats)
    if cfg.data.train.get("action_convention") != "relative_canonical":
        raise ValueError("This fit is for the relative canonical EEF convention only")
    contract = stats_contract(audit_manifest(cfg.data.train.clean_manifest), "relative_canonical")
    sidecar = Path(str(args.output) + ".c2r.json")
    if args.output.is_file() and sidecar.is_file():
        if json.loads(sidecar.read_text()) != contract:
            raise ValueError(f"{args.output} exists with a different contract")
        print("RELCANON_STATS_REUSED", args.output, flush=True)
        return 0
    work = Path(tempfile.mkdtemp(prefix="relcanon-stats-"))
    misc.register_work_dir(work)
    instantiate(cfg.data.train)
    if json.loads((work / "dataset_stats.json.c2r.json").read_text()) != contract:
        raise ValueError("Fitted stats carry an unexpected contract")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, target in (("dataset_stats.json", args.output), ("dataset_stats.json.c2r.json", sidecar)):
        shutil.copyfile(work / name, f"{target}.partial")
        Path(f"{target}.partial").replace(target)
    stats = json.loads(args.output.read_text())
    action = stats["action"]["default"]
    print("RELCANON_STATS_OK", args.output, "stepwise_q01", len(action["stepwise_q01"]), "x",
          len(action["stepwise_q01"][0]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
