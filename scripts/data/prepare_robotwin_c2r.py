#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Prepare clean EEF metadata/statistics on CPU, before allocating training GPUs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vr4wam.datasets.lerobot.robotwin_c2r import EEF_PROTOCOL, audit_manifest, eef_task_name


def check_episode_labels(entries) -> int:
    """Every episode: finite labels, action[t] == state[t+1] and unit quaternions; returns the count."""
    import numpy as np
    import pyarrow.parquet as pq

    count = 0
    for entry in entries:
        root = Path(entry["path"])
        info = json.loads((root / "meta/info.json").read_text())
        for episode in range(info["total_episodes"]):
            path = root / info["data_path"].format(
                episode_index=episode, episode_chunk=episode // info["chunks_size"]
            )
            data = pq.read_table(path, columns=["action", "observation.state"]).to_pydict()
            action, state = np.asarray(data["action"]), np.asarray(data["observation.state"])
            if not np.isfinite(action).all() or not np.isfinite(state).all():
                raise ValueError(f"Non-finite labels: {path}")
            if not np.allclose(action[:-1], state[1:], atol=1e-6, rtol=0):
                raise ValueError(f"Action/next-state alignment differs: {path}")
            for value in (action, state):
                for offset in (3, 11):
                    if not np.allclose(np.linalg.norm(value[:, offset:offset + 4], axis=1), 1, atol=1e-3):
                        raise ValueError(f"Non-unit quaternion: {path}")
            count += 1
    return count


def prepare_manifest(clean_root, *, source_reference, quaternion_order, camera_type,
                     task_list, output_dir, verify_labels=True):
    import yaml

    clean_root, output_dir = Path(clean_root).resolve(), Path(output_dir).resolve()
    roots = sorted(clean_root.glob("*/meta/info.json"))
    entries = [{"task_name": eef_task_name(p.parent.parent.name),
                "path": str(p.parent.parent)} for p in roots]
    expected = set(yaml.safe_load(Path(task_list).read_text()))
    if len(expected) != 50 or {e["task_name"] for e in entries} != expected:
        raise ValueError("Clean exports must exactly cover the 50 evaluation tasks")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "shared_manifest_path": str(output_dir / "clean_manifest.json"),
        "protocol": EEF_PROTOCOL, "train_condition": "clean",
        "action_representation": "eef16", "quaternion_order": quaternion_order,
        "source_reference": source_reference, "camera_type": camera_type,
        "action_label_definition": "exported action[t] = observation.state[t+1]; no extra shift",
        "datasets": entries,
    }
    if verify_labels:
        count = check_episode_labels(entries)
        manifest["label_check"] = {"episodes": count, "next_state_atol": 1e-6,
                                   "quaternion_order_evidence": "operator_supplied_not_inferred"}
    path = output_dir / "clean_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    report = audit_manifest(path, check_files=True)
    (output_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", type=Path, required=True)
    parser.add_argument("--source-reference", required=True)
    parser.add_argument("--quaternion-order", choices=["wxyz", "xyzw"], required=True)
    parser.add_argument("--camera-type", choices=["D435", "Large_D435"], required=True)
    parser.add_argument("--task-list", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-stats", action="store_true",
                        help="also fit dataset_stats.json (absolute end-effector actions) into --output-dir")
    args = parser.parse_args()
    path = prepare_manifest(
        args.clean_root, source_reference=args.source_reference,
        quaternion_order=args.quaternion_order, camera_type=args.camera_type,
        task_list=args.task_list, output_dir=args.output_dir,
    )
    if args.fit_stats:
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate
        from vr4wam.utils import misc

        misc.register_work_dir(args.output_dir.resolve())
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
            cfg = compose(config_name="train", overrides=[
                "benchmark=robotwin", f"data.train.clean_manifest={path.resolve()}",
                "data.train.pretrained_norm_stats=null",
            ])
        instantiate(cfg.data.train)
    print(path)


if __name__ == "__main__":
    main()
