# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Clean-only RoboTwin data contract; the legacy mixed-data path is unchanged."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROTOCOL = "robotwin_c2r_joint14_v1"
EEF_PROTOCOL = "robotwin_c2r_eef26_v1"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
CLEAN_SUFFIXES = ("-demo_clean_collect_200-50", "-piper_clean_50-50")
RANDOMIZED_SUFFIX = "-aloha-agilex_randomized_500-1000"
# Training-set contracts of EEF manifests: C2R (the default) trains on clean only; Full adds the
# randomized demonstrations of every task. Joint14 manifests stay clean-only.
TRAIN_CONDITIONS = ("clean", "clean_and_randomized")


def eef_task_name(export_name: str, condition: str = "clean") -> str:
    if condition == "randomized":
        return export_name.removesuffix(RANDOMIZED_SUFFIX)
    for suffix in CLEAN_SUFFIXES:
        if export_name.endswith(suffix):
            return export_name.removesuffix(suffix)
    raise ValueError(f"{export_name}: expected a clean-50 export directory")


def audit_manifest(
    manifest_path: str | Path,
    *,
    expected_tasks: int = 50,
    episodes_per_task: int = 50,
    check_files: bool = False,
    randomized_episodes_per_task: int = 500,
) -> dict[str, Any]:
    """Validate a source-attested clean export, not infer clean IDs from row order.

    The source_reference is supplied by the data exporter/operator. Metadata
    checks cannot establish that an unlabelled mixed export contains clean data.
    Relative dataset paths are resolved against the manifest, not the process CWD.
    An EEF manifest may declare ``train_condition: clean_and_randomized``: one clean and one randomized dataset per task, each labelled with its
    ``condition`` and checked against its own export directory and episode count.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    eef = manifest.get("protocol") == EEF_PROTOCOL
    protocol = EEF_PROTOCOL if eef else PROTOCOL
    representation = "eef16" if eef else "joint14"
    raw_dim = 16 if eef else 14
    train_condition = manifest.get("train_condition")
    if not (eef and train_condition in TRAIN_CONDITIONS):
        train_condition = "clean"
    episodes_by_condition = {"clean": episodes_per_task}
    if train_condition == "clean_and_randomized":
        episodes_by_condition["randomized"] = randomized_episodes_per_task
    for key, expected in (
        ("protocol", protocol),
        ("train_condition", train_condition),
        ("action_representation", representation),
    ):
        if manifest.get(key) != expected:
            raise ValueError(f"C2R manifest requires {key}={expected!r}")
    if (
        not isinstance(manifest.get("source_reference"), str)
        or not manifest["source_reference"].strip()
    ):
        raise ValueError(
            "source_reference must identify the clean export/source mapping"
        )
    if (
        not isinstance(manifest.get("action_label_definition"), str)
        or not manifest["action_label_definition"].strip()
    ):
        raise ValueError(
            "Record the export's action/state time alignment in action_label_definition"
        )
    if manifest.get("camera_type") not in {"D435", "Large_D435"}:
        raise ValueError("Record camera_type as D435 or Large_D435 from the source")
    if eef and manifest.get("quaternion_order") not in {"wxyz", "xyzw"}:
        raise ValueError("Record the verified export quaternion_order; do not infer from dimension")

    entries = manifest.get("datasets", [])
    if len(entries) != expected_tasks * len(episodes_by_condition):
        if train_condition == "clean":
            raise ValueError(
                f"Expected {expected_tasks} per-task clean datasets, got {len(entries)}"
            )
        raise ValueError(
            f"Expected {expected_tasks} tasks x {sorted(episodes_by_condition)} datasets, "
            f"got {len(entries)}"
        )
    keys: set[tuple[str, str]] = set()
    paths: set[Path] = set()
    records = []
    for entry in entries:
        task_name = entry["task_name"]
        condition = entry.get("condition", "clean")
        if condition not in episodes_by_condition:
            raise ValueError(
                f"{task_name}: dataset condition {condition!r} is not part of {train_condition!r}"
            )
        root = Path(entry["path"]).expanduser()
        root = (manifest_path.parent / root).resolve()
        if not task_name or (task_name, condition) in keys or root in paths:
            raise ValueError(f"Duplicate/empty task or dataset: {task_name!r}, {root}")
        keys.add((task_name, condition))
        paths.add(root)
        if eef:
            if eef_task_name(root.name, condition) != task_name:
                kind = "clean-50" if condition == "clean" else "randomized-500"
                raise ValueError(f"{root}: expected the task's {kind} export directory")
            source = {"task_name": task_name, "train_condition": condition,
                      "action_representation": representation,
                      "source_reference": manifest["source_reference"]}
        else:
            source = json.loads((root / "meta/robotwin_source.json").read_text())
        for key, expected in (
            ("task_name", task_name),
            ("train_condition", condition),
            ("action_representation", representation),
        ):
            if source.get(key) != expected:
                raise ValueError(
                    f"{root}: export source {key} does not match {expected!r}"
                )
        if (
            not isinstance(source.get("source_reference"), str)
            or not source["source_reference"].strip()
        ):
            raise ValueError(f"{root}: export source_reference is missing")
        info = json.loads((root / "meta/info.json").read_text())
        expected_episodes = episodes_by_condition[condition]
        if info["total_episodes"] != expected_episodes:
            raise ValueError(
                f"{task_name}: expected {expected_episodes} {condition} episodes"
            )
        if info["fps"] != 50:
            raise ValueError(
                f"{task_name}: expected the existing 50 FPS RoboTwin contract"
            )
        for key in ("action", "observation.state"):
            if info["features"][key]["shape"] != [raw_dim]:
                raise ValueError(
                    f"{task_name}: {key} must be {representation}, not another export"
                )
        for camera in CAMERAS:
            feature = info["features"][f"observation.images.{camera}"]
            if feature["dtype"] != "video" or feature["shape"] != [3, 480, 640]:
                raise ValueError(f"{task_name}: {camera} must be 480x640 RGB video")
        episodes = [
            json.loads(line)
            for line in (root / "meta/episodes.jsonl").read_text().splitlines()
            if line.strip()
        ]
        indices = [row["episode_index"] for row in episodes]
        if sorted(indices) != list(range(expected_episodes)):
            raise ValueError(
                f"{task_name}: duplicate, missing or noncontiguous episode IDs"
            )
        if any(row["length"] < 33 for row in episodes):
            raise ValueError(f"{task_name}: an episode is shorter than the H33 window")
        if sum(row["length"] for row in episodes) != info["total_frames"]:
            raise ValueError(f"{task_name}: episode lengths do not match total_frames")
        if check_files:
            for index in indices:
                fields = {
                    "episode_index": index,
                    "episode_chunk": index // info["chunks_size"],
                }
                required = [root / info["data_path"].format(**fields)]
                required.extend(
                    root
                    / info["video_path"].format(
                        **fields, video_key=f"observation.images.{camera}"
                    )
                    for camera in CAMERAS
                )
                for path in required:
                    if not path.is_file() or path.stat().st_size == 0:
                        raise FileNotFoundError(
                            f"Missing/empty C2R episode artifact: {path}"
                        )
        record = {
            "task_name": task_name,
            "path": str(root),
            "episodes": len(episodes),
            "source_reference": source["source_reference"],
        }
        if train_condition != "clean":  # clean reports (and their stats contracts) stay unchanged
            record["condition"] = condition
        records.append(record)
    tasks = {task for task, _ in keys}
    if len(tasks) != expected_tasks or any(
        (task, condition) not in keys for task in tasks for condition in episodes_by_condition
    ):
        raise ValueError(f"Every task needs exactly one dataset per condition of {train_condition!r}")
    return {
        "protocol": protocol,
        "manifest_path": str(manifest_path),
        "source_reference": manifest["source_reference"],
        "action_label_definition": manifest["action_label_definition"],
        "camera_type": manifest["camera_type"],
        **({"quaternion_order": manifest["quaternion_order"]} if eef else {}),
        **({"train_condition": train_condition} if train_condition != "clean" else {}),
        "datasets": records,
        "total_tasks": len(tasks),
        "total_episodes": sum(record["episodes"] for record in records),
        "checks": "metadata_and_files" if check_files else "metadata_only",
        "source_attestation": "operator_supplied_not_inferred",
    }


def build_dataset(clean_manifest: str, dataset_dirs=None, **kwargs):
    """Use the established RGB/action pipeline with clean-only fitted statistics."""
    if dataset_dirs is not None:
        raise ValueError("C2R dataset_dirs come exclusively from clean_manifest")
    if kwargs.get("pretrained_norm_stats"):
        raise ValueError(
            "C2R fits train-only stats; do not load mixed RoboTwin statistics"
        )
    if not kwargs.get("is_training_set") or kwargs.get("val_set_proportion") != 0:
        raise ValueError("C2R uses all 50 clean demos/task; no implicit held-out split")
    if kwargs.get("episodes_per_task") is not None:
        raise ValueError("C2R uses the manifest's complete clean training set")
    if kwargs.get("base_dataset") is not None:
        raise ValueError(
            "C2R must load the clean export, not a replacement base_dataset"
        )
    report = audit_manifest(clean_manifest)
    from .robot_video_dataset import RobotVideoDataset

    dataset = RobotVideoDataset(
        dataset_dirs=[entry["path"] for entry in report["datasets"]], **kwargs
    )
    dataset.c2r_protocol = report
    from accelerate import PartialState

    from vr4wam.utils import misc

    if PartialState().is_main_process:
        output = Path(misc.get_work_dir()) / "robotwin_c2r_protocol.json"
        output.write_text(json.dumps(report, indent=2) + "\n")
    return dataset


ACTION_CONVENTIONS = ("absolute", "relative_canonical")


def stats_contract(report, action_convention="absolute"):
    """Semantic identity of clean-only normalization, without a code/hash gate.

    Non-absolute action conventions (EEF16ToRelativeCanonical) are recorded, so their stats
    can never pass as absolute-EEF stats or the reverse; absolute contracts are unchanged.
    """
    if action_convention not in ACTION_CONVENTIONS:
        raise ValueError(f"Unknown C2R action convention {action_convention!r}")
    contract = {key: report[key] for key in (
        "protocol", "source_reference", "action_label_definition",
        "quaternion_order", "datasets",
    )}
    if report.get("train_condition", "clean") != "clean":  # Full stats never pass as C2R (clean) stats
        contract["train_condition"] = report["train_condition"]
    if action_convention != "absolute":
        contract["action_convention"] = action_convention
    return contract


def build_eef_dataset(clean_manifest, quaternion_order, dataset_dirs=None,
                      strict_loading=False, video_backend="pyav", action_convention="absolute", **kwargs):
    if dataset_dirs is not None or kwargs.get("base_dataset") is not None:
        raise ValueError("C2R EEF roots come from clean_manifest")
    if not kwargs.get("is_training_set") or kwargs.get("val_set_proportion") != 0:
        raise ValueError("C2R uses all clean demonstrations, with no implicit val split")
    if kwargs.get("episodes_per_task") is not None:
        raise ValueError("C2R uses the complete clean manifest")
    report = audit_manifest(clean_manifest)
    if report["protocol"] != EEF_PROTOCOL or report["quaternion_order"] != quaternion_order:
        raise ValueError("C2R EEF transform and source manifest must agree")
    stats_path = kwargs.get("pretrained_norm_stats")
    if stats_path:
        recorded = json.loads(Path(str(stats_path) + ".c2r.json").read_text())
        if recorded != stats_contract(report, action_convention):
            raise ValueError("Normalization must be fitted on this clean export and EEF transform")
    from .robot_video_dataset import RobotVideoDataset

    dataset = RobotVideoDataset(
        dataset_dirs=[entry["path"] for entry in report["datasets"]],
        strict_loading=strict_loading, video_backend=video_backend, **kwargs,
    )
    dataset.enable_action_dimension_padding_mask()
    report["loading_policy"] = {
        "strict_loading": bool(strict_loading), "video_backend": video_backend,
        "on_decode_error": "raise" if strict_loading else "legacy_random_sample_retry",
    }
    dataset.c2r_protocol = report
    from accelerate import PartialState
    from vr4wam.utils import misc

    if PartialState().is_main_process:
        output = Path(misc.get_work_dir())
        (output / "robotwin_c2r_protocol.json").write_text(json.dumps(report, indent=2) + "\n")
        (output / "dataset_stats.json.c2r.json").write_text(
            json.dumps(stats_contract(report, action_convention), indent=2) + "\n"
        )
    return dataset
