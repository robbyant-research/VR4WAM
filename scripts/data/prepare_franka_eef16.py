#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Convert the Franka FR3 dual-arm LeRobot export (robot_state actions) to VR4WAM's bimanual EEF16 layout.

Source columns (per arm, index 0 = left / +y, 1 = right): ``action.end.position`` [2, 3],
``action.end.orientation`` [2, 4] (quaternion x, y, z, w; the FR3 hand-TCP frame) and
``action.effector.position`` [2, 1]. In the ``robot_state`` export these equal the measured state at the
same frame: positions and grippers bitwise, while ``observation.state.end.orientation`` is the same pose
without the hand's rotation about the approach axis (a constant tool-frame offset, ~45 deg; checked here).

Output columns, both float [16] = per arm xyz + quaternion (xyzw) + gripper, in the hand-TCP frame:
  ``observation.state`` at frame k;
  ``action`` = ``observation.state`` at frame k + 1 (the last frame repeats): the next actual pose, the
  pretraining label convention, so the 32-step chunk of a window starting at t is poses t+1..t+32.
Videos are symlinked from the source. ``meta/vr4wam_eef16.json`` records the rules, inputs and checks;
``vr4wam.datasets.lerobot.franka`` refuses a dataset without it.

GELLO exports (pick_screw: ``action_source`` gello, Robotiq grippers, end poses from URDF forward
kinematics at the gripper TCP for both the measured state and the leader command) use their own protocol:
  ``observation.state`` = measured TCP pose + measured gripper at frame k (``observation.state.*``);
  ``action`` = the GELLO command at frame k (``action.*``, the exported ``actions``), which leads the measured
  pose by a few frames. Checked here: both are in one TCP frame (small median angle), the command tracks the
  measured pose at some lead, and ``actions`` is the concatenation of the ``action.*`` fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROTOCOL = "franka_fr3_eef16_hand_tcp_xyzw_next_pose_v1"
GELLO_PROTOCOL = "franka_fr3_eef16_tcp_xyzw_gello_command_v1"
PROTOCOLS = {"robot_state": PROTOCOL, "gello": GELLO_PROTOCOL}
QUATERNION_ORDER = "xyzw"
NAMES = [f"{arm}_{field}" for arm in ("left", "right")
         for field in ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper")]
POSITION_TOLERANCE_M = 1e-3  # 0.25 mm observed: the two fields are interpolated separately; one frame of motion is ~2 cm
GRIPPER_TOLERANCE = 1e-6
QUATERNION_NORM_TOLERANCE = 1e-3
TOOL_OFFSET_TOLERANCE = 2e-3
GELLO_MAX_MEDIAN_ANGLE_DEG = 2.0  # pick_screw episode 0: 0.12 / 0.17 deg (a constant tool offset would be tens of deg)
GELLO_MAX_LEAD_FRAMES = 8
GELLO_MAX_TRACKING_GAP_M = 0.015  # pick_screw episode 0: 0.42 cm at a 3-frame lead


def _flat(cell):
    value = np.asarray(cell, dtype=object)
    if value.dtype == object:
        return np.concatenate([np.asarray(part, dtype=np.float64).reshape(-1) for part in value])
    return value.astype(np.float64).reshape(-1)


def _column(table, name):
    return np.stack([_flat(cell) for cell in table.column(name).to_pylist()])


def _rotation(quaternion_xyzw):
    q = quaternion_xyzw / np.linalg.norm(quaternion_xyzw, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def episode_eef16(table):
    """Return (state16 [T, 16], action16 [T, 16], checks) for one episode table."""
    position = _column(table, "action.end.position").reshape(-1, 2, 3)
    orientation = _column(table, "action.end.orientation").reshape(-1, 2, 4)
    gripper = _column(table, "action.effector.position").reshape(-1, 2, 1)
    state16 = np.concatenate([position, orientation, gripper], -1).reshape(-1, 16)
    exported = _column(table, "actions")
    if exported.shape != state16.shape or np.abs(exported - state16).max() > 1e-6:
        raise ValueError("`actions` is not [left pos, quat, gripper, right pos, quat, gripper] of the action.* fields")
    measured_position = _column(table, "observation.state.end.position").reshape(-1, 2, 3)
    measured_gripper = _column(table, "observation.state.effector.position").reshape(-1, 2, 1)
    position_gap = float(np.abs(position - measured_position).max())
    gripper_gap = float(np.abs(gripper - measured_gripper).max())
    if position_gap > POSITION_TOLERANCE_M or gripper_gap > GRIPPER_TOLERANCE:
        raise ValueError(f"Not a robot_state export: action vs measured position {position_gap:.2e} m, "
                         f"gripper {gripper_gap:.2e}")
    norm_gap = float(np.abs(np.linalg.norm(orientation, axis=-1) - 1.0).max())
    if norm_gap > QUATERNION_NORM_TOLERANCE:
        raise ValueError(f"Quaternions are not unit length (max deviation {norm_gap:.2e})")
    measured_rotation = _rotation(_column(table, "observation.state.end.orientation").reshape(-1, 2, 4))
    tool_offset = np.swapaxes(measured_rotation, -1, -2) @ _rotation(orientation)  # [T, 2, 3, 3]
    mean_offset = tool_offset.mean(0)
    offset_spread = float(np.abs(tool_offset - mean_offset).max())
    if offset_spread > TOOL_OFFSET_TOLERANCE:
        raise ValueError(f"Measured and action orientations do not differ by one tool-frame rotation "
                         f"(spread {offset_spread:.2e}); is the quaternion order xyzw?")
    action16 = np.concatenate([state16[1:], state16[-1:]], 0)
    angles = np.degrees(np.arccos(np.clip((np.trace(mean_offset, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    checks = {"frames": len(state16), "position_gap_m": position_gap, "gripper_gap": gripper_gap,
              "quaternion_norm_gap": norm_gap, "tool_offset_spread": offset_spread,
              "tool_offset_deg": [round(float(angle), 3) for angle in angles],
              "tool_offset": mean_offset.round(6).tolist()}
    return state16, action16, checks


def episode_eef16_gello(table):
    """Return (state16, action16, checks) for one GELLO-export episode: measured state, commanded action."""
    position = _column(table, "observation.state.end.position").reshape(-1, 2, 3)
    orientation = _column(table, "observation.state.end.orientation").reshape(-1, 2, 4)
    gripper = _column(table, "observation.state.effector.position").reshape(-1, 2, 1)
    state16 = np.concatenate([position, orientation, gripper], -1).reshape(-1, 16)
    command_position = _column(table, "action.end.position").reshape(-1, 2, 3)
    command_orientation = _column(table, "action.end.orientation").reshape(-1, 2, 4)
    command_gripper = _column(table, "action.effector.position").reshape(-1, 2, 1)
    action16 = np.concatenate([command_position, command_orientation, command_gripper], -1).reshape(-1, 16)
    exported = _column(table, "actions")
    if exported.shape != action16.shape or np.abs(exported - action16).max() > 1e-6:
        raise ValueError("`actions` is not [left pos, quat, gripper, right pos, quat, gripper] of the action.* fields")
    norm_gap = float(max(np.abs(np.linalg.norm(orientation, axis=-1) - 1.0).max(),
                         np.abs(np.linalg.norm(command_orientation, axis=-1) - 1.0).max()))
    if norm_gap > QUATERNION_NORM_TOLERANCE:
        raise ValueError(f"Quaternions are not unit length (max deviation {norm_gap:.2e})")
    gaps = [float(np.linalg.norm(command_position[:len(position) - lead] - position[lead:], axis=-1).mean())
            for lead in range(min(GELLO_MAX_LEAD_FRAMES, len(position) - 1) + 1)]
    lead = int(np.argmin(gaps))
    if gaps[lead] > GELLO_MAX_TRACKING_GAP_M:
        raise ValueError(f"The command does not track the measured pose (best mean gap {gaps[lead]:.3f} m)")
    # Same TCP frame: the command at k against the measured orientation it leads to (k + lead).
    relative = (np.swapaxes(_rotation(orientation[lead:]), -1, -2)
                @ _rotation(command_orientation[:len(orientation) - lead]))  # [T - lead, 2, 3, 3]
    angle = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    median_angle = np.median(angle, 0)
    if (median_angle > GELLO_MAX_MEDIAN_ANGLE_DEG).any():
        raise ValueError(f"Measured and commanded orientations are not one TCP frame (median angle "
                         f"{np.round(median_angle, 2).tolist()} deg); is the quaternion order xyzw?")
    checks = {"frames": len(state16), "quaternion_norm_gap": norm_gap,
              "median_command_angle_deg": [round(float(value), 3) for value in median_angle],
              "command_lead_frames": lead, "tracking_gap_m": gaps[lead],
              "state_gripper_range": [float(gripper.min()), float(gripper.max())],
              "command_gripper_range": [float(command_gripper.min()), float(command_gripper.max())]}
    return state16, action16, checks


def _stats(values):
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist(), "mean": values.mean(0).tolist(),
            "std": values.std(0).tolist(), "count": [len(values)]}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def convert(source: Path, output: Path) -> dict:
    source, output = Path(source).resolve(), Path(output)
    info = json.loads((source / "meta/info.json").read_text())
    conversion = json.loads((source / "meta/conversion_config.json").read_text())
    action_source = conversion.get("action_source")
    if action_source not in PROTOCOLS:
        raise ValueError(f"Expected a robot_state or gello export, got action_source={action_source!r}")
    gello = action_source == "gello"
    if float(info["fps"]) != 30.0:
        raise ValueError("The pretraining window layout assumes 30 fps")
    if output.exists():
        raise FileExistsError(f"{output} exists; convert into a fresh directory")
    (output / "meta").mkdir(parents=True)
    for item in (source / "meta").iterdir():
        if item.name not in {"info.json", "episodes_stats.jsonl"}:
            (shutil.copytree if item.is_dir() else shutil.copy2)(item, output / "meta" / item.name)
    os.symlink(source / "videos", output / "videos")

    episodes = [json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines() if line]
    old_stats = {row["episode_index"]: row for row in (
        json.loads(line) for line in (source / "meta/episodes_stats.jsonl").read_text().splitlines() if line)}
    stats_rows, per_episode, reference_offset = [], {}, None
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = info["data_path"].format(episode_chunk=index // int(info["chunks_size"]), episode_index=index)
        table = pq.read_table(source / relative)
        state16, action16, checks = (episode_eef16_gello if gello else episode_eef16)(table)
        if len(state16) != int(episode["length"]):
            raise ValueError(f"Episode {index}: {len(state16)} rows, metadata says {episode['length']}")
        if not gello:
            offset = np.asarray(checks["tool_offset"])
            if reference_offset is None:
                reference_offset = offset
            elif np.abs(offset - reference_offset).max() > TOOL_OFFSET_TOLERANCE:
                raise ValueError(f"Episode {index}: tool-frame offset differs from episode {episodes[0]['episode_index']}")
        list_type = table.schema.field("actions").type
        table = table.append_column("observation.state", pa.array(state16.tolist(), type=list_type))
        table = table.append_column("action", pa.array(action16.tolist(), type=list_type))
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, output / relative)
        row = old_stats[index]
        row["stats"]["observation.state"] = _stats(state16)
        row["stats"]["action"] = _stats(action16)
        stats_rows.append(row)
        per_episode[index] = checks if gello else {
            key: checks[key] for key in ("frames", "position_gap_m", "gripper_gap", "quaternion_norm_gap",
                                         "tool_offset_spread", "tool_offset_deg")}
    for name in ("observation.state", "action"):
        info["features"][name] = {"dtype": "float32", "shape": [16], "names": NAMES}
    (output / "meta/info.json").write_text(json.dumps(info, indent=4) + "\n")
    (output / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(row) + "\n" for row in stats_rows))
    if gello:
        values = list(per_episode.values())
        record = {
            "protocol": GELLO_PROTOCOL,
            "quaternion_order": QUATERNION_ORDER,
            "layout": NAMES,
            "state": "per arm measured TCP pose (observation.state.end.*, URDF FK) + measured gripper at frame k",
            "action": "per arm GELLO command at frame k (action.end.* + action.effector.position = `actions`)",
            "source": str(source),
            "source_info_sha256": _sha256(source / "meta/info.json"),
            "source_conversion": conversion,
            "episodes": len(episodes),
            "frames": int(sum(item["frames"] for item in values)),
            "max_median_command_angle_deg": max(max(item["median_command_angle_deg"]) for item in values),
            "command_lead_frames": sorted({item["command_lead_frames"] for item in values}),
            "max_tracking_gap_m": max(item["tracking_gap_m"] for item in values),
            "state_gripper_range": [min(item["state_gripper_range"][0] for item in values),
                                    max(item["state_gripper_range"][1] for item in values)],
            "command_gripper_range": [min(item["command_gripper_range"][0] for item in values),
                                      max(item["command_gripper_range"][1] for item in values)],
            "per_episode": {str(key): value for key, value in sorted(per_episode.items())},
        }
        (output / "meta/vr4wam_eef16.json").write_text(json.dumps(record, indent=2) + "\n")
        return record
    record = {
        "protocol": PROTOCOL,
        "quaternion_order": QUATERNION_ORDER,
        "layout": NAMES,
        "state": "per arm hand-TCP pose (action.end.* of the robot_state export) + gripper at frame k",
        "action": "observation.state at frame k + 1, last frame repeated",
        "source": str(source),
        "source_info_sha256": _sha256(source / "meta/info.json"),
        "source_conversion": conversion,
        "episodes": len(episodes),
        "frames": int(sum(item["frames"] for item in per_episode.values())),
        "tool_offset_measured_to_hand": np.asarray(reference_offset).round(6).tolist(),
        "max_position_gap_m": max(item["position_gap_m"] for item in per_episode.values()),
        "max_gripper_gap": max(item["gripper_gap"] for item in per_episode.values()),
        "max_tool_offset_spread": max(item["tool_offset_spread"] for item in per_episode.values()),
        "per_episode": {str(key): value for key, value in sorted(per_episode.items())},
    }
    (output / "meta/vr4wam_eef16.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="extracted LeRobot dataset (robot_state or gello export)")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    args = parser.parse_args()
    record = convert(args.source, args.output)
    if record["protocol"] == GELLO_PROTOCOL:
        print("FRANKA_EEF16_OK", args.output, "protocol", GELLO_PROTOCOL, "episodes", record["episodes"],
              "frames", record["frames"], "max_median_command_angle_deg", record["max_median_command_angle_deg"],
              "command_lead_frames", record["command_lead_frames"],
              "max_tracking_gap_m", f"{record['max_tracking_gap_m']:.4f}", flush=True)
        return 0
    print("FRANKA_EEF16_OK", args.output, "episodes", record["episodes"], "frames", record["frames"],
          "max_tool_offset_spread", f"{record['max_tool_offset_spread']:.2e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
