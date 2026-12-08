# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PROTOCOL_PATH = Path(__file__).with_name("protocol.json")
# Named pins, both with end-effector actions. protocol.json is RoboDojo Verified (87c83151, XPolicyLab e17e8b09);
# f57e163 is the earlier pin (XPolicyLab 5d0be149). Results of the two are not comparable.
PROTOCOL_PATHS = {
    "87c83151": PROTOCOL_PATH,
    "f57e163": Path(__file__).with_name("protocol_f57e163.json"),
}
# Selector honoured by every load_protocol() call without an explicit argument, so the
# runtime/manager CLIs can switch nested calls with one --protocol flag.
PROTOCOL_ENV = "VR4WAM_ROBODOJO_PROTOCOL"


def resolve_protocol_path(selector: str | os.PathLike[str] | None = None) -> Path:
    value = selector if selector is not None else os.environ.get(PROTOCOL_ENV)
    if value is None or not str(value).strip():
        return PROTOCOL_PATH
    text = str(value).strip()
    if text in PROTOCOL_PATHS:
        return PROTOCOL_PATHS[text]
    path = Path(text).expanduser()
    if path.is_file():
        return path
    raise ValueError(
        f"Unknown RoboDojo protocol {text!r}; use one of {sorted(PROTOCOL_PATHS)} "
        "or the path of a protocol JSON."
    )


def load_protocol(protocol_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    protocol_path = resolve_protocol_path(protocol_path)
    payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported RoboDojo protocol schema: {payload.get('schema_version')}"
        )
    return payload


def required_policy_files(protocol: dict[str, Any], action_type: str) -> list[str]:
    """Files of the XPolicyLab policy slot that an evaluation with this action type has to install."""
    required = (protocol.get("policy") or {}).get("required_files") or {}
    return [str(name) for name in required.get(action_type, [])]


def logical_tasks(
    protocol: dict[str, Any],
    dimensions: Iterable[str] | None = None,
) -> list[str]:
    dimension_map = protocol["evaluation"]["dimensions"]
    requested = list(dimensions or dimension_map.keys())
    if requested == ["all"]:
        requested = list(dimension_map)
    unknown = sorted(set(requested) - set(dimension_map))
    if unknown:
        raise ValueError(f"Unknown RoboDojo dimensions: {', '.join(unknown)}")

    tasks: list[str] = []
    for dimension in requested:
        tasks.extend(str(task) for task in dimension_map[dimension])
    if len(tasks) != len(set(tasks)):
        raise ValueError("RoboDojo protocol contains duplicate logical tasks.")
    return tasks


def runnable_task_groups(
    protocol: dict[str, Any],
    dimensions: Iterable[str] | None = None,
) -> list[list[str]]:
    generalization = set(protocol["evaluation"]["dimensions"]["generalization"])
    return [
        [task, f"{task}_random"] if task in generalization else [task]
        for task in logical_tasks(protocol, dimensions)
    ]


def runnable_tasks(
    protocol: dict[str, Any],
    dimensions: Iterable[str] | None = None,
) -> list[str]:
    return [
        task for group in runnable_task_groups(protocol, dimensions) for task in group
    ]


def select_runnable_tasks(
    protocol: dict[str, Any],
    requested: Iterable[str],
) -> list[str]:
    requested_list = [str(task) for task in requested]
    if not requested_list:
        raise ValueError("At least one RoboDojo runnable task must be selected.")
    if len(requested_list) != len(set(requested_list)):
        raise ValueError("RoboDojo task selection contains duplicates.")

    official = runnable_tasks(protocol)
    unknown = sorted(set(requested_list) - set(official))
    if unknown:
        raise ValueError(f"Unknown RoboDojo runnable tasks: {', '.join(unknown)}")

    # Preserve the official inventory order so manifests and dry-runs remain
    # stable even when a caller lists tasks in a different order.
    requested_set = set(requested_list)
    return [task for task in official if task in requested_set]


def shard_runnable_tasks(
    protocol: dict[str, Any],
    *,
    shard_count: int,
    shard_index: int,
    dimensions: Iterable[str] | None = None,
) -> list[str]:
    if shard_count <= 0:
        raise ValueError("shard_count must be positive.")
    if not 0 <= shard_index < shard_count:
        raise ValueError(f"shard_index={shard_index} must be in [0, {shard_count}).")

    # Keep each Generalization standard/random pair on the same shard so a shard
    # always owns complete 25+25 logical cells.
    groups = runnable_task_groups(protocol, dimensions)
    shard_groups = groups[shard_index::shard_count]
    return [task for group in shard_groups for task in group]
