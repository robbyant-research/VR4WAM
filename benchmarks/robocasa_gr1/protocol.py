# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa-GR1 evaluation protocol for the 24 tabletop tasks: constants and pure functions (no simulator import).

The environments are the 24 ``gr1_unified/<Task>_GR1ArmsAndWaistFourierHands_Env`` tasks of
``robocasa/robocasa-gr1-tabletop-tasks`` (commit 4840e671):
  * 24 tasks x 50 episodes = 1,200 rollouts. ``episodes_per_task`` can be lowered for a trial run; the value
    is part of the run identity, so records of a trial and of a full run never mix.
  * ``max_steps = 720`` at 20 Hz, no settling steps, environment seed = episode index.
  * One ego view, ``video.ego_view_bg_crop_pad_res256_freq20`` (256x256 uint8 RGB, upright): the camera frame
    cropped to the workspace and padded to a square, with content on rows 42 to 213. The demonstrations were
    recorded with this view. ``video.ego_view_pad_res256_freq20`` is the frame without the crop (content on rows
    48 to 207): it shows the scene at another scale and is not what the policy was trained on.
  * The instruction is ``obs["annotation.human.coarse_action"]`` (``"unlocked_waist: <text>"``).
  * 29-D joint targets (``action.{left_arm,left_hand,right_arm,right_hand,waist}``).
  * The policy predicts 32 actions and executes the first 16 before it is queried again.
  * Success: ``info.get("success", False) or reward > 0`` at any step up to ``max_steps``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

PROTOCOL_NAME = "robocasa-gr1-tabletop-joint29-v2-bgcrop"
# How a predicted chunk becomes joint targets; part of the run identity. ``const_hand_clamp_v1``: a hand command that
# is constant in the demonstrations is set to that constant (see ``RoboCasaGR1Joint29Processor``).
DECODER_VERSION = "const_hand_clamp_v1"

TASKS = (
    # 6 tasks that place an object in a cabinet, drawer or microwave and close it
    "PnPBottleToCabinetClose",
    "PnPCanToDrawerClose",
    "PnPCupToDrawerClose",
    "PnPMilkToMicrowaveClose",
    "PnPPotatoToMicrowaveClose",
    "PnPWineToCabinetClose",
    # 18 tabletop pick-and-place tasks (split A)
    "PosttrainPnPNovelFromCuttingboardToBasketSplitA",
    "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA",
    "PosttrainPnPNovelFromCuttingboardToPanSplitA",
    "PosttrainPnPNovelFromCuttingboardToPotSplitA",
    "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA",
    "PosttrainPnPNovelFromPlacematToBasketSplitA",
    "PosttrainPnPNovelFromPlacematToBowlSplitA",
    "PosttrainPnPNovelFromPlacematToPlateSplitA",
    "PosttrainPnPNovelFromPlacematToTieredshelfSplitA",
    "PosttrainPnPNovelFromPlateToBowlSplitA",
    "PosttrainPnPNovelFromPlateToCardboardboxSplitA",
    "PosttrainPnPNovelFromPlateToPanSplitA",
    "PosttrainPnPNovelFromPlateToPlateSplitA",
    "PosttrainPnPNovelFromTrayToCardboardboxSplitA",
    "PosttrainPnPNovelFromTrayToPlateSplitA",
    "PosttrainPnPNovelFromTrayToPotSplitA",
    "PosttrainPnPNovelFromTrayToTieredbasketSplitA",
    "PosttrainPnPNovelFromTrayToTieredshelfSplitA",
)

NUM_TRIALS_PER_TASK = 50
BASE_SEED = 0
MAX_STEPS = 720
SETTLE_STEPS = 0
CHUNK_SIZE = 32
NUM_OPEN_LOOP_STEPS = 16
ACTION_DIM = 29
STATE_DIM = 29
IMAGE_RES = 256
RAW_RENDER_HEIGHT = 800
RAW_RENDER_WIDTH = 1280
EGO_CAMERA_KEY = "video.ego_view_bg_crop_pad_res256_freq20"
# The first and last row with content in the demonstrations' videos, and the slack ``sim.check_ego_rows`` allows.
EGO_CONTENT_ROWS = (42, 213)
EGO_CONTENT_ROW_SLACK = 2
RAW_CAMERA_NAME = "egoview"
PROMPT_KEY = "annotation.human.coarse_action"
FALLBACK_PROMPT_KEY = "annotation.human.action.task_description"
NUM_BINS = 4
TOTAL_UNITS = len(TASKS) * NUM_TRIALS_PER_TASK


def env_id(task: str) -> str:
    if task not in TASKS:
        raise ValueError(f"Unknown RoboCasa-GR1 task: {task!r}")
    return f"gr1_unified/{task}_GR1ArmsAndWaistFourierHands_Env"


@dataclass(frozen=True, order=True)
class Unit:
    """One evaluation episode: task name and episode index (0..episodes_per_task-1)."""

    task: str
    episode_idx: int

    @property
    def key(self) -> str:
        return f"{self.task}/{self.episode_idx}"

    @property
    def env_seed(self) -> int:
        return BASE_SEED + int(self.episode_idx)

    @classmethod
    def from_key(cls, key: str) -> "Unit":
        task, episode = key.split("/")
        return cls(task, int(episode))


def all_units(episodes_per_task: int = NUM_TRIALS_PER_TASK) -> list[Unit]:
    if int(episodes_per_task) <= 0:
        raise ValueError(f"episodes_per_task must be positive, got {episodes_per_task}")
    return [Unit(task, ep) for task in TASKS for ep in range(int(episodes_per_task))]


def bin_units(
    bin_index: int,
    num_bins: int = NUM_BINS,
    episodes_per_task: int = NUM_TRIALS_PER_TASK,
) -> list[Unit]:
    """Bin ``bin_index`` (1-based) takes every ``num_bins``-th unit, so each bin holds every task."""
    if not 1 <= int(bin_index) <= int(num_bins):
        raise ValueError(f"bin must be in 1..{num_bins}, got {bin_index}")
    return [
        unit
        for idx, unit in enumerate(all_units(episodes_per_task=episodes_per_task))
        if idx % int(num_bins) == int(bin_index) - 1
    ]


def claim_order(units) -> list[Unit]:
    """The six cabinet, drawer and microwave tasks first (their episodes are longer), then the others."""
    return sorted(units, key=lambda u: (TASKS.index(u.task), u.episode_idx))


def protocol_spec(
    *,
    episodes_per_task: int = NUM_TRIALS_PER_TASK,
    execute_steps: int = NUM_OPEN_LOOP_STEPS,
    max_steps: int = MAX_STEPS,
    num_bins: int = NUM_BINS,
) -> dict:
    return {
        "name": PROTOCOL_NAME,
        "tasks": list(TASKS),
        "num_tasks": len(TASKS),
        "episodes_per_task": int(episodes_per_task),
        "base_seed": BASE_SEED,
        "max_steps": int(max_steps),
        "settle_steps": SETTLE_STEPS,
        "chunk_size": CHUNK_SIZE,
        "execute_steps": int(execute_steps),
        "action_dim": ACTION_DIM,
        "state_dim": STATE_DIM,
        "camera_key": EGO_CAMERA_KEY,
        "decoder_version": DECODER_VERSION,
        "prompt_key": PROMPT_KEY,
        "image_res": IMAGE_RES,
        "num_bins": int(num_bins),
        "success": "info.get('success', False) or reward > 0",
    }


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
