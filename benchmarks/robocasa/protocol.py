# Adapted from Cosmos Policy (https://github.com/NVlabs/cosmos-policy), Apache-2.0 (evaluation protocol values).
# Modified for VR4WAM; see THIRD_PARTY_NOTICES.md.
"""Cosmos Policy RoboCasa evaluation protocol: constants and pure functions (no simulator import).

Source of truth: NVlabs/cosmos-policy ``cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py``
(HEAD 18a2acca, 2026-01-23) and its ROBOCASA.md. Every value below is copied from that file:

* ``TASK_MAX_STEPS`` (24 atomic tasks, dict order kept) bounds the policy steps; the 10 zero-action
  settling steps (``NUM_STEPS_WAIT``) run before and are not counted.
* ``create_robocasa_env``: a fresh env per episode with the kwargs of :func:`env_kwargs`; one scene per
  episode, ``scene_index = (episode_idx // 10) % 5`` over ``LAYOUT_AND_STYLE_IDS``; env seed
  ``cfg.seed * episode_idx * 256`` (``--deterministic True``).
* ``run_task``: 50 trials, ``env.reset()`` once, instruction ``env.get_ep_meta()["lang"]`` after the reset.
* ``run_episode``: flip the three views (``np.flipud``), query a 32-step chunk, execute the first 16,
  pad 7-D actions with ``[0, 0, 0, 0, -1]`` for the 12-D PandaOmron action, stop on
  ``env._check_success()`` checked after every policy step.
* Paper protocol (ROBOCASA.md): seeds {195, 196, 197}, average over the three seeds.

Implicit state (not a flag): ``eval_robocasa`` calls ``set_seed_everywhere(cfg.seed)`` and then
``get_model`` -> ``load_model_from_checkpoint(seed=0)`` -> ``misc.set_random_seed(0)``, so the global
NumPy stream that robosuite draws the robot's initial-joint noise from (``initialization_noise``
"default", ``np.random.randn``) starts at ``np.random.seed(0)`` and advances by the draws of every
earlier episode of the same (task, seed) process. :func:`global_rng_draws_before` encodes that replay.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

PROTOCOL_NAME = "cosmos-policy-robocasa-v1"

TASK_MAX_STEPS = {
    # Pick and place tasks
    "PnPCounterToCab": 500,
    "PnPCabToCounter": 500,
    "PnPCounterToSink": 700,
    "PnPSinkToCounter": 500,
    "PnPCounterToMicrowave": 600,
    "PnPMicrowaveToCounter": 500,
    "PnPCounterToStove": 500,
    "PnPStoveToCounter": 500,
    # Door tasks
    "OpenSingleDoor": 500,
    "CloseSingleDoor": 500,
    "OpenDoubleDoor": 1000,
    "CloseDoubleDoor": 700,
    # Drawer tasks
    "OpenDrawer": 500,
    "CloseDrawer": 500,
    # Stove tasks
    "TurnOnStove": 500,
    "TurnOffStove": 500,
    # Sink tasks
    "TurnOnSinkFaucet": 500,
    "TurnOffSinkFaucet": 500,
    "TurnSinkSpout": 500,
    # Coffee tasks
    "CoffeeSetupMug": 600,
    "CoffeeServeMug": 600,
    "CoffeePressButton": 300,
    # Microwave tasks
    "TurnOnMicrowave": 500,
    "TurnOffMicrowave": 500,
}
TASKS = tuple(TASK_MAX_STEPS)
SEEDS = (195, 196, 197)
NUM_TRIALS_PER_TASK = 50
LAYOUT_AND_STYLE_IDS = ((1, 1), (2, 2), (4, 4), (6, 9), (7, 10))
EPISODES_PER_SCENE = 10
NUM_STEPS_WAIT = 10
CHUNK_SIZE = 32
NUM_OPEN_LOOP_STEPS = 16
MOBILE_BASE_ACTION = (0.0, 0.0, 0.0, 0.0, -1.0)
ENV_ACTION_DIM = 12
POLICY_ACTION_DIM = 7
CAMERA_NAMES = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
# Observation key per camera -> RoboCasa26Processor view name (the training video keys).
VIEW_KEYS = {
    "robot0_agentview_left_image": "agentview_left",
    "robot0_agentview_right_image": "agentview_right",
    "robot0_eye_in_hand_image": "eye_in_hand",
}
IMAGE_RES = 224
ROBOTS = "PandaMobile"
OBJ_INSTANCE_SPLIT = "B"
# Cosmos' process seeds NumPy with 0 inside load_model_from_checkpoint, after set_seed_everywhere.
GLOBAL_NUMPY_SEED_AFTER_MODEL_LOAD = 0
# robosuite Robot.reset draws np.random.randn(len(init_qpos)) once in the env constructor and once
# in env.reset(); PandaOmron has 7 arm joints. Verified per episode at run time (rng_replay_ok).
ROBOT_RESET_NOISE_DIM = 7
ROBOT_RESETS_PER_EPISODE = 2
NUM_BINS = 4
TOTAL_UNITS = len(TASKS) * len(SEEDS) * NUM_TRIALS_PER_TASK


@dataclass(frozen=True, order=True)
class Unit:
    """One evaluation episode: task, protocol seed (195/196/197) and episode index (0..49)."""

    task: str
    seed: int
    episode_idx: int

    @property
    def key(self) -> str:
        return f"{self.task}/{self.seed}/{self.episode_idx}"

    @classmethod
    def from_key(cls, key: str) -> "Unit":
        task, seed, episode = key.split("/")
        return cls(task, int(seed), int(episode))


def episode_env_seed(seed: int, episode_idx: int) -> int:
    """Cosmos ``run_task``: ``seed = cfg.seed * episode_idx * 256`` (episode 0 is seed 0 for every seed)."""
    return int(seed) * int(episode_idx) * 256


def scene_index(episode_idx: int) -> int:
    """Cosmos ``create_robocasa_env``: episodes 0-9 -> scene 0, 10-19 -> scene 1, ... (mod 5)."""
    return (int(episode_idx) // EPISODES_PER_SCENE) % len(LAYOUT_AND_STYLE_IDS)


def scene_for_episode(episode_idx: int) -> tuple[int, int]:
    return LAYOUT_AND_STYLE_IDS[scene_index(episode_idx)]


def env_kwargs(task: str, seed: int, episode_idx: int, controller_configs) -> dict:
    """The exact ``robosuite.make`` kwargs of Cosmos ``create_robocasa_env`` for one episode."""
    if task not in TASK_MAX_STEPS:
        raise ValueError(f"not a Cosmos RoboCasa task: {task}")
    return dict(
        env_name=task,
        robots=ROBOTS,
        controller_configs=controller_configs,
        camera_names=list(CAMERA_NAMES),
        camera_widths=IMAGE_RES,
        camera_heights=IMAGE_RES,
        has_renderer=False,
        has_offscreen_renderer=True,
        ignore_done=True,
        use_object_obs=True,
        use_camera_obs=True,
        camera_depths=False,
        seed=episode_env_seed(seed, episode_idx),
        obj_instance_split=OBJ_INSTANCE_SPLIT,
        generative_textures=None,
        randomize_cameras=False,
        layout_and_style_ids=(scene_for_episode(episode_idx),),
        translucent_robot=False,
    )


def global_rng_draws_before(episode_idx: int) -> int:
    """``randn(ROBOT_RESET_NOISE_DIM)`` calls consumed by the earlier episodes of a Cosmos process."""
    return ROBOT_RESETS_PER_EPISODE * int(episode_idx)


def all_units() -> list[Unit]:
    """The 3,600 episodes in canonical order (Cosmos task order, then seed, then episode)."""
    return [Unit(task, seed, episode) for task in TASKS for seed in SEEDS
            for episode in range(NUM_TRIALS_PER_TASK)]


def bin_units(bin_index: int, num_bins: int = NUM_BINS) -> list[Unit]:
    """Bin ``bin_index`` (1-based, one per node) takes every ``num_bins``-th canonical unit.

    Striding over the episode index gives every bin 12-13 episodes of every (task, seed), so each node
    carries the same task mix and the bins cover all units exactly once.
    """
    if not 1 <= int(bin_index) <= int(num_bins):
        raise ValueError(f"bin must be in 1..{num_bins}, got {bin_index}")
    return [unit for index, unit in enumerate(all_units()) if index % int(num_bins) == int(bin_index) - 1]


def claim_order(units) -> list[Unit]:
    """Longest-horizon tasks first, so the node's last episodes are short ones (smaller tail)."""
    return sorted(units, key=lambda unit: (-TASK_MAX_STEPS[unit.task], TASKS.index(unit.task),
                                           unit.seed, unit.episode_idx))


def protocol_spec() -> dict:
    """Every protocol constant, for the run identity (a change here must not stitch with old records)."""
    return {
        "name": PROTOCOL_NAME, "task_max_steps": TASK_MAX_STEPS, "seeds": list(SEEDS),
        "num_trials_per_task": NUM_TRIALS_PER_TASK, "layout_and_style_ids": [list(x) for x in LAYOUT_AND_STYLE_IDS],
        "episodes_per_scene": EPISODES_PER_SCENE, "num_steps_wait": NUM_STEPS_WAIT, "chunk_size": CHUNK_SIZE,
        "num_open_loop_steps": NUM_OPEN_LOOP_STEPS, "mobile_base_action": list(MOBILE_BASE_ACTION),
        "camera_names": list(CAMERA_NAMES), "image_res": IMAGE_RES, "robots": ROBOTS,
        "obj_instance_split": OBJ_INSTANCE_SPLIT, "env_seed": "seed * episode_idx * 256",
        "global_numpy_seed": GLOBAL_NUMPY_SEED_AFTER_MODEL_LOAD,
        "robot_reset_noise": [ROBOT_RESETS_PER_EPISODE, ROBOT_RESET_NOISE_DIM], "flip_images": True,
        "success": "env._check_success() after every policy step", "num_bins": NUM_BINS,
    }


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
