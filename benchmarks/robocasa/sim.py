# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa side of the Cosmos protocol: env creation, global-RNG replay, render gating, the episode loop.

The loop is :func:`cosmos_policy.benchmarks.robot.robocasa.run_robocasa_eval.run_episode` with the
policy abstracted to ``policy_fn(images, proprio, instruction) -> (>=16, 7) actions``:

* a new env per episode (``protocol.env_kwargs``), ``env.reset()`` once, instruction from
  ``env.get_ep_meta()["lang"]`` after the reset, then 10 zero actions of the full action shape;
* ``for t in range(TASK_MAX_STEPS[task])``: query a chunk when the queue is empty and keep its first 16
  actions, pad each 7-D action with ``[0, 0, 0, 0, -1]``, step, stop when ``env._check_success()``.

Two additions that leave every policy input and physics step identical:

* Before ``robosuite.make`` the global NumPy stream is put where a Cosmos process would have it for
  this episode (``protocol.global_rng_draws_before``); the state after ``reset`` is checked against the
  replay (``rng_replay_ok``). robosuite draws the robot's initial-joint noise from that stream.
* :class:`RenderGate` skips camera renders whose pixels nobody reads (Cosmos renders every step only
  for its replay videos). It wraps the camera sensors without touching the observables' sampling
  clocks, so the step whose observation feeds a query renders at exactly the same sub-step as always-on
  rendering; every query asserts its three views were rendered during the latest step.
"""

from __future__ import annotations

import copy
import pickle
import time
from collections import deque

import numpy as np

from . import protocol


def load_controller_configs(path) -> dict:
    """Cosmos ``robocasa_controller_configs.pkl``: a plain dict (OSC_POSE arm config), sha256-pinned."""
    with open(path, "rb") as handle:
        configs = pickle.load(handle)  # noqa: S301 - pinned digest, plain-dict payload
    if not isinstance(configs, dict) or configs.get("type") != "OSC_POSE":
        raise ValueError(f"unexpected controller configs in {path}: {type(configs)}")
    return configs


def replay_global_rng(episode_idx: int) -> None:
    """Global NumPy state of a Cosmos (task, seed) process right before episode ``episode_idx``'s env."""
    np.random.seed(protocol.GLOBAL_NUMPY_SEED_AFTER_MODEL_LOAD)
    for _ in range(protocol.global_rng_draws_before(episode_idx)):
        np.random.randn(protocol.ROBOT_RESET_NOISE_DIM)


def expected_rng_state_after_reset(episode_idx: int):
    stream = np.random.RandomState(protocol.GLOBAL_NUMPY_SEED_AFTER_MODEL_LOAD)
    for _ in range(protocol.global_rng_draws_before(episode_idx + 1)):
        stream.randn(protocol.ROBOT_RESET_NOISE_DIM)
    return stream.get_state()


def rng_states_equal(left, right) -> bool:
    return (left[0] == right[0] and np.array_equal(left[1], right[1])
            and tuple(left[2:]) == tuple(right[2:]))


def flip_views(obs: dict) -> dict[str, np.ndarray]:
    """Upright HxWx3 uint8 views keyed like the training videos (Cosmos ``np.flipud``)."""
    views = {}
    for key, view in protocol.VIEW_KEYS.items():
        image = np.asarray(obs[key])
        if image.shape != (protocol.IMAGE_RES, protocol.IMAGE_RES, 3) or image.dtype != np.uint8:
            raise ValueError(f"{key}: expected {protocol.IMAGE_RES}x{protocol.IMAGE_RES}x3 uint8, "
                             f"got {image.shape} {image.dtype}")
        views[view] = np.ascontiguousarray(np.flipud(image))
    return views


def proprio_from_obs(obs: dict, quat2axisangle) -> np.ndarray:
    """8-D state of the training data: eef_pos (3) + axis-angle(eef_quat) (3) + gripper_qpos (2)."""
    return np.concatenate([
        np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
        np.asarray(quat2axisangle(np.array(obs["robot0_eef_quat"], dtype=np.float64)), dtype=np.float64),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
    ]).astype(np.float32)


def env_action(action, env_action_dim: int) -> np.ndarray:
    """Cosmos: a 7-D arm+gripper action gets ``[0, 0, 0, 0, -1]`` (base, torso, arm mode) appended."""
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    if action.shape[0] != protocol.POLICY_ACTION_DIM or env_action_dim != protocol.ENV_ACTION_DIM:
        raise ValueError(f"expected a {protocol.POLICY_ACTION_DIM}-D action for a "
                         f"{protocol.ENV_ACTION_DIM}-D env, got {action.shape[0]} for {env_action_dim}")
    return np.concatenate([action, np.asarray(protocol.MOBILE_BASE_ACTION, dtype=np.float64)])


class RenderGate:
    """Render the camera sensors only while ``enabled``; otherwise return a black placeholder frame.

    The observables keep their own sampling clocks (only ``Observable._sensor`` is wrapped), so an
    enabled step renders at the sub-step where always-on rendering would. Install after
    ``env.reset()`` (a hard reset re-binds the sensors). Placeholder frames never reach the policy:
    :meth:`assert_fresh` runs before every query.
    """

    def __init__(self, env, camera_names=protocol.CAMERA_NAMES):
        self.enabled = True
        self.tick = 0
        self.renders = 0
        self.last_render = {}
        self.placeholder = np.zeros((protocol.IMAGE_RES, protocol.IMAGE_RES, 3), dtype=np.uint8)
        for camera in camera_names:
            name = f"{camera}_image"
            observable = env._observables[name]
            real = observable._sensor
            observable._sensor = self._wrap(name, real)

    def _wrap(self, name, real):
        def gated(obs_cache):
            if not self.enabled:
                return self.placeholder
            self.last_render[name] = self.tick
            self.renders += 1
            return real(obs_cache)

        gated.__modality__ = real.__modality__
        return gated

    def step(self, env, action, *, render: bool):
        self.tick += 1
        self.enabled = bool(render)
        return env.step(action)

    def assert_fresh(self) -> None:
        stale = {name: tick for name, tick in self.last_render.items() if tick != self.tick}
        if stale or len(self.last_render) != len(protocol.CAMERA_NAMES):
            raise RuntimeError(f"camera frames not rendered at step {self.tick}: {stale or self.last_render}")


def make_env(unit: protocol.Unit, controller_configs):
    import robosuite

    import robocasa  # noqa: F401 - registers the kitchen envs with robosuite (Cosmos imports it too)

    # Cosmos re-loads the pickle for every episode; a copy keeps robosuite from sharing state across episodes.
    kwargs = protocol.env_kwargs(unit.task, unit.seed, unit.episode_idx, copy.deepcopy(controller_configs))
    return robosuite.make(**kwargs), kwargs


def run_episode(unit: protocol.Unit, policy_fn, controller_configs, *, gate_renders: bool = True,
                frame_hook=None) -> dict:
    """Run one Cosmos episode; returns the record fields (no identity/worker fields)."""
    from robosuite.utils.transform_utils import quat2axisangle

    timing = {"env_create_s": 0.0, "reset_s": 0.0, "wait_s": 0.0, "policy_s": 0.0, "sim_s": 0.0}
    start = time.perf_counter()
    replay_global_rng(unit.episode_idx)
    env, _ = make_env(unit, controller_configs)
    timing["env_create_s"] = time.perf_counter() - start
    try:
        mark = time.perf_counter()
        env.reset()
        timing["reset_s"] = time.perf_counter() - mark
        rng_replay_ok = rng_states_equal(np.random.get_state(), expected_rng_state_after_reset(unit.episode_idx))
        ep_meta = env.get_ep_meta()
        instruction = str(ep_meta["lang"])
        if env.action_dim != protocol.ENV_ACTION_DIM:
            raise RuntimeError(f"{unit.task}: env action_dim {env.action_dim} != {protocol.ENV_ACTION_DIM}")
        gate = RenderGate(env)
        zeros = np.zeros(env.action_spec[0].shape)
        mark = time.perf_counter()
        for i in range(protocol.NUM_STEPS_WAIT):
            obs, _, _, _ = gate.step(env, zeros, render=(not gate_renders) or i == protocol.NUM_STEPS_WAIT - 1)
        timing["wait_s"] = time.perf_counter() - mark
        max_steps = protocol.TASK_MAX_STEPS[unit.task]
        queue: deque = deque()
        success, steps, queries = False, 0, 0
        for _ in range(max_steps):
            if not queue:
                gate.assert_fresh()
                images = flip_views(obs)
                proprio = proprio_from_obs(obs, quat2axisangle)
                if frame_hook is not None:
                    frame_hook(images, proprio, instruction, steps)
                mark = time.perf_counter()
                chunk = np.asarray(policy_fn(images, proprio, instruction))
                timing["policy_s"] += time.perf_counter() - mark
                if chunk.ndim != 2 or chunk.shape[0] < protocol.NUM_OPEN_LOOP_STEPS:
                    raise ValueError(f"policy chunk must be (>= {protocol.NUM_OPEN_LOOP_STEPS}, 7), got {chunk.shape}")
                queue.extend(chunk[: protocol.NUM_OPEN_LOOP_STEPS])
                queries += 1
            action = env_action(queue.popleft(), env.action_dim)
            mark = time.perf_counter()
            obs, _, _, _ = gate.step(env, action, render=(not gate_renders) or not queue)
            timing["sim_s"] += time.perf_counter() - mark
            steps += 1
            if env._check_success():
                success = True
                break
        layout_style = [ep_meta.get("layout_id"), ep_meta.get("style_id")]
    finally:
        env.close()
    timing["total_s"] = time.perf_counter() - start
    return {
        "task": unit.task, "seed": unit.seed, "episode_idx": unit.episode_idx, "unit": unit.key,
        "env_seed": protocol.episode_env_seed(unit.seed, unit.episode_idx),
        "scene_index": protocol.scene_index(unit.episode_idx),
        "layout_id": layout_style[0], "style_id": layout_style[1],
        "scene_ok": tuple(layout_style) == protocol.scene_for_episode(unit.episode_idx),
        "instruction": instruction, "success": bool(success), "steps": steps,
        "max_steps": protocol.TASK_MAX_STEPS[unit.task], "policy_queries": queries,
        "renders": gate.renders, "rng_replay_ok": bool(rng_replay_ok),
        "timing": {k: round(v, 3) for k, v in timing.items()},
    }
