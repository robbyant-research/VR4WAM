# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa-GR1 simulator loop: environment creation, rendering only when the policy looks, 29-D joint rollout."""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from vr4wam.datasets.lerobot.robocasa_gr1_joint29 import action29_to_env_dict, env_obs_to_state29

from . import protocol


def unwrap_robosuite_env(gym_env):
    """The robosuite environment under the gym wrapper (the one that holds ``_observables``)."""
    cur = getattr(gym_env, "unwrapped", gym_env)
    inner = getattr(cur, "env", None)
    if inner is not None and hasattr(inner, "_observables"):
        return inner
    if hasattr(cur, "_observables"):
        return cur
    raise TypeError(f"Could not locate robosuite env with _observables inside {type(gym_env)}")


class RenderGate:
    """Skip the offscreen render on steps after which the policy is not queried.

    Wraps only ``_observables['egoview_image']._sensor`` of the robosuite environment. On skipped steps the
    sensor returns a placeholder of the native ``(800, 1280, 3)`` shape, which the wrapper's image processing
    accepts; a placeholder never reaches the policy (:meth:`assert_fresh` runs before every query). Install it
    after ``env.reset()``.
    """

    def __init__(self, gym_env, camera_name: str = protocol.RAW_CAMERA_NAME):
        self.enabled = True
        self.tick = 0
        self.renders = 0
        self.last_render = -1
        self.sensor_name = f"{camera_name}_image"
        self.placeholder = np.zeros(
            (protocol.RAW_RENDER_HEIGHT, protocol.RAW_RENDER_WIDTH, 3), dtype=np.uint8
        )
        sim_env = unwrap_robosuite_env(gym_env)
        observable = sim_env._observables[self.sensor_name]
        real = observable._sensor
        observable._sensor = self._wrap(real)

    def _wrap(self, real):
        def gated(obs_cache):
            if not self.enabled:
                return self.placeholder
            self.last_render = self.tick
            self.renders += 1
            return real(obs_cache)

        gated.__modality__ = getattr(real, "__modality__", None)
        return gated

    def mark_reset_fresh(self) -> None:
        self.last_render = self.tick

    def step(self, gym_env, action_dict: dict, *, render: bool):
        self.tick += 1
        self.enabled = bool(render)
        return gym_env.step(action_dict)

    def assert_fresh(self) -> None:
        if self.last_render != self.tick:
            raise RuntimeError(
                f"GR1 camera {self.sensor_name!r} was not rendered at step {self.tick} "
                f"(last_render={self.last_render})"
            )


def extract_ego_image(obs: dict) -> np.ndarray:
    """The 256x256x3 uint8 ego view of an observation (the environment returns it upright)."""
    if protocol.EGO_CAMERA_KEY not in obs:
        raise KeyError(f"GR1 obs missing {protocol.EGO_CAMERA_KEY!r} (keys={sorted(obs.keys())})")
    img = np.asarray(obs[protocol.EGO_CAMERA_KEY])
    if img.shape != (protocol.IMAGE_RES, protocol.IMAGE_RES, 3) or img.dtype != np.uint8:
        raise ValueError(
            f"{protocol.EGO_CAMERA_KEY}: expected ({protocol.IMAGE_RES}, {protocol.IMAGE_RES}, 3) uint8, "
            f"got {img.shape} {img.dtype}"
        )
    return np.ascontiguousarray(img)


def check_ego_rows(ego: np.ndarray) -> tuple[int, int]:
    """The first and last row with content of an ego view; refuses a view framed unlike the demonstrations.

    The demonstrations' videos have content on rows 42 to 213 (``protocol.EGO_CONTENT_ROWS``). A view with a
    narrower band is another crop of the camera, which shows the scene at another scale.
    """
    rows = np.flatnonzero(ego.reshape(ego.shape[0], -1).mean(axis=1) > 1.0)
    first, last = (int(rows[0]), int(rows[-1])) if rows.size else (-1, -1)
    want_first, want_last = protocol.EGO_CONTENT_ROWS
    slack = protocol.EGO_CONTENT_ROW_SLACK
    if not rows.size or first > want_first + slack or last < want_last - slack:
        raise RuntimeError(
            f"{protocol.EGO_CAMERA_KEY}: content on rows [{first}..{last}], the demonstrations have "
            f"[{want_first}..{want_last}]; the simulator does not return the view the policy was trained on"
        )
    return first, last


def extract_prompt(obs: dict) -> str:
    prompt = str(
        obs.get(protocol.PROMPT_KEY)
        or obs.get(protocol.FALLBACK_PROMPT_KEY)
        or obs.get("language", "")
    ).strip()
    if not prompt:
        raise ValueError(f"GR1 obs missing non-empty task instruction (keys={sorted(obs.keys())})")
    return prompt


def make_env(unit: protocol.Unit, *, enable_render: bool = True):
    import gymnasium as gym
    import robocasa  # noqa: F401
    from robocasa.utils.gym_utils import GrootRoboCasaEnv  # noqa: F401

    return gym.make(protocol.env_id(unit.task), enable_render=enable_render)


def run_episode(
    unit: protocol.Unit,
    policy_fn,
    *,
    max_steps: int = protocol.MAX_STEPS,
    execute_steps: int = protocol.NUM_OPEN_LOOP_STEPS,
    gate_renders: bool = True,
    frame_hook=None,
) -> dict:
    """Run one RoboCasa-GR1 episode with 29-D joint actions."""
    timing = {"env_create_s": 0.0, "reset_s": 0.0, "policy_s": 0.0, "sim_s": 0.0}
    start = time.perf_counter()
    env = make_env(unit, enable_render=True)
    timing["env_create_s"] = time.perf_counter() - start
    try:
        mark = time.perf_counter()
        obs, _info = env.reset(seed=unit.env_seed)
        timing["reset_s"] = time.perf_counter() - mark
        instruction = extract_prompt(obs)
        check_ego_rows(extract_ego_image(obs))
        gate = RenderGate(env) if gate_renders else None
        if gate is not None:
            gate.mark_reset_fresh()
        queue: deque = deque()
        success, steps, queries = False, 0, 0
        for _ in range(int(max_steps)):
            if not queue:
                if gate is not None:
                    gate.assert_fresh()
                ego = extract_ego_image(obs)
                state29 = env_obs_to_state29(obs)
                if frame_hook is not None:
                    frame_hook(ego, state29, instruction, steps)
                mark = time.perf_counter()
                chunk = np.asarray(policy_fn({"ego_view": ego}, state29, instruction), dtype=np.float32)
                timing["policy_s"] += time.perf_counter() - mark
                if chunk.ndim != 2 or chunk.shape[0] < int(execute_steps) or chunk.shape[1] != protocol.ACTION_DIM:
                    raise ValueError(
                        f"policy chunk must be (>= {execute_steps}, {protocol.ACTION_DIM}), got {chunk.shape}"
                    )
                queue.extend(chunk[: int(execute_steps)])
                queries += 1
            act_dict = action29_to_env_dict(queue.popleft())
            need_render = (not gate_renders) or (not queue)
            mark = time.perf_counter()
            if gate is not None:
                obs, reward, terminated, truncated, info = gate.step(env, act_dict, render=need_render)
            else:
                obs, reward, terminated, truncated, info = env.step(act_dict)
            timing["sim_s"] += time.perf_counter() - mark
            steps += 1
            if bool(info.get("success", False) or float(reward) > 0.0):
                success = True
                break
            if bool(terminated or truncated):
                break
        renders = gate.renders if gate is not None else steps
    finally:
        env.close()
    timing["total_s"] = time.perf_counter() - start
    return {
        "task": unit.task,
        "episode_idx": unit.episode_idx,
        "unit": unit.key,
        "env_seed": unit.env_seed,
        "instruction": instruction,
        "success": bool(success),
        "steps": steps,
        "max_steps": int(max_steps),
        "execute_steps": int(execute_steps),
        "policy_queries": queries,
        "renders": renders,
        "timing": {k: round(v, 3) for k, v in timing.items()},
    }
