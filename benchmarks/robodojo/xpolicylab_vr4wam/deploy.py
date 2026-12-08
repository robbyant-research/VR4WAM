# Adapted from XPolicyLab (https://github.com/XPolicyLab/XPolicyLab), Apache-2.0.
# Modified for VR4WAM; see THIRD_PARTY_NOTICES.md.
"""XPolicyLab ``policy/FastWAM/deploy.py`` that tells the action check which kind of action the policy returns.

XPolicyLab e17e8b09 (the submodule of RoboDojo 87c83151) checks every action chunk before executing it
(``XPolicyLab/utils/action_chunks.py``). The check takes the action type from ``TASK_ENV.action_type`` or
``TASK_ENV.deploy_cfg["action_type"]`` and assumes joint actions when neither is set. RoboDojo's evaluation client sets
neither, so an end-effector chunk is refused at the first query
(``KeyError: Missing action keys: ['left_arm_joint_state', ...]``).

This file is the episode loop of that XPolicyLab version with one change: the check sees the action type of the run.
It is read from ``TASK_ENV.additional_info``, where RoboDojo's ``scripts/internal/run_policy_eval.sh`` writes
``ckpt_name=...,action_type=<ee|joint>``, or else from the ``action_type`` line of the ``deploy.yml`` next to this
file. ``TASK_ENV`` itself is not modified.

Earlier XPolicyLab versions have no action check and keep their own ``deploy.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

try:
    from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk
except ImportError as exc:
    raise ImportError(
        "benchmarks/robodojo/xpolicylab_vr4wam/deploy.py is the episode loop of XPolicyLab e17e8b09 (RoboDojo "
        "87c83151). Earlier XPolicyLab versions keep their own deploy.py: leave out `--policy-file deploy.py=...`."
    ) from exc

_ACTION_TYPE_RE = re.compile(r"(?:^|,)action_type=(ee|joint)(?:,|$)")
_DEPLOY_YML_ACTION_TYPE_RE = re.compile(r"^\s*action_type\s*:\s*['\"]?(ee|joint)['\"]?\s*(?:#.*)?$")


class _ValidationEnv:
    """Read-only view of ``TASK_ENV`` that adds ``action_type`` for the action check."""

    def __init__(self, env, action_type: str) -> None:
        self._env = env
        self.action_type = action_type

    def __getattr__(self, name: str):
        return getattr(self._env, name)


def _action_type_from_deploy_yml() -> str | None:
    deploy_yml = Path(__file__).with_name("deploy.yml")
    if not deploy_yml.is_file():
        return None
    for line in deploy_yml.read_text(encoding="utf-8").splitlines():
        match = _DEPLOY_YML_ACTION_TYPE_RE.match(line)
        if match:
            return match.group(1)
    return None


def _validation_env(task_env):
    """``task_env`` for the action check: unchanged when it already names its action type."""
    cfg = getattr(task_env, "deploy_cfg", None)
    if getattr(task_env, "action_type", None) or (hasattr(cfg, "get") and cfg.get("action_type")):
        return task_env
    match = _ACTION_TYPE_RE.search(str(getattr(task_env, "additional_info", "") or ""))
    action_type = match.group(1) if match else _action_type_from_deploy_yml()
    return _ValidationEnv(task_env, action_type) if action_type else task_env


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    validation_env = _validation_env(TASK_ENV)

    while not TASK_ENV.is_episode_end():  # Check whether the episode ends
        obs = TASK_ENV.get_obs()  # Get Observation
        model_client.call(func_name="update_obs", obs=obs)  # Update Observation

        actions = model_client.call(func_name="get_action")  # Get Action according to observation chunk
        validate_action_chunk(actions, validation_env)
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)

            if action_idx != len(actions) - 1:
                if TASK_ENV.is_episode_end():
                    return
                obs = TASK_ENV.get_obs()  # Get Observation
                model_client.call(func_name="update_obs", obs=obs)


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    validation_env = _validation_env(TASK_ENV)

    while not TASK_ENV.is_episode_end():  # Check whether the episode ends
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        if len(env_idx_list) == 0:
            break
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)  # Get Batch Observation

        model_client.call(func_name="update_obs_batch", obs=obs_list)  # Update Observation
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)
        chunk_size = validate_action_batch(actions, len(env_idx_list), validation_env)

        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]

            TASK_ENV.take_action_batch(current_action_list, env_idx_list)

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running]

            actions = [actions[i] for i in active_batch_idx]
            env_idx_list = [env_idx_list[i] for i in active_batch_idx]
            if not env_idx_list:
                break
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list))
