# Adapted from XPolicyLab (https://github.com/XPolicyLab/XPolicyLab), Apache-2.0.
# Modified for VR4WAM; see THIRD_PARTY_NOTICES.md.
"""XPolicyLab ``policy/FastWAM/model.py`` with an EE path for FastWAM EEF checkpoints.

Drop-in replacement for the upstream wrapper of XPolicyLab e17e8b09 (the submodule of RoboDojo 87c83151; the same
file at 5d0be149, the submodule of RoboDojo f57e163). The joint path is the upstream code line for line. The EE path serves the relative
canonical EEF models (RoboDojo post-training of the pretrained models):

    obs (ee mode)  -> benchmarks.robodojo.policy_adapter.deploy_observation: native RGB of cam_head /
                      cam_left_wrist / cam_right_wrist + the env-relative link6 poses (xyz + wxyz) and
                      open-fraction grippers as the deploy policy's ``endpose`` block
    deploy policy  -> benchmarks/robotwin/vr4wam_policy/deploy_policy.py (train-equivalent canvas, proprio,
                      10-step sampling, relative-canonical decode against the observed pose)
    EEF16 targets  -> benchmarks.robodojo.policy_adapter.ee_action_chunk -> unpack_robot_state(..., "ee")

The overlay installs this file as ``XPolicyLab/policy/FastWAM/model.py`` and ``deploy_ee.yml`` as ``deploy.yml``
(with ``sim_overrides`` set to the evaluated model's Hydra overrides) over the checkout nested at
``policy/FastWAM/FastWAM``.
"""

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)


POLICY_DIR = Path(__file__).resolve().parent
VR4WAM_ROOT = POLICY_DIR / "FastWAM"
VR4WAM_SRC = VR4WAM_ROOT / "src"


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in {"", "none", "null"}


def _standardize_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HWC image with 3 channels, got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.shape[:2] != (240, 320):
        image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    if image.shape != (240, 320, 3):
        raise ValueError(f"Expected standardized RGB shape (240, 320, 3), got {image.shape}")
    return image


def _load_adapter():
    """benchmarks/robodojo/policy_adapter.py of the nested FastWAM checkout, by path (no package lookup that the
    benchmark's own top-level modules could shadow)."""
    path = VR4WAM_ROOT / "benchmarks" / "robodojo" / "policy_adapter.py"
    spec = importlib.util.spec_from_file_location("fastwam_robodojo_policy_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _get_instruction(obs: dict, fallback: str) -> str:
    value = obs.get("task_instruction")
    if value is None:
        value = obs.get("instruction", obs.get("instructions"))
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else fallback
    if value is None:
        return fallback
    if hasattr(value, "item"):
        value = value.item()
    text = str(value).strip()
    return text if text else fallback


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        self.action_type = self.model_cfg["action_type"]
        if self.action_type not in {"joint", "ee"}:
            raise ValueError(f"FastWAM action_type must be 'joint' or 'ee', got {self.action_type!r}")
        self.env_cfg_type = self.model_cfg["env_cfg_type"]
        self.action_horizon = 1
        self.replan_steps = int(self.model_cfg.get("replan_steps") or 24)
        self.default_instruction = str(
            self.model_cfg.get("default_instruction")
            or self.model_cfg.get("prompt")
            or "follow the instruction"
        )
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.last_obs = None
        self.last_instruction = self.default_instruction
        self.model = None
        self._ee = self.action_type == "ee"
        self._adapter = _load_adapter() if self._ee else None

        self.allow_dummy_policy = _is_true(self.model_cfg.get("allow_dummy_policy", False))
        checkpoint_path = self.model_cfg.get("checkpoint_path") or self.model_cfg.get("ckpt_setting")
        dataset_stats_path = self.model_cfg.get("dataset_stats_path")

        for path in (str(VR4WAM_ROOT), str(VR4WAM_SRC)):
            if path not in sys.path:
                sys.path.insert(0, path)

        if self.allow_dummy_policy:
            print("[FastWAM] allow_dummy_policy=true; real checkpoint loading is skipped for debug flow only.")
            return

        if _is_none_like(checkpoint_path):
            raise FileNotFoundError("FastWAM requires checkpoint_path/ckpt_setting for real deployment.")
        from vr4wam.hub import is_hub_name, resolve_checkpoint, resolve_dataset_stats

        dataset_stats_path = resolve_dataset_stats(dataset_stats_path, checkpoint_path)
        resolved_ckpt = (
            str(resolve_checkpoint(checkpoint_path))
            if is_hub_name(checkpoint_path)
            else os.path.abspath(os.path.expanduser(str(checkpoint_path)))
        )
        if _is_none_like(dataset_stats_path):
            candidate_stats = Path(resolved_ckpt).parent / "dataset_stats.json"
            if candidate_stats.is_file():
                dataset_stats_path = str(candidate_stats)
        if _is_none_like(dataset_stats_path):
            raise FileNotFoundError("FastWAM requires dataset_stats_path for real deployment.")

        from benchmarks.robotwin.vr4wam_policy.deploy_policy import get_model

        upstream_cfg = dict(self.model_cfg)
        upstream_cfg["ckpt_setting"] = resolved_ckpt
        upstream_cfg["dataset_stats_path"] = os.path.abspath(os.path.expanduser(str(dataset_stats_path)))
        if _is_none_like(upstream_cfg.get("sim_cfg_name")):
            upstream_cfg["sim_cfg_name"] = "sim_robotwin.yaml"
        if _is_none_like(upstream_cfg.get("sim_overrides")):
            raise ValueError(
                "deploy.yml needs sim_overrides: the evaluated model's Hydra overrides, "
                "e.g. [benchmark=robodojo_finetune, space=vjepa21]"
            )
        self.model = get_model(upstream_cfg)
        self.action_horizon = int(self.model.action_horizon)
        self.replan_steps = int(self.model.replan_steps)

        eef_model = bool(getattr(self.model, "eef_control", False))
        if eef_model != self._ee:
            raise ValueError(
                f"Checkpoint is an {'EEF' if eef_model else 'joint'} policy but action_type={self.action_type!r}; "
                "EEF checkpoints run with action_type=ee, joint checkpoints with action_type=joint."
            )
        if self._ee:
            if not getattr(self.model, "eef_relative", False):
                raise ValueError("The RoboDojo EE path serves relative-canonical EEF checkpoints only")
            if self.model.image_preprocess_mode != "train_equivalent":
                raise ValueError("EEF checkpoints need image_preprocess_mode=train_equivalent (deploy.yml)")
            if list(self.robot_action_dim_info.get("ee_dim") or []) != [1, 1]:
                raise ValueError(f"Expected a dual-arm robot with one gripper value per arm, got {self.robot_action_dim_info}")
            print(f"[FastWAM] EE policy: model={upstream_cfg['sim_overrides']} horizon={self.action_horizon} "
                  f"replan={self.replan_steps} image_preprocess=train_equivalent")

    def _encode_obs_for_fastwam(self, obs: dict) -> dict:
        if self._ee:
            return self._adapter.deploy_observation(obs)
        vision = obs["vision"]
        adapted = {
            "observation": {
                "head_camera": {"rgb": _standardize_rgb(vision["cam_head"]["color"])},
                "left_camera": {"rgb": _standardize_rgb(vision["cam_left_wrist"]["color"])},
                "right_camera": {"rgb": _standardize_rgb(vision["cam_right_wrist"]["color"])},
            },
            "joint_action": {
                "vector": pack_robot_state(
                    obs,
                    self.action_type,
                    self.robot_action_dim_info,
                    source_type="obs",
                    state_type="state",
                ).astype(np.float32)
            },
        }
        return adapted

    def update_obs(self, obs):
        self.last_obs = self._encode_obs_for_fastwam(obs)
        self.last_instruction = _get_instruction(obs, self.default_instruction)

    def update_obs_batch(self, obs_list):
        if not obs_list:
            raise ValueError("update_obs_batch received an empty observation list.")
        self._batch_obs = {}
        self._batch_instruction = {}
        for obs in obs_list:
            env_idx = int(obs["env_idx"])
            self._batch_obs[env_idx] = self._encode_obs_for_fastwam(obs)
            self._batch_instruction[env_idx] = _get_instruction(obs, self.default_instruction)

    def _zero_actions(self):
        dim = sum(self.robot_action_dim_info["arm_dim"]) + sum(self.robot_action_dim_info["ee_dim"])
        if self._ee:
            dim = 7 * len(self.robot_action_dim_info["arm_dim"]) + sum(self.robot_action_dim_info["ee_dim"])
        zeros = np.zeros((self.replan_steps, dim), dtype=np.float32)
        return unpack_robot_state(zeros, self.action_type, self.robot_action_dim_info, source_type="obs")

    def _infer_actions(self, obs, instruction):
        if self.allow_dummy_policy:
            return self._zero_actions()
        if obs is None:
            raise ValueError("No observation is available. Call update_obs() before get_action().")
        action_chunk = self.model._infer_action_chunk(obs, instruction)
        if self._ee:
            action_chunk = self._adapter.ee_action_chunk(action_chunk, self.replan_steps)
            return unpack_robot_state(action_chunk, "ee", self.robot_action_dim_info, source_type="obs")
        action_chunk = np.asarray(action_chunk, dtype=np.float32)
        if action_chunk.ndim == 1:
            action_chunk = action_chunk[None, :]
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        action_chunk = action_chunk[:n_exec]
        return unpack_robot_state(action_chunk, self.action_type, self.robot_action_dim_info, source_type="obs")

    def get_action(self):
        return self._infer_actions(self.last_obs, self.last_instruction)

    def get_action_batch(self, env_idx_list):
        if not hasattr(self, "_batch_obs"):
            raise ValueError("No batch observation is available. Call update_obs_batch() first.")
        return [
            self._infer_actions(self._batch_obs[int(env_idx)], self._batch_instruction[int(env_idx)])
            for env_idx in env_idx_list
        ]

    def reset(self):
        self.last_obs = None
        self.last_instruction = self.default_instruction
        if self.model is not None:
            self.model.reset()
