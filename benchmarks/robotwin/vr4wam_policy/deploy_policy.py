# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import json
import logging
import os
import sys
import time
import inspect
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vr4wam.datasets.lerobot.processors.vr4wam_processor import VR4WAMProcessor
from vr4wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from vr4wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from vr4wam.utils.model_input import observation_input_dtype

logger = logging.getLogger(__name__)


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_sim_cfg_name(sim_cfg_path: Optional[str], sim_cfg_name: Optional[str]) -> str:
    configs_root = (PROJECT_ROOT / "configs").resolve()
    if not _is_none_like(sim_cfg_path):
        cfg_path = Path(str(sim_cfg_path)).expanduser().resolve()
        try:
            relative = cfg_path.relative_to(configs_root)
        except ValueError as exc:
            raise ValueError(
                f"`sim_cfg_path` must be under {configs_root}, got: {cfg_path}"
            ) from exc
        return relative.as_posix()

    if _is_none_like(sim_cfg_name):
        return "sim_robotwin.yaml"
    return str(sim_cfg_name)


def _parse_sim_overrides(value: Any) -> list[str]:
    """The model-defining Hydra overrides of the evaluated checkpoint (a JSON list from the eval entrypoint)."""
    if _is_none_like(value):
        return []
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError("sim_overrides must be a list of Hydra overrides, e.g. ['benchmark=robotwin', 'space=vjepa21'].")
    return list(value)


def _compose_sim_cfg(
    sim_cfg_path: Optional[str],
    sim_cfg_name: Optional[str],
    sim_overrides: Any,
) -> DictConfig:
    config_name = _resolve_sim_cfg_name(sim_cfg_path=sim_cfg_path, sim_cfg_name=sim_cfg_name)
    configs_root = (PROJECT_ROOT / "configs").resolve()
    overrides = _parse_sim_overrides(sim_overrides)

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        cfg = compose(config_name=config_name, overrides=overrides)
    # Randomization is a training-only operation. Evaluation reconstructs the
    # same architecture and loads all learned tensors from the saved checkpoint.
    if cfg.model.get("_target_") in {
        "vr4wam.research.video_initialization.create_vr4wam_random_video",
        "vr4wam.research.video_initialization.create_vr4wam_random_backbones",
    }:
        cfg.model._target_ = "vr4wam.runtime.create_vr4wam"
        with open_dict(cfg.model):
            for key in ("random_video_seed", "random_action_seed"):
                if key in cfg.model:
                    del cfg.model[key]
    if (cfg.model.get("_target_") == "vr4wam.research.robotwin_c2r.create_robotwin26_vr4wam"
            and not cfg.model.get("skip_dit_load_from_pretrain", False)):
        with open_dict(cfg.model):
            cfg.model.skip_dit_load_from_pretrain = True
            cfg.model.action_dit_pretrained_path = None
    return cfg


def _resolve_dataset_stats_path(dataset_stats_path: Optional[str]) -> Path:
    if _is_none_like(dataset_stats_path):
        raise FileNotFoundError(
            "`dataset_stats_path` is required. "
            "Please pass it from eval entrypoint overrides."
        )
    resolved = Path(str(dataset_stats_path)).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset stats path not found: {resolved}")
    return resolved


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


ROBOTWIN_IMAGE_PREPROCESS_MODES = {"legacy_direct", "train_equivalent"}


def _normalize_image_preprocess_mode(mode: Any) -> str:
    normalized = str(mode).strip().lower()
    if normalized not in ROBOTWIN_IMAGE_PREPROCESS_MODES:
        raise ValueError(
            f"Unsupported RoboTwin image_preprocess_mode: {mode!r}. "
            f"Expected one of: {sorted(ROBOTWIN_IMAGE_PREPROCESS_MODES)}."
        )
    return normalized


def _build_legacy_robotwin_image_tensor(obs_data: Dict[str, Any]) -> torch.Tensor:
    head = _resize_rgb(obs_data["head_camera"]["rgb"], (320, 256))
    left = _resize_rgb(obs_data["left_camera"]["rgb"], (160, 128))
    right = _resize_rgb(obs_data["right_camera"]["rgb"], (160, 128))
    bottom = np.concatenate([left, right], axis=1)
    image = np.concatenate([head, bottom], axis=0)
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)


def _build_train_equivalent_robotwin_image_tensor(obs_data: Dict[str, Any]) -> torch.Tensor:
    import torchvision.transforms.functional as transforms_F

    camera_keys = ("head_camera", "left_camera", "right_camera")
    cameras = []
    for key in camera_keys:
        image = np.asarray(obs_data[key]["rgb"], dtype=np.uint8)
        image = np.ascontiguousarray(image)
        camera = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        camera = camera / 255.0
        camera = transforms_F.resize(
            camera,
            size=[240, 320],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        cameras.append(camera)

    head = transforms_F.resize(
        cameras[0],
        size=[256, 320],
        interpolation=transforms_F.InterpolationMode.BILINEAR,
        antialias=True,
    )
    left = transforms_F.resize(
        cameras[1],
        size=[128, 160],
        interpolation=transforms_F.InterpolationMode.BILINEAR,
        antialias=True,
    )
    right = transforms_F.resize(
        cameras[2],
        size=[128, 160],
        interpolation=transforms_F.InterpolationMode.BILINEAR,
        antialias=True,
    )
    bottom = torch.cat([left, right], dim=-1)
    return torch.cat([head, bottom], dim=-2)


def _build_robotwin_image_tensor(
    obs_data: Dict[str, Any],
    image_preprocess_mode: str,
) -> torch.Tensor:
    mode = _normalize_image_preprocess_mode(image_preprocess_mode)
    if mode == "legacy_direct":
        return _build_legacy_robotwin_image_tensor(obs_data)
    return _build_train_equivalent_robotwin_image_tensor(obs_data)


def _active_action_dim(interface, eef_control: bool) -> Optional[int]:
    """Active dimensions of a padded joint action head, or None when the whole prediction is the action.

    RoboTwin joint policies fine-tuned from a pretrained 26-D head predict 26 dimensions and act through the
    first 14 (``robotwin_joint14_26d_v1``); policies without an interface keep the whole prediction, and EEF
    interfaces decode their own 20 dimensions.
    """
    if eef_control or not isinstance(interface, dict) or "active_dim" not in interface:
        return None
    return int(interface["active_dim"])


class WorldActionRobotWinPolicy:
    def __init__(
        self,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: str,
        dataset_stats_path: Path,
        device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        timing_enabled: bool,
        num_video_frames: int,
        image_preprocess_mode: str,
    ) -> None:
        model_cfg_copy = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        model_cfg_copy.load_text_encoder = True

        self.model = instantiate(model_cfg_copy, model_dtype=model_dtype, device=device)
        self.model.load_checkpoint(checkpoint_path)
        self.model = self.model.to(device).eval()
        from vr4wam.research.robotwin_c2r import ACTION_INTERFACE, RELATIVE_ACTION_INTERFACE

        interface = getattr(self.model, "action_interface", None)
        self.eef_control = interface in (ACTION_INTERFACE, RELATIVE_ACTION_INTERFACE)
        # Relative targets are composed with the observation the chunk was predicted from.
        self.eef_relative = interface == RELATIVE_ACTION_INTERFACE
        self.active_action_dim = _active_action_dim(interface, self.eef_control)

        self.processor: VR4WAMProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)
        if self.eef_control:
            from vr4wam.datasets.lerobot.transforms.robotwin_eef import (
                EEF16To20,
                EEF16ToRelativeCanonical,
            )

            expected = EEF16ToRelativeCanonical if self.eef_relative else EEF16To20
            transforms = self.processor.action_state_transforms or []
            if len(transforms) != 1 or type(transforms[0]) is not expected:
                raise ValueError("RoboTwin EEF checkpoint requires its matching EEF processor")
            self.eef_quaternion_order = transforms[0].quaternion_order

        self.action_horizon = int(action_horizon)
        self.replan_steps = int(max(1, min(replan_steps, action_horizon)))
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self.timing_enabled = bool(timing_enabled)
        self._num_video_frames = int(num_video_frames)
        self.image_preprocess_mode = _normalize_image_preprocess_mode(image_preprocess_mode)

        self.pending_actions: deque[np.ndarray] = deque()
        self.episode_count = 0
        self.step_count = 0
        self._timing_rollout = {"infer_s": 0.0, "sim_s": 0.0}

        logger.info(
            "Initialized WorldActionRobotWinPolicy | ckpt=%s | stats=%s | "
            "horizon=%d | replan=%d | image_preprocess=%s",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.replan_steps,
            self.image_preprocess_mode,
        )

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]

        state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor, reference: Optional[np.ndarray] = None) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")

        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        if getattr(self, "eef_control", False):
            from vr4wam.datasets.lerobot.transforms.robotwin_eef import simulator_eef_action

            denorm = normalizer.backward(action[..., :20].to(dtype=torch.float32, device="cpu"))
            transform = self.processor.action_state_transforms[0]
            if getattr(self, "eef_relative", False):
                if reference is None:
                    raise ValueError("Relative EEF actions need the observation they were predicted from")
                raw = transform.decode(denorm, torch.as_tensor(reference, dtype=torch.float32))
            else:
                raw = transform.decode(denorm)
            return simulator_eef_action(raw, self.eef_quaternion_order).numpy()
        active = getattr(self, "active_action_dim", None)
        if active is not None:
            action = action[..., :active]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def _build_robotwin_image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        obs_data = observation["observation"]
        image_tensor = _build_robotwin_image_tensor(
            obs_data,
            image_preprocess_mode=self.image_preprocess_mode,
        ).to(
            device=self.model.device,
            dtype=observation_input_dtype(self.model),
        )
        if self.image_preprocess_mode == "legacy_direct":
            image_tensor = image_tensor * (2.0 / 255.0) - 1.0
        else:
            image_tensor = image_tensor * 2.0 - 1.0
        return image_tensor

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image_tensor = self._build_robotwin_image_tensor(observation)
        if getattr(self, "eef_control", False):
            from vr4wam.datasets.lerobot.transforms.robotwin_eef import observation_eef16

            state_vector = observation_eef16(observation, self.eef_quaternion_order).numpy()
        else:
            state_vector = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        proprio = self._normalize_state(state_vector)

        prompt = DEFAULT_PROMPT.format(task=instruction)
        infer_kwargs = {
            "prompt": prompt,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        if "num_video_frames" in inspect.signature(self.model.infer_action).parameters:
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        with torch.no_grad():
            pred = self.model.infer_action(**infer_kwargs)
        if self.timing_enabled:
            self._timing_rollout["infer_s"] += time.perf_counter() - infer_t0

        action_tensor = pred["action"]  # [T, D]
        reference = state_vector if getattr(self, "eef_relative", False) else None
        action_chunk = self._denormalize_action(action_tensor, reference)[0]  # [T, D]
        return action_chunk

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        action_chunk = self._infer_action_chunk(observation=observation, instruction=instruction)
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError(
                    "Observation is required when action queue is empty "
                    "(replan step for vr4wam)."
                )
            instruction = task_env.get_instruction()
            self._fill_action_queue(observation=observation, instruction=instruction)

        if not self.pending_actions:
            logger.warning("No action generated; skip current eval step.")
            return

        action = self.pending_actions.popleft()
        sim_t0 = time.perf_counter() if self.timing_enabled else 0.0
        task_env.take_action(action, action_type="ee" if getattr(self, "eef_control", False) else "qpos")
        if self.timing_enabled:
            self._timing_rollout["sim_s"] += time.perf_counter() - sim_t0
        self.step_count += 1

    def reset_timing_rollout(self) -> None:
        self._timing_rollout["infer_s"] = 0.0
        self._timing_rollout["sim_s"] = 0.0

    def get_timing_rollout(self) -> Dict[str, float]:
        return {
            "infer_s": float(self._timing_rollout["infer_s"]),
            "sim_s": float(self._timing_rollout["sim_s"]),
        }

    def reset(self) -> None:
        if self.timing_enabled and self.step_count:
            # Opt-in timing measurement of the finished rollout (policy inference vs simulator).
            timing = self.get_timing_rollout()
            print(
                f"ROBOTWIN_POLICY_TIMING episode={self.episode_count} steps={self.step_count} "
                f"infer_s={timing['infer_s']:.3f} sim_s={timing['sim_s']:.3f}",
                flush=True,
            )
        self.pending_actions.clear()
        self.episode_count += 1
        self.step_count = 0
        self.reset_timing_rollout()


def encode_obs(observation: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return observation


def get_model(usr_args: Dict[str, Any]):
    sim_cfg_path = usr_args.get("sim_cfg_path")
    sim_cfg_name = usr_args.get("sim_cfg_name")
    cfg = _compose_sim_cfg(
        sim_cfg_path=sim_cfg_path,
        sim_cfg_name=sim_cfg_name,
        sim_overrides=usr_args.get("sim_overrides"),
    )

    checkpoint_path = usr_args.get("ckpt_setting")
    if _is_none_like(checkpoint_path):
        raise ValueError("`ckpt_setting` is required and must be a valid checkpoint path.")
    from vr4wam.hub import resolve_checkpoint, resolve_dataset_stats, use_hub_interfaces

    # A released model (hf://...) brings its dataset_stats.json and interfaces/ when none is given.
    use_hub_interfaces(cfg, checkpoint_path)
    usr_args["dataset_stats_path"] = resolve_dataset_stats(usr_args.get("dataset_stats_path"), checkpoint_path)
    checkpoint_path = resolve_checkpoint(checkpoint_path)
    if _is_none_like(usr_args.get("dataset_stats_path")):
        adjacent_stats = Path(os.path.abspath(os.path.expanduser(str(checkpoint_path)))).parent / "dataset_stats.json"
        if adjacent_stats.is_file():
            usr_args["dataset_stats_path"] = str(adjacent_stats)

    device = str(usr_args.get("device") or cfg.EVALUATION.get("device") or "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; fallback device to cpu.")
        device = "cpu"

    mixed_precision = str(usr_args.get("mixed_precision") or cfg.get("mixed_precision", "bf16"))
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    dataset_stats_path = _resolve_dataset_stats_path(
        dataset_stats_path=usr_args.get("dataset_stats_path"),
    )

    action_horizon = _parse_optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        eval_horizon = _parse_optional_int(cfg.EVALUATION.get("action_horizon"))
        action_horizon = eval_horizon if eval_horizon is not None else int(cfg.data.train.num_frames) - 1
    if action_horizon <= 0:
        raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

    replan_steps = _parse_optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = int(cfg.EVALUATION.get("replan_steps", 8))

    num_inference_steps = _parse_optional_int(usr_args.get("num_inference_steps"))
    if num_inference_steps is None:
        num_inference_steps = int(cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps))

    sigma_shift = _parse_optional_float(usr_args.get("sigma_shift"))
    if sigma_shift is None:
        sigma_shift = _parse_optional_float(cfg.EVALUATION.get("sigma_shift"))

    seed = _parse_optional_int(usr_args.get("seed"))
    text_cfg_scale = float(usr_args.get("text_cfg_scale", cfg.EVALUATION.get("text_cfg_scale", 1.0)))
    negative_prompt = str(usr_args.get("negative_prompt", cfg.EVALUATION.get("negative_prompt", "")))
    rand_device = str(usr_args.get("rand_device", cfg.EVALUATION.get("rand_device", "cpu")))
    tiled = _parse_bool(usr_args.get("tiled", cfg.EVALUATION.get("tiled", False)))
    timing_enabled = _parse_bool(
        usr_args.get("timing_enabled", cfg.EVALUATION.get("timing_enabled", False))
    )
    image_preprocess_mode = _normalize_image_preprocess_mode(
        usr_args.get(
            "image_preprocess_mode",
            cfg.EVALUATION.get("image_preprocess_mode", "train_equivalent"),
        )
    )

    policy = WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint_path),
        dataset_stats_path=dataset_stats_path,
        device=device,
        model_dtype=model_dtype,
        action_horizon=action_horizon,
        replan_steps=replan_steps,
        num_inference_steps=num_inference_steps,
        sigma_shift=sigma_shift,
        seed=seed,
        text_cfg_scale=text_cfg_scale,
        negative_prompt=negative_prompt,
        rand_device=rand_device,
        tiled=tiled,
        timing_enabled=timing_enabled,
        num_video_frames=(int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1,
        image_preprocess_mode=image_preprocess_mode,
    )
    return policy


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    obs = encode_obs(observation)
    model.step(TASK_ENV, obs)


def reset_model(model):
    model.reset()
