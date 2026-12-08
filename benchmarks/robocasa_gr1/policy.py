# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""VR4WAM policy for the RoboCasa-GR1 eval, built from the training overrides, the checkpoint and its stats.

As ``benchmarks/robocasa/policy.py``: compose ``train`` with the model overrides (benchmark=robocasa_gr1_finetune
space=...) and the evaluation overrides below, build the model, load the checkpoint, and set the processor from the
``dataset_stats.json`` of the run. ``RoboCasaGR1Joint29Processor.decode_action`` returns absolute joint targets.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch

from vr4wam.research.robocasa_gr1_finetune import ROBOCASA_GR1_ACTION_DIM, ROBOCASA_GR1_PROPRIO_DIM

EVAL_MODEL_OVERRIDES = (
    "model.load_text_encoder=true",
    "model.skip_dit_load_from_pretrain=true",
    "model.action_dit_pretrained_path=null",
    "model.redirect_common_files=false",
)
PROCESSOR_TARGET = (
    "vr4wam.datasets.lerobot.processors.robocasa_gr1_joint29_processor.RoboCasaGR1Joint29Processor"
)
DTYPES = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
CANVAS_SHAPE = (1, 3, 384, 320)


def compose_eval_config(config_dir, overrides):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(config_dir).resolve())):
        return compose(config_name="train", overrides=[*overrides, *EVAL_MODEL_OVERRIDES])


def check_eval_config(cfg) -> dict:
    """The RoboCasa-GR1 interface the eval relies on; returns the derived inference settings."""
    train = cfg.data.train
    problems = []
    if train.processor._target_ != PROCESSOR_TARGET:
        problems.append(f"processor {train.processor._target_}")
    if list(train.video_size) != [384, 320] or train.concat_multi_camera != "robotwin":
        problems.append(f"canvas {list(train.video_size)} {train.concat_multi_camera}")
    if [m.key for m in train.shape_meta.images] != ["ego_view"]:
        problems.append(f"camera keys {[m.key for m in train.shape_meta.images]}")
    if (
        int(train.shape_meta.action[0].raw_shape),
        int(train.shape_meta.action[0].shape),
        int(train.shape_meta.state[0].raw_shape),
        int(train.shape_meta.state[0].shape),
    ) != (ROBOCASA_GR1_ACTION_DIM, ROBOCASA_GR1_ACTION_DIM, ROBOCASA_GR1_PROPRIO_DIM, ROBOCASA_GR1_PROPRIO_DIM):
        problems.append("action/state dims must all be 29")
    if int(cfg.model.action_dit_config.action_dim) != ROBOCASA_GR1_ACTION_DIM:
        problems.append(f"model action_dim {cfg.model.action_dit_config.action_dim} != 29")
    if int(cfg.model.proprio_dim) != ROBOCASA_GR1_PROPRIO_DIM:
        problems.append(f"model proprio_dim {cfg.model.proprio_dim} != 29")
    if cfg.get("injection", {}).get("name") or cfg.get("multiview", {}).get("name"):
        problems.append("legacy injection/multiview attachments are not supported")
    num_frames, ratio = int(train.num_frames), int(train.action_video_freq_ratio)
    if num_frames - 1 != 32:
        problems.append(f"action horizon {num_frames - 1} != 32")
    if problems:
        raise ValueError("RoboCasa-GR1 eval config mismatch: " + "; ".join(problems))
    return {
        "action_horizon": num_frames - 1,
        "num_video_frames": (num_frames - 1) // ratio + 1,
        "num_inference_steps": int(cfg.eval_num_inference_steps),
        "model_dtype": DTYPES[str(cfg.get("mixed_precision", "bf16")).strip().lower()],
    }


def staged_model_files(cfg) -> list[str]:
    """Files the model constructor opens besides the checkpoint (teacher weights, PCA artifacts)."""
    from omegaconf import OmegaConf

    variant = OmegaConf.to_container(cfg.model.get("variant_config", {}) or {}, resolve=True)
    paths = []
    teacher = variant.get("state_teacher_config") or {}
    if teacher.get("model_id"):
        paths.append(str(teacher["model_id"]))
    projection = variant.get("state_projection_config") or {}
    if projection.get("artifact_path"):
        paths.append(str(projection["artifact_path"]))
    for space in variant.get("spaces", []) or []:
        # A coupled space names the file of its interface; its encoder's weights are named by the space's profile.
        if space.get("encoder_artifact"):
            paths.append(str(space["encoder_artifact"]))
        if space.get("name") and space["name"] != "wan_vae":
            from vr4wam.research.single_space_profiles import get_single_space_profile

            profile = get_single_space_profile(str(space["name"]))
            if profile.teacher_name is not None and (profile.teacher_config or {}).get("model_id"):
                paths.append(str(profile.teacher_config["model_id"]))
    return list(dict.fromkeys(paths))


def build_processor(cfg, dataset_stats: dict, model=None):
    from hydra.utils import instantiate

    processor = instantiate(cfg.data.train.processor).eval()
    action_meta, state_meta = processor.shape_meta["action"], processor.shape_meta["state"]
    if len(action_meta) != 1 or len(state_meta) != 1:
        raise ValueError("RoboCasa-GR1 eval expects one merged action key and one merged state key")
    validate = getattr(model, "validate_dataset_stats_contract", None)
    if callable(validate):
        validate(dataset_stats, action_key=action_meta[0]["key"])
    processor.set_normalizer_from_stats(dataset_stats)
    return processor


class VR4WAMRoboCasaGR1Policy:
    """``predict(images, state29, instruction, seed) -> (32, 29)`` around one VR4WAM model."""

    def __init__(self, *, cfg, model, processor):
        from vr4wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from vr4wam.utils.model_input import observation_input_dtype

        settings = check_eval_config(cfg)
        self.cfg, self.model, self.processor = cfg, model, processor
        self.prompt_template = DEFAULT_PROMPT
        self.action_horizon = settings["action_horizon"]
        self.num_inference_steps = settings["num_inference_steps"]
        self.input_dtype = observation_input_dtype(model)
        params = inspect.signature(model.infer_action).parameters
        self.extra_kwargs = {}
        if "num_video_frames" in params:
            self.extra_kwargs["num_video_frames"] = settings["num_video_frames"]
        for name in ("predictive_readout_mode", "fusion_condition_mode"):
            if name in params:
                self.extra_kwargs[name] = "full"
        self.settings = {
            **{k: (str(v) if k == "model_dtype" else v) for k, v in settings.items()},
            "input_dtype": str(self.input_dtype),
            "extra_kwargs": dict(self.extra_kwargs),
        }

    @classmethod
    def build(cls, *, overrides, config_dir, checkpoint, dataset_stats=None, device: str = "cuda"):
        import os

        from hydra.utils import instantiate

        from vr4wam.checkpoint_io import resolve_artifact_path
        from vr4wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from vr4wam.hub import resolve_checkpoint, resolve_dataset_stats, use_hub_interfaces

        cfg = compose_eval_config(config_dir, overrides)
        use_hub_interfaces(cfg, checkpoint)
        dataset_stats = resolve_dataset_stats(dataset_stats, checkpoint)
        checkpoint = resolve_checkpoint(checkpoint)
        if dataset_stats in (None, "", "None", "null"):
            adjacent = Path(os.path.abspath(os.path.expanduser(str(checkpoint)))).parent / "dataset_stats.json"
            if not adjacent.is_file():
                raise FileNotFoundError(f"dataset_stats.json not found next to {checkpoint}; pass dataset_stats.")
            dataset_stats = adjacent
        settings = check_eval_config(cfg)
        missing = [p for p in staged_model_files(cfg) if not Path(p).exists() and resolve_artifact_path(p) is None]
        if missing:
            raise FileNotFoundError(f"model files not staged (cwd {Path.cwd()}): {missing}")
        model = instantiate(cfg.model, model_dtype=settings["model_dtype"], device=device)
        # No reset: the checkpoint must carry the RoboCasa-GR1 action interface and every tensor.
        model.load_checkpoint(str(checkpoint), reset_proprio=False)
        model = model.to(device).eval()
        processor = build_processor(cfg, load_dataset_stats_from_json(str(dataset_stats)), model)
        return cls(cfg=cfg, model=model, processor=processor)

    def normalize_proprio(self, state29) -> torch.Tensor:
        return self.processor.encode_state(np.asarray(state29, dtype=np.float32)).unsqueeze(0)

    def input_image(self, images: dict) -> torch.Tensor:
        canvas = self.processor.model_input_image(images)
        if tuple(canvas.shape) != CANVAS_SHAPE:
            raise ValueError(f"RoboCasa-GR1 canvas shape {tuple(canvas.shape)} != {CANVAS_SHAPE}")
        return canvas.to(device=self.model.device, dtype=self.input_dtype)

    def decode(self, action: torch.Tensor, state29) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        state = torch.as_tensor(np.asarray(state29, dtype=np.float32), dtype=torch.float32).reshape(1, 1, -1)
        decoded = self.processor.decode_action(action.to(dtype=torch.float32, device="cpu"), state).numpy()[0]
        if decoded.shape != (self.action_horizon, ROBOCASA_GR1_ACTION_DIM) or not np.isfinite(decoded).all():
            raise ValueError(
                f"decoded GR1 action chunk {decoded.shape} is not a finite "
                f"({self.action_horizon}, {ROBOCASA_GR1_ACTION_DIM}) array"
            )
        return decoded

    @torch.no_grad()
    def predict(self, images: dict, state29, instruction: str, *, seed: int) -> np.ndarray:
        """``(32, 29)`` absolute joint targets for one ego view, the 29-D state and the instruction."""
        pred = self.model.infer_action(
            prompt=self.prompt_template.format(task=instruction),
            input_image=self.input_image(images),
            action_horizon=self.action_horizon,
            negative_prompt="",
            text_cfg_scale=1.0,
            num_inference_steps=self.num_inference_steps,
            proprio=self.normalize_proprio(state29),
            sigma_shift=None,
            seed=int(seed),
            rand_device="cpu",
            tiled=False,
            **self.extra_kwargs,
        )
        return self.decode(pred["action"], state29)
