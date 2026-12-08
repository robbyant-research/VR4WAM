# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""VR4WAM policy for the RoboCasa eval, built from the task config, the checkpoint and its stats.

Mirrors ``benchmarks/libero/eval_libero_single.py`` (which imports LIBERO at module level, so it is
not imported here): compose ``train`` with the model overrides (benchmark=robocasa space=...) and the sim-config model overrides,
``instantiate(cfg.model, model_dtype, device)``, ``model.load_checkpoint``, the processor with the
checkpoint-adjacent ``dataset_stats.json``, the instruction encoded by T5 online through
``DEFAULT_PROMPT``, ``infer_action`` with the LIBERO kwargs, ``processor.decode_action``.

RoboCasa differs from LIBERO only after decoding: ``RoboCasa26Processor.decode_action`` already
returns the raw RoboCasa command (gripper -1 open / +1 close, the training data's convention), so the
LIBERO ``*2-1`` / invert / binarize gripper post-processing is not applied (Cosmos applies none either).
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch

# The model overrides of configs/sim_libero.yaml and sim_robotwin.yaml, applied to the training task.
EVAL_MODEL_OVERRIDES = (
    "model.load_text_encoder=true",
    "model.skip_dit_load_from_pretrain=true",
    "model.action_dit_pretrained_path=null",
    "model.redirect_common_files=false",
)
PROCESSOR_TARGET = "vr4wam.datasets.lerobot.processors.robocasa26_processor.RoboCasa26Processor"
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
    """The RoboCasa26 interface the eval relies on; returns the derived inference settings."""
    train = cfg.data.train
    problems = []
    if train.processor._target_ != PROCESSOR_TARGET:
        problems.append(f"processor {train.processor._target_}")
    if list(train.video_size) != [384, 320] or train.concat_multi_camera != "robotwin":
        problems.append(f"canvas {list(train.video_size)} {train.concat_multi_camera}")
    if [m.key for m in train.shape_meta.images] != ["agentview_left", "agentview_right", "eye_in_hand"]:
        problems.append("camera keys")
    if (train.shape_meta.action[0].raw_shape, train.shape_meta.state[0].raw_shape) != (7, 8):
        problems.append("action/state raw dims")
    if cfg.get("injection", {}).get("name") or cfg.get("multiview", {}).get("name"):
        problems.append("legacy injection/multiview attachments are not supported")
    num_frames, ratio = int(train.num_frames), int(train.action_video_freq_ratio)
    if num_frames - 1 != 32:
        problems.append(f"action horizon {num_frames - 1} != 32")
    if problems:
        raise ValueError("RoboCasa eval config mismatch: " + "; ".join(problems))
    return {"action_horizon": num_frames - 1, "num_video_frames": (num_frames - 1) // ratio + 1,
            "num_inference_steps": int(cfg.eval_num_inference_steps),
            "model_dtype": DTYPES[str(cfg.get("mixed_precision", "bf16")).strip().lower()]}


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
        raise ValueError("RoboCasa eval expects one merged action key and one merged state key")
    validate = getattr(model, "validate_dataset_stats_contract", None)
    if callable(validate):
        validate(dataset_stats, action_key=action_meta[0]["key"])
    processor.set_normalizer_from_stats(dataset_stats)
    return processor


class VR4WAMRoboCasaPolicy:
    """``predict(views, proprio, instruction, seed) -> (32, 7)`` around one VR4WAM model."""

    def __init__(self, *, cfg, model, processor):
        from vr4wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from vr4wam.utils.model_input import observation_input_dtype

        settings = check_eval_config(cfg)
        self.cfg, self.model, self.processor = cfg, model, processor
        self.prompt_template = DEFAULT_PROMPT
        self.action_horizon = settings["action_horizon"]
        self.num_inference_steps = settings["num_inference_steps"]
        self.input_dtype = observation_input_dtype(model)
        self.state_key = processor.shape_meta["state"][0]["key"]
        params = inspect.signature(model.infer_action).parameters
        self.extra_kwargs = {}
        if "num_video_frames" in params:
            self.extra_kwargs["num_video_frames"] = settings["num_video_frames"]
        for name in ("predictive_readout_mode", "fusion_condition_mode"):
            if name in params:
                self.extra_kwargs[name] = "full"
        self.settings = {**{k: (str(v) if k == "model_dtype" else v) for k, v in settings.items()},
                         "input_dtype": str(self.input_dtype), "extra_kwargs": dict(self.extra_kwargs)}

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
        model.load_checkpoint(str(checkpoint))
        model = model.to(device).eval()
        processor = build_processor(cfg, load_dataset_stats_from_json(str(dataset_stats)), model)
        return cls(cfg=cfg, model=model, processor=processor)

    def normalize_proprio(self, proprio) -> torch.Tensor:
        """eval_libero_single._normalize_proprio: state transforms (none for RoboCasa) then min/max."""
        batch = {"state": {self.state_key: torch.as_tensor(np.asarray(proprio), dtype=torch.float32).unsqueeze(0)}}
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        return batch["state"][self.state_key]

    def input_image(self, images: dict) -> torch.Tensor:
        canvas = self.processor.model_input_image(images)
        if tuple(canvas.shape) != CANVAS_SHAPE:
            raise ValueError(f"RoboCasa canvas shape {tuple(canvas.shape)} != {CANVAS_SHAPE}")
        return canvas.to(device=self.model.device, dtype=self.input_dtype)

    def decode(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        decoded = self.processor.decode_action(action.to(dtype=torch.float32, device="cpu")).numpy()[0]
        if decoded.shape != (self.action_horizon, 7) or not np.isfinite(decoded).all():
            raise ValueError(f"decoded action chunk {decoded.shape} is not a finite ({self.action_horizon}, 7) array")
        return decoded

    @torch.no_grad()
    def predict(self, images: dict, proprio, instruction: str, *, seed: int) -> np.ndarray:
        """``(32, 7)`` raw RoboCasa actions for upright views, the 8-D state and the env instruction."""
        pred = self.model.infer_action(
            prompt=self.prompt_template.format(task=instruction),
            input_image=self.input_image(images),
            action_horizon=self.action_horizon,
            negative_prompt="",
            text_cfg_scale=1.0,
            num_inference_steps=self.num_inference_steps,
            proprio=self.normalize_proprio(proprio),
            sigma_shift=None,
            seed=int(seed),
            rand_device="cpu",
            tiled=False,
            **self.extra_kwargs,
        )
        return self.decode(pred["action"])
