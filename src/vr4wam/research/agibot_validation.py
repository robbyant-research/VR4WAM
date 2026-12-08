# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Fixed, deployment-conditioned action validation for world-action models trained on AgiBot.

Runtime must explicitly select AgiBotValidationTrainer and supply distinct
RobotVideoDataset wrappers over the frozen train/validation AgiBotWindowDataset.
Validation samples held-out actions; the AgiBot policy config also enables
paired Monte Carlo ID/OOD action loss. The older train-panel, fixed-sigma FM and reference
diagnostics require legacy_diagnostics=True.
Only smoke may reduce panel sizes or use a small manifest. The existing
``eval_num_inference_steps`` stays fixed across checkpoints. No video metric runs.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from vr4wam.datasets.lerobot.agibot_dataset import (
    ACTION_DIM,
    ACTION_LAYOUT,
    PROPRIO_DIM,
    AgiBotWindowDataset,
)
from vr4wam.datasets.lerobot.transforms.rotation import PoseRotationTransform
from vr4wam.datasets.lerobot import openwam80
from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition
from vr4wam.models.wan22.vr4wam_future_state import VR4WAMFutureState
from vr4wam.research.single_space_profiles import get_single_space_profile
from vr4wam.trainer import Wan22Trainer
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)
HORIZONS = (1, 10, 32)
SIGMAS = (0.1, 0.5, 0.9)
ACCURACY_THRESHOLDS = (0.5, 0.1)
ACCURACY_DEFINITION = "all_valid_dimensions_per_timestep_v1"
SPLITS = ("train", "validation")
VIEWS = ("prefix", "endpoint")
METHODS = (
    "sampled_normalized",
    "sampled_raw",
    *(f"fm_sigma_{sigma}" for sigma in SIGMAS),
    "hold_current_eef_raw",
    "train_mean_normalized",
    "train_mean_raw",
)
MIXED_UNIT_GROUPS = {"base_command", "waist_state"}
TARGET_OFFSETS = {
    name: (0 if name.endswith("command") else 1) for name in ACTION_LAYOUT
}
PANEL_COMPOSITION_CELLS = frozenset({
    (("agibot_vjepa21", "agibot_dinov3_4l"), "late_fusion"),
    (("wan_vae", "agibot_vjepa21"), "multi_stream"),
    (("wan_vae", "agibot_vjepa21"), "late_fusion"),
    (("agibot_vjepa21", "agibot_vggt_temporal"), "multi_stream"),
    (("agibot_vjepa21", "agibot_vggt_temporal"), "late_fusion"),
    (("wan_vae", "agibot_vggt_temporal"), "multi_stream"),
    (("wan_vae", "agibot_vggt_temporal"), "late_fusion"),
    (("agibot_vjepa21", "wan_vae"), "repa"),
    (("agibot_vjepa21", "wan_vae"), "late_fusion"),
    (("agibot_vjepa21", "wan_vae"), "fusion"),
    (("agibot_vjepa21", "wan_vae"), "multi_stream"),
    (("agibot_vjepa21", "agibot_siglip_4l"), "multi_stream"),
    (("agibot_vjepa21", "agibot_siglip_4l"), "late_fusion"),
    (("agibot_vjepa21", "wan_vae"), "dino_forcing"),
})


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _normalization_identity(dataset):
    normalizers = dataset.lerobot_dataset.processor.normalizer.normalizers
    return _digest(
        {
            category: {
                "scale": normalizers[category]["default"].scale.tolist(),
                "offset": normalizers[category]["default"].offset.tolist(),
                "stats": {
                    key: value.tolist()
                    for key, value in normalizers[category]["default"].stats.items()
                },
            }
            for category in ("action", "state")
        }
    )


def fixed_seed(seed, *identity):
    """Independent stable streams; neither rank nor checkpoint step enters them."""
    return int(_digest([seed, *identity])[:15], 16)


@dataclass(frozen=True)
class ValidationSettings:
    seed: int = 1729
    windows_per_episode: int = 4
    train_episodes_per_task: int = 5
    smoke: bool = False
    train_mean_reference: bool = True
    expected_train_per_task: int = 20
    expected_val_per_task: int = 5
    legacy_diagnostics: bool = False
    action_loss_mc_samples: int = 0  # Old replay configs retain their sampled-only protocol.

    def __post_init__(self):
        if type(self.action_loss_mc_samples) is not int or self.action_loss_mc_samples < 0:
            raise ValueError("action_loss_mc_samples must be a non-negative integer")
        if not self.smoke and self.action_loss_mc_samples not in (0, 4):
            raise ValueError("Outside smoke runs, the ID action loss uses four paired Monte Carlo draws")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("validation seed must be a nonnegative integer")
        for name, maximum in (
            ("windows_per_episode", 4),
            ("train_episodes_per_task", 5),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        if type(self.smoke) is not bool or type(self.train_mean_reference) is not bool:
            raise ValueError("smoke and train_mean_reference must be booleans")
        if type(self.legacy_diagnostics) is not bool:
            raise ValueError("legacy_diagnostics must be a boolean")
        for name in ("expected_train_per_task", "expected_val_per_task"):
            value = getattr(self, name)
            if type(value) is not int or value < self.train_episodes_per_task:
                raise ValueError(f"{name} must cover the fixed panel episode count")
        if not self.smoke and (
            self.seed,
            self.windows_per_episode,
            self.train_episodes_per_task,
        ) != (1729, 4, 5):
            raise ValueError(
                "Outside smoke runs, validation fixes seed=1729, windows=4, episodes=5"
            )

    @classmethod
    def from_config(cls, cfg):
        options = OmegaConf.select(cfg, "agibot_validation", default={})
        if OmegaConf.is_config(options):
            options = OmegaConf.to_container(options, resolve=True)
        return cls(**options)

    @property
    def splits(self):
        return SPLITS if self.legacy_diagnostics else ("validation",)

    @property
    def methods(self):
        return METHODS if self.legacy_diagnostics else METHODS[:2]


@dataclass(frozen=True)
class PanelWindow:
    split: str
    dataset: str
    episode_index: int
    frame_start: int
    dataset_index: int

    def seed(self, base, stream):
        return fixed_seed(
            base, self.split, self.dataset, self.episode_index, self.frame_start, stream
        )


def select_panels(manifest, settings=None):
    """Uniform whole train episodes; one random valid start per temporal stratum.

    Source offsets follow manifest order, while random choices follow episode
    identity. Reordering the manifest cannot change the chosen physical windows.
    """
    settings = settings or ValidationSettings()
    tasks = manifest["tasks"]
    if not settings.smoke and len(tasks) != 100:
        raise ValueError("AgiBot validation requires all 100 task directories outside smoke runs")
    offsets, seen, names = {}, set(), set()
    sizes = dict.fromkeys(SPLITS, 0)
    for task in tasks:
        name = task["dataset"]
        if name in names:
            raise ValueError("Repeated task directory")
        names.add(name)
        for split in SPLITS:
            episodes = task[split]
            expected = (settings.expected_train_per_task if split == "train"
                        else settings.expected_val_per_task)
            if not settings.smoke and len(episodes) != expected:
                raise ValueError(
                    f"The validation manifest requires {expected} {split} episodes per task"
                )
            if len(episodes) < settings.train_episodes_per_task:
                raise ValueError(
                    "Not enough episodes for a matched train/validation panel"
                )
            for record in episodes:
                key = (name, int(record["episode_index"]))
                if key in seen:
                    raise ValueError(
                        f"Repeated episode or train/validation overlap: {key}"
                    )
                seen.add(key)
                starts = int(record["length"]) - 32
                if starts < 1 or len(record["tasks"]) != 1:
                    raise ValueError(f"Invalid frozen episode: {key}")
                offsets[(split, *key)] = sizes[split]
                sizes[split] += starts
    if not tasks:
        raise ValueError("Empty AgiBot manifest")
    panels = {split: [] for split in SPLITS}
    for task in sorted(tasks, key=lambda row: row["dataset"]):
        name = task["dataset"]
        for split in SPLITS:
            episodes = sorted(task[split], key=lambda row: row["episode_index"])
            if split == "train" or settings.smoke:
                rng = random.Random(fixed_seed(settings.seed, split, name, "episodes"))
                episodes = sorted(
                    rng.sample(episodes, settings.train_episodes_per_task),
                    key=lambda row: row["episode_index"],
                )
            for record in episodes:
                episode_id = int(record["episode_index"])
                starts = int(record["length"]) - 32
                count = settings.windows_per_episode
                if starts < count:
                    raise ValueError(
                        "Not enough distinct valid starts; do not duplicate short episodes"
                    )
                rng = random.Random(
                    fixed_seed(settings.seed, split, name, episode_id, "windows")
                )
                for stratum in range(count):
                    start = rng.randrange(
                        stratum * starts // count, (stratum + 1) * starts // count
                    )
                    panels[split].append(
                        PanelWindow(
                            split,
                            name,
                            episode_id,
                            start,
                            offsets[split, name, episode_id] + start,
                        )
                    )
    return panels


@contextmanager
def preserve_evaluation_state(model, datasets):
    """Restore every module's mode, processor mode and training RNG on all exits."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    modes = [(module, module.training) for module in model.modules()]
    gradients = [
        (parameter, parameter.requires_grad) for parameter in model.parameters()
    ]
    processors, sources = {}, {}
    try:
        model.eval()
        for dataset in datasets:
            source = dataset.lerobot_dataset
            processor = source.processor
            processors.setdefault(id(processor), (processor, processor.is_train))
            sources.setdefault(id(source), (source, source.return_images))
            processor.eval()
            source._set_return_images(True)
        yield
    finally:
        # model.train() would incorrectly turn the frozen VAE/text modules on.
        for module, training in modes:
            module.training = training
        for parameter, enabled in gradients:
            parameter.requires_grad_(enabled)
        for processor, training in processors.values():
            processor.train() if training else processor.eval()
        for source, images in sources.values():
            source._set_return_images(images)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _seed_sample(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.random.default_generator.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


def _action_tensor(value, label):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must be a tensor")
    if value.ndim == 3 and value.shape[:2] == (1, 32):
        value = value[0]
    if value.ndim != 2 or value.shape[0] != 32 or value.shape[1] not in (ACTION_DIM, openwam80.DIM):
        raise ValueError(
            f"{label} must be [32,26] or [32,80] (optionally batch=1), got {tuple(value.shape)}"
        )
    return value.detach().to(device="cpu", dtype=torch.float32)


def inference_inputs(sample):
    """An explicit deployment whitelist; no GT target or future tensor is passed."""
    video, proprio = sample["video"], sample["proprio"]
    if video.ndim != 4 or video.shape[0] != 3 or video.shape[1] != 9:
        raise ValueError("AgiBot validation expects policy video [3,9,H,W]")
    if proprio.shape not in ((32, PROPRIO_DIM), (32, openwam80.DIM)):
        raise ValueError("AgiBot expects proprio [32,20] or unified [32,80]")
    context, mask = sample["context"], sample["context_mask"]
    if context.ndim != 2 or mask.shape != context.shape[:1]:
        raise ValueError("Expected cached text context [L,D] and mask [L]")
    result = {
        "prompt": None,
        "input_image": video[:, 0].contiguous().clone(),
        "proprio": proprio[0].contiguous().clone(),
        "context": context.clone(),
        "context_mask": mask.clone(),
        "action_horizon": 32,
        "num_video_frames": int(video.shape[1]),
    }
    if proprio.shape[-1] == openwam80.DIM:
        result["active_action_mask"] = ~sample["action_dim_is_pad"].bool().clone()
    return result


def infer_and_capture(model, sample, window, settings, inference_steps):
    """Capture predictive cache only for explicitly requested legacy FM probes."""
    inputs = dict(
        **inference_inputs(sample),
        num_inference_steps=inference_steps,
        seed=window.seed(settings.seed, "action"),
        predictive_video_seed=window.seed(settings.seed, "future"),
        rand_device="cpu",
    )
    if not settings.legacy_diagnostics:
        return _action_tensor(model.infer_action(**inputs)["action"], "inferred action"), {}
    original = model._predict_action_noise_with_cache
    captured = {}

    def observe(**kwargs):
        if not captured:
            captured.update(
                {
                    key: value
                    for key, value in kwargs.items()
                    if key not in {"latents_action", "timestep_action"}
                }
            )
        return original(**kwargs)

    with patch.object(model, "_predict_action_noise_with_cache", new=observe):
        output = model.infer_action(**inputs)
    required = {
        "context",
        "context_mask",
        "video_kv_cache",
        "attention_mask",
        "video_seq_len",
    }
    if not required <= captured.keys() or captured.keys() - required - {
        "expert_seq_len"
    }:
        raise RuntimeError("Policy did not use the expected cached action path of the world-action model")
    return _action_tensor(output["action"], "inferred action"), captured


def error_sums(prediction, target, valid, *, accuracy=False):
    """Sufficient statistics [view,horizon,(count,squared,absolute[,hits]),dim]."""
    prediction, target = (
        _action_tensor(prediction, "prediction"),
        _action_tensor(target, "target"),
    )
    valid = torch.as_tensor(valid, dtype=torch.bool, device="cpu")
    if valid.shape == (32,):
        valid = valid[:, None].expand_as(target)
    if valid.shape != target.shape:
        raise ValueError("Expected action validity [32] or [32,26]")
    delta = prediction.double() - target.double()
    if not torch.isfinite(delta[valid]).all():
        raise ValueError("Non-finite valid action error")
    delta = torch.where(valid, delta, 0.0)
    stat_count = 3 + len(ACCURACY_THRESHOLDS) if accuracy else 3
    sums = torch.zeros((2, 3, stat_count, target.shape[-1]), dtype=torch.float64)
    for view in range(2):
        for index, horizon in enumerate(HORIZONS):
            section = slice(0, horizon) if view == 0 else slice(horizon - 1, horizon)
            values = delta[section]
            sums[view, index, 0] = valid[section].sum(0)
            sums[view, index, 1] = values.square().sum(0)
            sums[view, index, 2] = values.abs().sum(0)
            if accuracy:
                for offset, threshold in enumerate(ACCURACY_THRESHOLDS, 3):
                    # Match the FP32 action representation at decimal boundaries.
                    boundary = prediction.new_tensor(threshold).double()
                    hits = valid[section] & (values.abs() <= boundary)
                    sums[view, index, offset] = hits.sum(0)
    return sums


def _accuracy_metrics(hits, count, *, per_dim=False):
    """Retain coordinate diagnostics under explicit, non-primary names."""
    total = count.sum()
    metrics = {"valid_coordinates": int(total)}
    for threshold, values in zip(ACCURACY_THRESHOLDS, hits):
        metrics[f"coordinate_hits@{threshold}"] = int(values.sum())
        metrics[f"coordinate_accuracy@{threshold}"] = (
            float(values.sum() / total) if total else None
        )
        if per_dim:
            metrics[f"hits_per_dim@{threshold}"] = values.long().tolist()
            metrics[f"accuracy_per_dim@{threshold}"] = [
                float(value / n) if n else None for value, n in zip(values, count)
            ]
    return metrics


def timestep_accuracy_sums(prediction, target, valid):
    """Count all-dimension hits before reducing time, windows, tasks or ranks.

    Shape: [view, horizon, (valid timesteps, hits...), overall + action groups].
    Masked dimensions do not participate; entirely masked timesteps do not count.
    """
    prediction = _action_tensor(prediction, "prediction")
    target = _action_tensor(target, "target")
    valid = torch.as_tensor(valid, dtype=torch.bool, device="cpu")
    if valid.shape == (32,):
        valid = valid[:, None].expand_as(target)
    if valid.shape != target.shape:
        raise ValueError("Expected action validity [32] or [32,26]")
    error = (prediction.double() - target.double()).abs()
    if not torch.isfinite(error[valid]).all():
        raise ValueError("Non-finite valid action error")
    layout = openwam80.LAYOUT if target.shape[-1] == openwam80.DIM else ACTION_LAYOUT
    groups = [slice(None), *(slice(start, end) for start, end in layout.values())]
    sums = torch.zeros(
        (len(VIEWS), len(HORIZONS), 1 + len(ACCURACY_THRESHOLDS), len(groups)),
        dtype=torch.float64,
    )
    for group_index, group in enumerate(groups):
        mask = valid[:, group]
        valid_steps = mask.any(-1)
        hits = [
            valid_steps & (
                (error[:, group] <= prediction.new_tensor(threshold).double()) | ~mask
            ).all(-1)
            for threshold in ACCURACY_THRESHOLDS
        ]
        for view in range(len(VIEWS)):
            for index, horizon in enumerate(HORIZONS):
                section = slice(0, horizon) if view == 0 else slice(horizon - 1, horizon)
                sums[view, index, 0, group_index] = valid_steps[section].sum()
                for offset, values in enumerate(hits, 1):
                    sums[view, index, offset, group_index] = values[section].sum()
    return sums


def _timestep_accuracy_metrics(sums):
    count, *hits = sums
    metrics = {"valid_timesteps": int(count)}
    for threshold, value in zip(ACCURACY_THRESHOLDS, hits):
        metrics[f"hits@{threshold}"] = int(value)
        metrics[f"accuracy@{threshold}"] = float(value / count) if count else None
    return metrics


def summarize_errors(sums, *, raw=False, timestep_sums=None):
    """Reduce sums, never rank/window RMSEs; raw mixed-unit groups stay per-axis."""
    accuracy = not raw and sums.shape[-2] == 3 + len(ACCURACY_THRESHOLDS)
    layout = openwam80.LAYOUT if sums.shape[-1] == openwam80.DIM else ACTION_LAYOUT
    result = {}
    for view, view_name in enumerate(VIEWS):
        result[view_name] = {}
        for index, horizon in enumerate(HORIZONS):
            count, squared, absolute = sums[view, index, :3]
            groups = {}
            for group_index, (name, (start, end)) in enumerate(layout.items(), 1):
                counts = count[start:end]
                if not counts.any():
                    continue
                mse = squared[start:end] / counts.clamp_min(1)
                mae = absolute[start:end] / counts.clamp_min(1)
                group = {
                    "count_per_dim": counts.int().tolist(),
                    "mse_per_dim": [
                        float(v) if n else None for v, n in zip(mse, counts)
                    ],
                    "mae_per_dim": [
                        float(v) if n else None for v, n in zip(mae, counts)
                    ],
                }
                if not raw or name not in MIXED_UNIT_GROUPS:
                    group.update(
                        mse=float(squared[start:end].sum() / counts.sum()),
                        mae=float(absolute[start:end].sum() / counts.sum()),
                    )
                if accuracy:
                    group.update(
                        _accuracy_metrics(
                            sums[view, index, 3:, start:end], counts, per_dim=True
                        )
                    )
                    if timestep_sums is not None:
                        group.update(_timestep_accuracy_metrics(
                            timestep_sums[view, index, :, group_index]
                        ))
                if raw and name in ("left_xyz", "right_xyz"):
                    if not torch.equal(counts, counts[0].expand_as(counts)):
                        raise ValueError(
                            "Positional RMSE needs equally valid XYZ components"
                        )
                    group["position_rmse_m"] = math.sqrt(
                        float(squared[start:end].sum() / counts[0])
                    )
                groups[name] = group
            metrics = {"groups": groups}
            if not raw and count.any():
                metrics.update(
                    mse=float(squared.sum() / count.sum()),
                    mae=float(absolute.sum() / count.sum()),
                )
            if accuracy:
                metrics.update(_accuracy_metrics(sums[view, index, 3:], count))
                if timestep_sums is not None:
                    metrics.update(_timestep_accuracy_metrics(
                        timestep_sums[view, index, :, 0]
                    ))
            result[view_name][f"h{horizon}"] = metrics
    return result


def hold_current_eef(raw_sample):
    """Only explicit achieved EEF fields qualify, never action/proprio guesses.

    raw_window exposes current-only [2,3] position and [2,4] xyzw orientation.
    Missing fields remain explicit zero coverage; partial position-only coverage
    does not imply a gripper/base/waist/head hold baseline.
    """
    prediction = torch.zeros((32, ACTION_DIM))
    valid = torch.zeros_like(prediction, dtype=torch.bool)

    def current(field, width):
        value = raw_sample.get(f"observation.states.end.{field}")
        if value is None:
            return None
        value = torch.as_tensor(value, dtype=torch.float32)
        if value.shape != (2, width) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid current achieved EEF {field}")
        return value

    position = current("position", 3)
    quaternion = current("orientation", 4)
    if position is not None:
        for arm, name in enumerate(("left_xyz", "right_xyz")):
            start, end = ACTION_LAYOUT[name]
            prediction[:, start:end] = position[arm]
            valid[:, start:end] = True
    if quaternion is not None:
        if (torch.linalg.vector_norm(quaternion, dim=-1) < 1e-6).any():
            raise ValueError("Invalid current achieved EEF quaternion")
        rotation = PoseRotationTransform("quaternion_to_rotation_6d", {})._forward(
            torch.cat((torch.zeros(2, 3), quaternion), dim=-1)
        )[:, 3:]
        for arm, name in enumerate(("left_rotation6d", "right_rotation6d")):
            start, end = ACTION_LAYOUT[name]
            prediction[:, start:end] = rotation[arm]
            valid[:, start:end] = True
    return prediction, valid


def evaluate_window(
    model, sample, raw_sample, window, settings, normalizer, inference_steps
):
    prediction, cache = infer_and_capture(
        model, sample, window, settings, inference_steps
    )
    target = _action_tensor(sample["action"], "normalized target")
    valid = ~sample["action_is_pad"].bool()
    if valid.shape != (32,) or not valid.all():
        raise ValueError("Fixed panels must contain complete unpadded action windows")
    if target.shape[-1] == openwam80.DIM:
        if settings.legacy_diagnostics:
            raise ValueError("Legacy 26D probes are not defined for the OpenWAM80 interface")
        dim_pad = torch.as_tensor(sample["action_dim_is_pad"], dtype=torch.bool)
        if dim_pad.shape != (openwam80.DIM,):
            raise ValueError("Expected OpenWAM80 dimension mask")
        valid = valid[:, None] & ~dim_pad[None, :]
    elif (
        sample.get("action_dim_is_pad") is not None
        and torch.as_tensor(sample["action_dim_is_pad"]).any()
    ):
        raise ValueError("The fixed 26D AgiBot action has no padded dimensions")
    # The processor clamps normalized values to [-5, 5]. Inverting that target
    # would hide out-of-range held-out errors; retain the adapter's actual GT.
    raw_target = _action_tensor(raw_sample["action"]["default"], "raw target")
    raw_prediction = _action_tensor(
        normalizer.backward(prediction.unsqueeze(0)), "raw prediction"
    )
    output = {
        "sampled_normalized": error_sums(prediction, target, valid, accuracy=True),
        "sampled_timestep_accuracy": timestep_accuracy_sums(prediction, target, valid),
        "sampled_raw": error_sums(raw_prediction, raw_target, valid),
    }
    if not settings.legacy_diagnostics:
        return output
    clean = target.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
    noise = torch.randn(
        clean.shape,
        generator=torch.Generator(device="cpu").manual_seed(
            window.seed(settings.seed, "fm")
        ),
        dtype=torch.float32,
    ).to(clean)
    scheduler = model.train_action_scheduler
    for sigma in SIGMAS:
        timestep = torch.tensor(
            [sigma * scheduler.num_train_timesteps],
            device=clean.device,
            dtype=clean.dtype,
        )
        velocity = model._predict_action_noise_with_cache(
            latents_action=scheduler.add_noise(clean, noise, timestep),
            timestep_action=timestep,
            **cache,
        )
        output[f"fm_sigma_{sigma}"] = error_sums(
            velocity,
            scheduler.training_target(clean, noise, timestep),
            valid,
        )
    hold, hold_valid = hold_current_eef(raw_sample)
    output["hold_current_eef_raw"] = error_sums(hold, raw_target, hold_valid)
    if settings.train_mean_reference:
        mean = torch.as_tensor(normalizer.stats["mean"], dtype=torch.float32).expand(
            32, -1
        )
        output["train_mean_raw"] = error_sums(mean, raw_target, valid)
        output["train_mean_normalized"] = error_sums(
            normalizer.forward(mean), target, valid
        )
    return output


def _collective_status(accelerator, status):
    """Only small protocol/error objects are gathered; no ragged sample tensors."""
    if accelerator.num_processes == 1:
        return [status]
    if not torch.distributed.is_initialized():
        raise RuntimeError(
            "Multi-rank validation requires an initialized process group"
        )
    if torch.distributed.get_world_size() != accelerator.num_processes:
        raise RuntimeError("Validation process group size differs from Accelerator")
    gathered = [None] * accelerator.num_processes
    torch.distributed.all_gather_object(gathered, status)
    return gathered


def _raise_collective_errors(statuses):
    errors = [
        f"rank {rank}: {value['error']}"
        for rank, value in enumerate(statuses)
        if value.get("error")
    ]
    if errors:
        raise RuntimeError(
            "AgiBot validation failed; training cannot continue: " + "; ".join(errors)
        )


def _wandb_metrics(report):
    """Publish sampled holdout metrics and each explicitly measured action loss."""
    definition = report.get("protocol", {}).get(
        "sampled_normalized_accuracy", {}
    ).get("definition")
    metrics = {}
    for split in ("validation", "unseen_task"):
        if split not in report["splits"]:
            continue
        loss = report["splits"][split].get("loss_action")
        if loss is not None:
            if not math.isfinite(loss) or loss < 0:
                raise ValueError(f"{split} action loss must be finite and non-negative")
            metrics[f"eval/action/{split}/loss_action"] = loss
        sampled = report["splits"][split]["errors"]["sampled_normalized"]["prefix"]["h32"]
        prefix = f"eval/action/{split}/errors/sampled_normalized/prefix/h32"
        metrics[f"{prefix}/mse"] = sampled["mse"]
        if definition != ACCURACY_DEFINITION:
            continue  # Old coordinate hits cannot reconstruct timestep accuracy.
        for threshold in ACCURACY_THRESHOLDS:
            name = f"accuracy@{threshold}"
            value = sampled.get(name)
            if value is not None:  # Historical reports have no accuracy fields.
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"Sampled normalized {name} must be in [0,1]")
                metrics[f"{prefix}/timestep_{name}"] = value
    return metrics


class AgiBotValidationTrainer(Wan22Trainer):
    """No changes to base training, model inputs, runtime selection or job policy."""

    def __init__(self, model, train_dataset, val_dataset=None, *, cfg):
        self.agibot_settings = ValidationSettings.from_config(cfg)
        interface = getattr(train_dataset.lerobot_dataset, "proprio_interface", None)
        if getattr(model, "proprio_interface", None) != interface:
            raise ValueError("AgiBot model and dataset proprio interfaces differ")
        self.agibot_panels = self._prepare_panels(train_dataset, val_dataset)
        self.agibot_normalization_sha256 = _normalization_identity(train_dataset)
        super().__init__(model, train_dataset, val_dataset, cfg=cfg)
        self.agibot_inference_steps = self.eval_num_inference_steps
        self.agibot_unseen_dataset = None
        self._validate_model(self.accelerator.unwrap_model(self.model))

    def _prepare_unseen_dataset(self):
        manifest = OmegaConf.select(self.cfg, "agibot_unseen_validation.manifest_path")
        if not manifest:
            return None
        from vr4wam.research.agibot_unseen_validation import build_dataset

        if self.agibot_unseen_dataset is None:
            self.agibot_unseen_dataset = build_dataset(self.cfg)
        dataset = self.agibot_unseen_dataset
        source = dataset.lerobot_dataset
        train = self.train_dataset.lerobot_dataset
        if source.training_manifest != train.manifest or source.root.resolve() != train.root.resolve():
            raise ValueError("Unseen validation must use the original training manifest and data root")
        if source.proprio_interface != train.proprio_interface:
            raise ValueError("Unseen validation must reuse the training proprio interface")
        if _normalization_identity(dataset) != self.agibot_normalization_sha256:
            raise ValueError("Unseen validation must reuse original train normalization")
        return dataset

    def _prepare_panels(self, train, validation):
        if validation is None or validation is train:
            raise ValueError("AgiBot requires an explicit held-out validation dataset")
        sources = []
        for split, dataset in zip(SPLITS, (train, validation)):
            source = getattr(dataset, "lerobot_dataset", None)
            if not isinstance(source, AgiBotWindowDataset) or source.split != split:
                raise ValueError(
                    f"{split} must wrap the corresponding AgiBotWindowDataset"
                )
            if dataset.skip_padding_as_possible:
                raise ValueError("Fixed validation cannot use random padding retries")
            if source.processor.action_state_transforms:
                raise ValueError(
                    "AgiBot validation cannot apply extra action/state transforms"
                )
            source.validate_dataset_stats(source.processor.normalizer.stats)
            sources.append(source)
        if sources[0].manifest != sources[1].manifest:
            raise ValueError(
                "Train and validation must share the identical frozen manifest"
            )
        if sources[0].proprio_interface != sources[1].proprio_interface:
            raise ValueError("Train/validation proprio interfaces differ")
        if sources[0].root.resolve() != sources[1].root.resolve():
            raise ValueError(
                "Train and validation must share the same AgiBot source root"
            )
        for category in ("action", "state"):
            first, second = [
                source.processor.normalizer.normalizers[category]["default"]
                for source in sources
            ]
            for key in ("scale", "offset"):
                if not torch.equal(getattr(first, key), getattr(second, key)):
                    raise ValueError("Train/validation normalization differs")
            for key in ("min", "max", "mean", "std"):
                if not torch.equal(first.stats[key], second.stats[key]):
                    raise ValueError("Train/validation normalization statistics differ")
        panels = select_panels(sources[0].manifest, self.agibot_settings)
        for split, source in zip(SPLITS, sources):
            for row in panels[split]:
                episode, start = source.locate(row.dataset_index)
                record = source.records[episode]
                if (record["dataset"], record["episode_index"], start) != (
                    row.dataset,
                    row.episode_index,
                    row.frame_start,
                ):
                    raise ValueError("Manifest panel and adapter indices disagree")
        return panels

    def _validate_model(self, model):
        from vr4wam.research.representation.small_world_composition import (
            VR4WAMSmallWorldComposition,
        )

        single_space_interfaces = {
            "agibot_dinov3_4l": {
                (32, "pca"), (32, "semantic_vae"), (4096, "identity"),
            },
            "agibot_vjepa21": {(32, "pca"), (32, "semantic_vae"), (1408, "identity")},
            "agibot_siglip_4l": {(32, "pca"), (32, "semantic_vae"), (4096, "identity")},
            "agibot_fourrc_4l_global": {(32, "pca")},
            "agibot_flux2_ae_latent": {(32, "pca")},
            "agibot_wan_vae_latent": {(32, "pca")},
            "agibot_vggt_temporal": {
                (32, "pca"), (32, "semantic_vae"), (2048, "identity"),
            },
        }
        single_space = (
            isinstance(model, VR4WAMFutureState)
            and model.state_profile_name in single_space_interfaces
            and model.state_protocol == "wam1"
            and model.state_topology == "shared"
            and model.state_space == "dino"
            and (model.state_dim, model.state_projection_mode)
            in single_space_interfaces[model.state_profile_name]
        )
        # Composition skips VR4WAMFutureState.__init__ (no state teacher), so it is never native-tokenizer.
        native_teacher = (
            model._native_tokenizer()
            if isinstance(model, VR4WAMFutureState) and not isinstance(model, VR4WAMComposition)
            else None
        )
        # Second reconstruction space: FLUX.2 AE native states on the three-camera mosaic.
        native_tokenizer_state = (
            native_teacher is not None
            and native_teacher.profile.name == "flux2_ae"
            and getattr(native_teacher, "camera_layout", None) == "robotwin"
            and model.state_protocol == "wam1"
            and model.state_topology == "shared"
            and model.state_space == "dino"
            and (model.state_dim, model.state_projection_mode) == (128, "identity")
        )
        openwam_state = False  # the OpenWAM-state variant is not part of this release
        native_repa = (
            isinstance(model, VR4WAMComposition)
            and model.model_variant == "composition"
            and model.method == "repa"
            and model.space_names == ("wan_vae", "agibot_dinov3_4l")
            and model.state_dim == 32
        )
        native_dino_forcing = (
            isinstance(model, VR4WAMComposition)
            and model.model_variant == "composition"
            and model.method == "dino_forcing"
            and model.space_names == ("wan_vae", "agibot_dinov3_4l")
            and model.state_dim == 32
        )
        native_composition = native_repa or native_dino_forcing or (
            isinstance(model, VR4WAMComposition)
            and (
                (model.model_variant == "composition" and model.method in {"fusion", "multi_stream"})
                or (isinstance(model, VR4WAMSmallWorldComposition)
                    and model.model_variant == "small_world_composition"
                    and model.method == "late_fusion")
            )
            and model.space_names == ("wan_vae", "agibot_dinov3_4l")
            and model.state_dim == 32
        )
        vfm_composition = (
            isinstance(model, VR4WAMComposition)
            and model.model_variant == "composition"
            and (
                (model.space_names == ("agibot_vjepa21", "agibot_dinov3_4l")
                 and model.method in {"repa", "fusion", "multi_stream"})
                or (isinstance(model.space_names, tuple)
                    and model.space_names in {
                        ("agibot_vjepa21", "agibot_siglip_4l"),
                        ("agibot_vjepa21", "agibot_vggt_temporal"),
                        ("agibot_vjepa21", "agibot_fourrc_4l_global"),
                        ("agibot_dinov3_4l", "agibot_siglip_4l"),
                    }
                    and model.method in {"repa", "fusion"})
            )
            and model.state_dim == 32
        )
        pair_screening_composition = (
            isinstance(model, VR4WAMComposition)
            and model.model_variant == "composition"
            and model.method in {"fusion", "repa"}
            and isinstance(model.space_names, tuple)
            and model.space_names in {
                ("wan_vae", "agibot_vjepa21"),
                ("wan_vae", "agibot_siglip_4l"),
                ("wan_vae", "agibot_vggt_temporal"),
                ("wan_vae", "agibot_fourrc_4l_global"),
                ("wan_vae", "agibot_vjepa21", "agibot_vggt_temporal"),
                ("agibot_vjepa21", "agibot_siglip_4l"),
                ("agibot_vjepa21", "agibot_vggt_temporal"),
                ("agibot_vjepa21", "agibot_fourrc_4l_global"),
                ("agibot_dinov3_4l", "agibot_siglip_4l"),
            }
            and model.state_dim == 32
        )
        panel_composition = (
            isinstance(model, VR4WAMComposition)
            and isinstance(model.space_names, tuple)
            and (model.space_names, model.method) in PANEL_COMPOSITION_CELLS
            and (
                (model.method == "late_fusion"
                 and isinstance(model, VR4WAMSmallWorldComposition)
                 and model.model_variant == "small_world_composition")
                or (model.method != "late_fusion" and model.model_variant == "composition")
            )
            and model.state_dim == 32
        )
        if (
            (getattr(model, "model_variant", None) != "predictive_prefill"
             and not single_space and not native_tokenizer_state
             and not native_composition
             and not vfm_composition and not pair_screening_composition and not openwam_state
             and not panel_composition)
            or model.action_condition_denoise_steps != 0
            or model.action_condition_sigma != 1.0
            or model.injection is not None
            or model.action_expert.action_dim != (openwam80.DIM if getattr(model, "proprio_interface", None) == openwam80.INTERFACE else ACTION_DIM)
            or model.proprio_dim != (openwam80.DIM if getattr(model, "proprio_interface", None) == openwam80.INTERFACE else PROPRIO_DIM)
        ):
            raise ValueError(
                "This validator only supports the 26D/20D Wan2.2 VAE baseline without "
                "future-frame imagination, an AgiBot single-space model, or a native-Wan "
                "REPA/DINO Forcing/Fusion/Multi-stream/Small World composition"
            )
        if single_space or openwam_state or native_tokenizer_state:
            model._validate_future_state(require_teacher=True)
        if (
            native_composition or vfm_composition
            or pair_screening_composition or panel_composition
        ):
            # Structural checks only: target helpers belong to training preparation.
            model._validate_composition()
            names = model.space_names
            # Panel configurations may lead with V-JEPA; a native Wan auxiliary has no VFM profile.
            vfm_primary = vfm_composition or (panel_composition and names[0] != "wan_vae")
            wan_auxiliary = panel_composition and names[1:] == ("wan_vae",)
            if (
                not isinstance(names, tuple)
                or len(names) < 2
                or (names[0] != "wan_vae" and not vfm_primary)
                or any(name not in single_space_interfaces for name in (() if wan_auxiliary else names[1:]))
                or len(set(names)) != len(names)
                or model.state_dim != 32
            ):
                raise ValueError(
                    "AgiBot compositions require a native wan_vae or VFM primary "
                    "and distinct fixed AgiBot 32D auxiliary profiles"
                )
            specs = model._space_specs
            if (
                not isinstance(specs, list)
                or len(specs) != len(names)
                or any(
                    not isinstance(spec, dict) or spec.get("name") != name
                    for spec, name in zip(specs, names)
                )
                or (not vfm_primary and specs[0] != {"name": "wan_vae"})
                or (wan_auxiliary and specs[1] != {"name": "wan_vae"})
            ):
                raise ValueError("AgiBot composition target specs differ from the spaces")
            loss_enabled = self.agibot_settings.action_loss_mc_samples
            # Standalone sampled-only probes do not construct a full trainer config.
            if getattr(self, "cfg", None) is not None:
                loss_enabled = loss_enabled or OmegaConf.select(
                    self.cfg, "agibot_unseen_validation.action_loss_mc_samples", default=0,
                )
            vfm_names = tuple(name for name in names if name != "wan_vae")
            vfm_specs = [spec for spec, name in zip(specs, names) if name != "wan_vae"]
            if (pair_screening_composition or panel_composition) and any(
                spec.get("projection_kind") != "pca"
                or spec.get("target_mode") != "online"
                or not spec.get("encoder_artifact")
                or spec.get("cache_dir")
                or spec.get("dataset_contract_cache_dir")
                for spec in vfm_specs
            ):
                raise ValueError(
                    "AgiBot pair couplings require frozen PCA32 artifacts and online "
                    "held-out composition targets without training caches"
                )
            if loss_enabled and any(
                spec.get("target_mode", "cache") != "online" for spec in vfm_specs
            ):
                raise ValueError(
                    "Held-out action loss requires online held-out composition targets; "
                    "training target caches do not cover validation episodes"
                )
            profile = get_single_space_profile(names[0] if wan_auxiliary else names[1])
            for name in vfm_names:
                auxiliary = get_single_space_profile(name)
                if (
                    auxiliary.num_views != 3
                    or auxiliary.policy_grid != (12, 10)
                    or auxiliary.policy_camera_layout != "robotwin"
                ):
                    raise ValueError("AgiBot composition target camera/grid profile differs")
            for dataset in (self.train_dataset, self.val_dataset):
                meta, _ = model._dino_grid_contract(
                    batch_size=1, num_frames=9,
                    height=dataset.video_size[0],
                    width=dataset.video_size[1],
                )
                if (
                    tuple(meta["grid_size"]) != (3, *profile.policy_grid)
                    or dataset.concat_multi_camera != profile.policy_camera_layout
                ):
                    raise ValueError("AgiBot composition policy grid differs from its profile")
        plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
        if getattr(plugin, "zero_stage", 0) == 3 or "FSDP" in str(
            self.accelerator.distributed_type
        ):
            raise ValueError(
                "Uneven unwrapped inference requires replicated weights (not ZeRO-3/FSDP)"
            )
        if self.eval_num_inference_steps <= 0:
            raise ValueError("eval_num_inference_steps must be positive")

    def _publish(self, report):
        path = (
            Path(self.output_dir) / "eval" / f"agibot_step_{self.global_step:06d}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False
        ) as handle:
            handle.write(payload)
            temporary = Path(handle.name)
        temporary.replace(path)
        self._wandb_log(_wandb_metrics(report))
        logger.info("[agibot-eval] step=%d metrics=%s", self.global_step, path)

    @torch.no_grad()
    def evaluate(self):
        model = self.accelerator.unwrap_model(self.model)
        datasets = (self.train_dataset, self.val_dataset)
        with preserve_evaluation_state(model, datasets):
            error = None
            try:
                self._validate_model(model)
                if self.eval_num_inference_steps != self.agibot_inference_steps:
                    raise ValueError(
                        "Validation inference steps changed after initialization"
                    )
                if any(
                    _normalization_identity(dataset) != self.agibot_normalization_sha256
                    for dataset in datasets
                ):
                    raise ValueError(
                        "Validation normalization changed after initialization"
                    )
                unseen_dataset = self._prepare_unseen_dataset()
                protocol = {
                    "action_dim": model.action_expert.action_dim,
                    "proprio_interface": getattr(model, "proprio_interface", None),
                    "settings": asdict(self.agibot_settings),
                    "panels": {
                        split: [asdict(row) for row in self.agibot_panels[split]]
                        for split in self.agibot_settings.splits
                    },
                    "inference_steps": self.eval_num_inference_steps,
                    "normalization_sha256": self.agibot_normalization_sha256,
                    "manifest_sha256": _digest(
                        self.train_dataset.lerobot_dataset.manifest
                    ),
                    "inference_sigma_shift": model.infer_action_scheduler.shift,
                    "unseen_manifest_sha256": (
                        _digest(unseen_dataset.lerobot_dataset.manifest)
                        if unseen_dataset is not None else None
                    ),
                }
                if self.agibot_settings.action_loss_mc_samples:
                    scheduler = model.train_action_scheduler
                    protocol["action_loss"] = {
                        "name": "agibot_id_training_fm_v1",
                        "split": "validation",
                        "mc_samples": self.agibot_settings.action_loss_mc_samples,
                        "seed": self.agibot_settings.seed,
                        "loss": "original model.training_loss loss_action, arithmetic mean",
                        "loss_lambda_action": model.loss_lambda_action,
                        "scheduler": {
                            "num_train_timesteps": scheduler.num_train_timesteps,
                            "shift": scheduler.shift,
                        },
                        "sampling": "paired per window/draw; independent of rank and checkpoint",
                        "model_mode": "eval",
                        "no_optimizer": True,
                    }
                if self.agibot_settings.legacy_diagnostics:
                    protocol["fm_definition"] = "Normalized velocity MSE/MAE at fixed sigma, not a Monte Carlo estimate of training loss"
                    protocol["fm_training_weights"] = {
                        str(sigma): float(
                            model.train_action_scheduler.training_weight(
                                torch.tensor(
                                    [
                                        sigma
                                        * model.train_action_scheduler.num_train_timesteps
                                    ],
                                    dtype=model.torch_dtype,
                                )
                            ).item()
                        )
                        for sigma in SIGMAS
                    }
            except Exception as exc:  # noqa: BLE001 - all ranks re-raise below
                error = f"{type(exc).__name__}: {exc}"
            statuses = _collective_status(
                self.accelerator,
                {
                    "error": error,
                    "protocol": _digest(protocol) if error is None else None,
                    "step": self.global_step,
                },
            )
            _raise_collective_errors(statuses)
            if len({(value["protocol"], value["step"]) for value in statuses}) != 1:
                raise RuntimeError("Validation panel/config differs across ranks")
            tasks = sorted({row.dataset for row in self.agibot_panels["validation"]})
            task_indices = {name: index for index, name in enumerate(tasks)}
            sums = torch.zeros(
                (
                    2,
                    len(tasks),
                    len(METHODS),
                    2,
                    3,
                    3 + len(ACCURACY_THRESHOLDS),
                    model.action_expert.action_dim,
                ),
                dtype=torch.float64,
            )
            counts = torch.zeros((2, len(tasks)), dtype=torch.float64)
            timestep_sums = torch.zeros(
                (2, len(tasks), len(VIEWS), len(HORIZONS),
                 1 + len(ACCURACY_THRESHOLDS), 1 + len(self.train_dataset.lerobot_dataset.action_layout)),
                dtype=torch.float64,
            )
            action_loss_sums = torch.zeros(
                (len(tasks), self.agibot_settings.action_loss_mc_samples),
                dtype=torch.float64,
            )
            try:
                for split_index, (split, dataset) in enumerate(zip(SPLITS, datasets)):
                    if split not in self.agibot_settings.splits:
                        continue
                    source = dataset.lerobot_dataset
                    normalizer = source.processor.normalizer.normalizers["action"][
                        "default"
                    ]
                    shard = self.agibot_panels[split][
                        self.accelerator.process_index :: self.accelerator.num_processes
                    ]
                    for row in shard:
                        _seed_sample(row.seed(self.agibot_settings.seed, "sample"))
                        sample = dataset[row.dataset_index]
                        if (
                            "video_latent_cache_index" in sample
                            and int(sample["video_latent_cache_index"])
                            != row.dataset_index
                        ):
                            raise ValueError("Fixed panel sample identity changed")
                        raw = source.raw_window(row.dataset_index, images=False)
                        if int(raw["idx"]) != row.dataset_index:
                            raise ValueError("Raw panel sample identity changed")
                        with self.accelerator.autocast():
                            metrics = evaluate_window(
                                model,
                                sample,
                                raw,
                                row,
                                self.agibot_settings,
                                normalizer,
                                self.eval_num_inference_steps,
                            )
                            if split == "validation" and self.agibot_settings.action_loss_mc_samples:
                                from vr4wam.research.agibot_action_loss import (
                                    evaluate_window as evaluate_action_loss,
                                )

                                action_loss = evaluate_action_loss(
                                    model, sample, row,
                                    mc_samples=self.agibot_settings.action_loss_mc_samples,
                                    seed=self.agibot_settings.seed,
                                )
                                action_loss_sums[task_indices[row.dataset]] += torch.tensor(
                                    [draw["loss_action"] for draw in action_loss["draws"]],
                                    dtype=torch.float64,
                                )
                        task_index = task_indices[row.dataset]
                        for method, values in metrics.items():
                            if method == "sampled_timestep_accuracy":
                                timestep_sums[split_index, task_index] += values
                                continue
                            sums[
                                split_index,
                                task_index,
                                METHODS.index(method),
                                :,
                                :,
                                : values.shape[-2],
                                :,
                            ] += values
                        counts[split_index, task_index] += 1
            except Exception as exc:  # noqa: BLE001 - never skip a failed window
                error = f"{type(exc).__name__}: {exc}"
            _raise_collective_errors(
                _collective_status(self.accelerator, {"error": error})
            )
            # Fixed-size sums/counts, including all-zero empty shards. Do not use
            # gather_for_metrics: its dataloader-tail truncation is wrong here.
            sums = self.accelerator.reduce(
                sums.to(self.accelerator.device), reduction="sum"
            ).cpu()
            timestep_sums = self.accelerator.reduce(
                timestep_sums.to(self.accelerator.device), reduction="sum"
            ).cpu()
            counts = self.accelerator.reduce(
                counts.to(self.accelerator.device), reduction="sum"
            ).cpu()
            if self.agibot_settings.action_loss_mc_samples:
                action_loss_sums = self.accelerator.reduce(
                    action_loss_sums.to(self.accelerator.device), reduction="sum"
                ).cpu()
            error = None
            report = None
            if self.accelerator.is_main_process:
                try:
                    for index, split in enumerate(SPLITS):
                        if split not in self.agibot_settings.splits:
                            continue
                        expected = torch.tensor(
                            [
                                sum(
                                    row.dataset == name
                                    for row in self.agibot_panels[split]
                                )
                                for name in tasks
                            ]
                        )
                        if not torch.equal(counts[index], expected):
                            raise ValueError(
                                "Incomplete or duplicated validation panel reduction"
                            )
                    report = self._report(
                        protocol, tasks, sums, counts, timestep_sums,
                        action_loss_sums=action_loss_sums,
                    )
                except Exception as exc:  # noqa: BLE001 - propagate publication failure to every rank
                    error = f"{type(exc).__name__}: {exc}"
            _raise_collective_errors(
                _collective_status(self.accelerator, {"error": error})
            )
            if unseen_dataset is not None:
                from vr4wam.research.agibot_unseen_validation import (
                    evaluate as evaluate_unseen,
                )

                unseen_reports = []
                with self.accelerator.autocast():
                    evaluate_unseen(
                        model, unseen_dataset, self.accelerator,
                        step=int(self.global_step), inference_steps=self.eval_num_inference_steps,
                        publish=unseen_reports.append,
                        action_loss_mc_samples=OmegaConf.select(
                            self.cfg, "agibot_unseen_validation.action_loss_mc_samples", default=0,
                        ),
                    )
            error = None
            if self.accelerator.is_main_process:
                try:
                    if unseen_dataset is not None:
                        unseen_report = unseen_reports[0]
                        report["splits"].update(unseen_report["splits"])
                        report["protocol"]["unseen_task"] = unseen_report["protocol"]
                        report["unseen_task_metadata"] = unseen_report["task_metadata"]
                        report["scope"] = "held-out episodes in seen tasks and held-out unseen tasks; not policy success"
                    self._publish(report)
                except Exception as exc:  # noqa: BLE001 - all ranks must finish validation together
                    error = f"{type(exc).__name__}: {exc}"
            _raise_collective_errors(
                _collective_status(self.accelerator, {"error": error})
            )
        # The base train loop must not fabricate loss/PSNR/SSIM log entries.
        return None  # noqa: RET501, PLR1711 - explicit contract with Wan22Trainer.train

    def _report(self, protocol, tasks, sums, counts, timestep_sums, *, action_loss_sums=None):
        manifest = self.train_dataset.lerobot_dataset.manifest
        report = {
            "version": (
                4 if self.agibot_settings.action_loss_mc_samples
                else 2 if self.agibot_settings.legacy_diagnostics else 3
            ),
            "step": int(self.global_step),
            "complete": True,
            "scope": "held-out episodes within seen tasks; not policy success",
            "protocol": {
                **protocol,
                "panel_sha256": _digest(protocol),
                "manifest_sha256": _digest(manifest),
                "sigmas": SIGMAS if self.agibot_settings.legacy_diagnostics else (),
                "metric_profile": (
                    "legacy_diagnostics" if self.agibot_settings.legacy_diagnostics
                    else "heldout_sampled_actions_with_id_loss_v1"
                    if self.agibot_settings.action_loss_mc_samples else "heldout_sampled_actions_v1"
                ),
                "target_offsets": {name: (0 if name.endswith("command") else 1)
                                   for name in self.train_dataset.lerobot_dataset.action_layout},
                "horizons": HORIZONS,
                "raw_target": "raw_sample.action.default (unclipped adapter target); only predictions are inverse-normalized",
                "position_rmse": "sqrt(mean(sum(XYZ error squared))) in meters",
                "raw_mixed_unit_groups_per_dim_only": sorted(MIXED_UNIT_GROUPS),
                "sampled_normalized_accuracy": {
                    "definition": ACCURACY_DEFINITION,
                    "thresholds": ACCURACY_THRESHOLDS,
                    "comparison": "abs(prediction - target) <= FP32(threshold)",
                    "aggregation": "all valid action dimensions must pass at a timestep; global passing timesteps / global valid timesteps",
                    "masked_timesteps": "timesteps with no valid dimensions are excluded",
                    "group_aggregation": "all valid dimensions within each named action group",
                    "coordinate_diagnostics": "coordinate_accuracy@tau; not the primary accuracy",
                    "wandb_keys": "timestep_accuracy@tau; legacy accuracy@tau curves are not overwritten",
                    "scope": "sampled normalized actions only; not FM or raw units",
                },
            },
            "task_metadata": {},
            "splits": {},
        }
        for task in manifest["tasks"]:
            episodes = task["train"] + task["validation"]
            report["task_metadata"][task["dataset"]] = {
                "instructions": sorted(
                    {text for episode in episodes for text in episode["tasks"]}
                ),
                "skills_metadata_only": sorted(
                    {
                        skill
                        for episode in episodes
                        for skill in episode.get("skills", [])
                    }
                ),
            }

        def summary(values, count, accuracy_values):
            errors = {
                method: summarize_errors(
                    (
                        values[index]
                        if method == "sampled_normalized"
                        else values[index, :, :, :3]
                    ),
                    raw=method.endswith("_raw"),
                    timestep_sums=accuracy_values if method == "sampled_normalized" else None,
                )
                for index, method in enumerate(METHODS)
                if method in self.agibot_settings.methods
            }
            if not self.agibot_settings.legacy_diagnostics:
                return {"windows": int(count), "errors": errors}
            for sigma in SIGMAS:
                weight = protocol["fm_training_weights"][str(sigma)]
                for horizons in errors[f"fm_sigma_{sigma}"].values():
                    for metrics in horizons.values():
                        if "mse" in metrics:
                            metrics["weighted_mse"] = metrics["mse"] * weight
            hold_counts = values[METHODS.index("hold_current_eef_raw"), 0, 0, 0]
            eef_dims = [*range(9), *range(10, 19)]
            coverage = hold_counts[eef_dims]
            status = (
                "unavailable"
                if not coverage.any()
                else ("complete" if (coverage == count).all() else "partial")
            )
            return {
                "windows": int(count),
                "errors": errors,
                "baselines": {
                    "hold_current_eef": {
                        "status": status,
                        "reason": "Only explicit observation.states.end.position/orientation in raw_window are used; no proprio or command mapping",
                        "windows_per_eef_dim": coverage.int().tolist(),
                        "available_windows": int(coverage.min()),
                    },
                    "train_mean": {
                        "status": "complete"
                        if self.agibot_settings.train_mean_reference
                        else "disabled",
                        "source": "train-only normalizer mean",
                    },
                },
            }

        for split_index, split in enumerate(SPLITS):
            if split not in self.agibot_settings.splits:
                continue
            panel = self.agibot_panels[split]
            report["splits"][split] = summary(
                sums[split_index].sum(0), counts[split_index].sum(),
                timestep_sums[split_index].sum(0),
            )
            report["splits"][split]["episodes"] = len(
                {(row.dataset, row.episode_index) for row in panel}
            )
            report["splits"][split]["tasks"] = {
                name: summary(
                    sums[split_index, index], counts[split_index, index],
                    timestep_sums[split_index, index],
                )
                for index, name in enumerate(tasks)
            }
        if self.agibot_settings.action_loss_mc_samples:
            if action_loss_sums is None:
                raise ValueError("Missing ID action loss reduction")
            id_counts = counts[SPLITS.index("validation")]
            if (
                action_loss_sums.shape != (len(tasks), self.agibot_settings.action_loss_mc_samples)
                or not torch.isfinite(action_loss_sums).all()
                or (action_loss_sums < 0).any()
                or (id_counts <= 0).any()
            ):
                raise ValueError("Invalid ID action loss reduction")

            def loss_summary(draw_sums, count):
                means = draw_sums / count
                return {"loss_action": float(means.mean()), "loss_action_draw_means": means.tolist()}

            heldout = report["splits"]["validation"]
            heldout.update(loss_summary(action_loss_sums.sum(0), id_counts.sum()))
            for index, task in enumerate(tasks):
                heldout["tasks"][task].update(loss_summary(action_loss_sums[index], id_counts[index]))
        return report
