# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Local CPU checks; synthetic observations are not a real-data/GPU policy gate."""

import json
import random
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from vr4wam.datasets.lerobot.agibot_dataset import (
    ACTION_LAYOUT,
    FIELD_SHAPES,
    AgiBotWindowDataset,
    encode_episode,
)
from vr4wam.datasets.lerobot.utils.normalizer import LinearNormalizer
from vr4wam.models.wan22.vr4wam_future_state import VR4WAMFutureState
from vr4wam.models.wan22.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)
from vr4wam.research import agibot_validation as validation


def make_manifest(tasks=2, train=3, val=2, length=65):
    records = []
    for task in range(tasks):
        episodes = [
            {
                "episode_index": index,
                "length": length + index,
                "tasks": ["Same task description"],
                "skills": ["future_metadata_only"],
            }
            for index in range(train + val)
        ]
        records.append(
            {
                "dataset": f"task_{task}",
                "train": episodes[:train],
                "validation": episodes[train:],
            }
        )
    return {
        "tasks": records,
        "totals": {
            split: {
                "episodes": sum(len(task[split]) for task in records),
                "frames": sum(row["length"] for task in records for row in task[split]),
                "unpadded_window_starts": sum(
                    row["length"] - 32 for task in records for row in task[split]
                ),
            }
            for split in validation.SPLITS
        },
    }


def smoke_settings(**kwargs):
    return validation.ValidationSettings(
        smoke=True, train_episodes_per_task=1, **kwargs
    )


def test_formal_panel_balances_all_tasks_and_all_validation_episodes():
    """Defaults yield 500 whole episodes and 2,000 windows on each side."""
    manifest = make_manifest(tasks=100, train=20, val=5)
    state = random.getstate()
    panels = validation.select_panels(manifest)
    assert random.getstate() == state
    assert panels == validation.select_panels(manifest)
    identities = {}
    for split, panel in panels.items():
        assert len(panel) == 2000
        identities[split] = {(row.dataset, row.episode_index) for row in panel}
        assert len(identities[split]) == 500
        assert set(Counter(row.dataset for row in panel).values()) == {20}
        assert set(
            Counter((row.dataset, row.episode_index) for row in panel).values()
        ) == {4}
        assert len({row.dataset_index for row in panel}) == 2000
    assert identities["train"].isdisjoint(identities["validation"])
    assert identities["validation"] == {
        (task["dataset"], row["episode_index"])
        for task in manifest["tasks"]
        for row in task["validation"]
    }


def test_selection_is_stratified_valid_and_independent_of_manifest_order():
    """Reordering metadata changes offsets, but not physical windows or seeds."""
    manifest = make_manifest()
    settings = smoke_settings()
    first = validation.select_panels(manifest, settings)
    reordered = deepcopy(manifest)
    reordered["tasks"].reverse()
    for task in reordered["tasks"]:
        for split in validation.SPLITS:
            task[split].reverse()
            for episode in task[split]:
                episode["skills"] = ["changed future skills"]
    second = validation.select_panels(reordered, settings)
    for split in validation.SPLITS:
        for before, after in zip(first[split], second[split]):
            assert (before.dataset, before.episode_index, before.frame_start) == (
                after.dataset,
                after.episode_index,
                after.frame_start,
            )
            assert before.seed(1729, "fm") == after.seed(1729, "fm")
        for task in manifest["tasks"]:
            rows = [row for row in first[split] if row.dataset == task["dataset"]]
            record = next(
                r for r in task[split] if r["episode_index"] == rows[0].episode_index
            )
            starts = record["length"] - 32
            for stratum, row in enumerate(rows):
                assert (
                    stratum * starts // 4
                    <= row.frame_start
                    < (stratum + 1) * starts // 4
                )
                assert row.frame_start + 32 < record["length"]


def test_scale_panel_uses_all_2000_validation_episodes():
    manifest = make_manifest(tasks=100, train=500, val=20)
    settings = validation.ValidationSettings(
        expected_train_per_task=500, expected_val_per_task=20,
    )
    panels = validation.select_panels(manifest, settings)
    assert len(panels["train"]) == 2000
    assert len(panels["validation"]) == 8000
    assert {(row.dataset, row.episode_index) for row in panels["validation"]} == {
        (task["dataset"], episode["episode_index"])
        for task in manifest["tasks"] for episode in task["validation"]
    }
    assert set(Counter(row.dataset for row in panels["validation"]).values()) == {80}
    with pytest.raises(ValueError):
        validation.select_panels(manifest)


@pytest.mark.parametrize(
    "problem", ["overlap", "repeated", "short", "empty", "insufficient"]
)
def test_selection_rejects_invalid_panels(problem):
    """Never fill a missing stratum by duplication, padding, or another episode."""
    manifest = make_manifest(length=33 if problem == "short" else 65)
    task = manifest["tasks"][0]
    if problem == "overlap":
        task["validation"][0] = task["train"][0]
    elif problem == "repeated":
        manifest["tasks"].append(task)
    elif problem == "empty":
        manifest["tasks"] = []
    elif problem == "insufficient":
        task["train"] = []
    with pytest.raises(ValueError):
        validation.select_panels(manifest, smoke_settings())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": 1},
        {"windows_per_episode": 1},
        {"train_episodes_per_task": 1},
        {"windows_per_episode": 0},
        {"smoke": "false"},
        {"action_loss_mc_samples": True},
        {"action_loss_mc_samples": -1},
        {"action_loss_mc_samples": 3},
    ],
)
def test_formal_defaults_cannot_silently_shrink(kwargs):
    """Small or changed-seed diagnostics must be explicitly labeled smoke."""
    with pytest.raises(ValueError):
        validation.ValidationSettings(**kwargs)


def episode_arrays(frames):
    result = {
        key: np.zeros((frames, *shape), dtype=np.float32)
        for key, shape in FIELD_SHAPES.items()
    }
    time = np.arange(frames, dtype=np.float32)
    result["observation.states.end.position"][:] = time[:, None, None] / 100
    result["observation.states.end.orientation"][:] = [0, 0, 0, 1]
    result["actions.effector.position"][:] = time[:, None] / 1000
    result["actions.robot.velocity"][:] = time[:, None] / 2000
    result["observation.states.waist.position"][:] = time[:, None] / 100
    result["observation.states.head.position"][:] = time[:, None] / 100
    result["observation.states.effector.position"][:] = 50 + time[:, None]
    return result


def test_offsets_and_endpoint_vs_prefix_metrics():
    """H=1/10/32 addresses future states but same-row commands, without re-shifting."""
    values = episode_arrays(40)
    action, _ = encode_episode(values)
    target = action[3:35]
    assert target[0, 0] == pytest.approx(0.04)
    assert target[31, 0] == pytest.approx(0.35)
    assert target[0, 9] == pytest.approx(0.003)
    assert target[31, 20] == pytest.approx(34 / 2000)
    for name, offset in validation.TARGET_OFFSETS.items():
        assert offset == (0 if name.endswith("command") else 1)
    prediction = target + torch.arange(1, 33)[:, None]
    metrics = validation.summarize_errors(
        validation.error_sums(prediction, target, torch.ones(32, dtype=torch.bool))
    )
    for horizon in validation.HORIZONS:
        assert metrics["endpoint"][f"h{horizon}"]["mse"] == pytest.approx(horizon**2)
        assert metrics["prefix"][f"h{horizon}"]["mse"] == pytest.approx(
            sum(i**2 for i in range(1, horizon + 1)) / horizon
        )
        assert set(metrics["endpoint"][f"h{horizon}"]["groups"]) == set(ACTION_LAYOUT)


def test_raw_metrics_never_combine_units_and_reduce_rmse_after_sums():
    """XYZ RMSE is Euclidean, not per-coordinate RMSE or the mean of RMSEs."""
    target = torch.zeros(32, 26)
    one, two = target.clone(), target.clone()
    one[:, :3] = torch.tensor([3.0, 4.0, 0.0])
    two[:, :3] = torch.tensor([0.0, 0.0, 12.0])
    valid = torch.ones(32, dtype=torch.bool)
    sums = validation.error_sums(one, target, valid) + validation.error_sums(
        two, target, valid
    )
    result = validation.summarize_errors(sums, raw=True)["endpoint"]["h32"]
    assert "mse" not in result and "mae" not in result
    assert result["groups"]["left_xyz"]["position_rmse_m"] == pytest.approx(
        np.sqrt((25 + 144) / 2)
    )
    for name in ("base_command", "waist_state"):
        assert "mse" not in result["groups"][name]
        assert "mae" not in result["groups"][name]
        assert len(result["groups"][name]["mse_per_dim"]) == 2


@pytest.mark.parametrize("accuracy", [False, True])
def test_mask_and_bad_cached_return_shapes(accuracy):
    """Padding can be masked in sums; batches larger than one cannot be squeezed."""
    target = torch.zeros(32, 26)
    prediction = torch.ones_like(target)
    prediction[-1] = float("nan")
    valid = torch.tensor([True] * 31 + [False])
    result = validation.summarize_errors(
        validation.error_sums(prediction.unsqueeze(0), target, valid, accuracy=accuracy)
    )
    assert result["prefix"]["h32"]["mse"] == 1
    assert "mse" not in result["endpoint"]["h32"]
    with pytest.raises(ValueError, match="Non-finite"):
        validation.error_sums(
            prediction, target, torch.ones(32, dtype=torch.bool), accuracy=accuracy
        )
    with pytest.raises(ValueError, match="32,26"):
        validation.error_sums(torch.zeros(2, 32, 26), target, valid, accuracy=accuracy)


@pytest.mark.parametrize("threshold", [0.5, 0.1])
def test_accuracy_includes_exact_fp32_boundary_but_not_next_value(threshold):
    """Both error signs include the threshold and reject the next FP32 value."""
    target = torch.zeros(32, 26)
    prediction = torch.full_like(target, float("nan"))
    boundary = torch.tensor(threshold, dtype=torch.float32)
    below = torch.nextafter(boundary, torch.tensor(0.0))
    above = torch.nextafter(boundary, torch.tensor(float("inf")))
    prediction[0, :6] = torch.stack((below, boundary, above, -below, -boundary, -above))
    prediction.requires_grad_(True)
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[0, :6] = True
    before = rng_snapshot()
    sums = validation.error_sums(prediction, target, valid, accuracy=True)
    assert_rng_equal(before)
    assert not sums.requires_grad
    torch.testing.assert_close(
        sums[:, :, :3], validation.error_sums(prediction, target, valid), rtol=0, atol=0
    )
    timestep_sums = validation.timestep_accuracy_sums(prediction, target, valid)
    result = validation.summarize_errors(sums, timestep_sums=timestep_sums)["prefix"]["h1"]
    assert result["valid_coordinates"] == 6
    assert result["valid_timesteps"] == 1
    assert result[f"hits@{threshold}"] == 0
    assert result[f"accuracy@{threshold}"] == 0
    assert result[f"coordinate_accuracy@{threshold}"] == pytest.approx(4 / 6)
    group = result["groups"]["left_xyz"]
    assert group[f"hits_per_dim@{threshold}"] == [1, 1, 0]
    assert group[f"accuracy_per_dim@{threshold}"] == [1.0, 1.0, 0.0]
    assert group[f"accuracy@{threshold}"] == 0
    assert group[f"coordinate_accuracy@{threshold}"] == pytest.approx(2 / 3)
    prediction = prediction.detach().clone()
    prediction[0, [2, 5]] = boundary
    exact = validation.timestep_accuracy_sums(prediction, target, valid)
    assert exact[0, 0, 1 + validation.ACCURACY_THRESHOLDS.index(threshold), 0] == 1
    assert (
        "accuracy@0.5"
        not in validation.summarize_errors(sums, raw=True)["prefix"]["h1"]
    )


def test_accuracy_masks_zeroed_errors_and_preserves_time_and_dimension_coverage():
    """Masked NaNs/zeros are never hits, and empty dimensions have None accuracy."""
    target = torch.zeros(32, 26)
    prediction = torch.ones_like(target)
    prediction[:10] = 0.05
    prediction[-1] = float("nan")
    prediction[:, 1] = 0
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[-1] = False
    valid[:, 1] = False
    result = validation.summarize_errors(
        validation.error_sums(prediction, target, valid, accuracy=True),
        timestep_sums=validation.timestep_accuracy_sums(prediction, target, valid),
    )
    for threshold in (0.5, 0.1):
        metric = f"accuracy@{threshold}"
        assert result["prefix"]["h1"][metric] == 1
        assert result["prefix"]["h10"][metric] == 1
        assert result["prefix"]["h32"][metric] == pytest.approx(10 / 31)
        assert result["endpoint"]["h10"][metric] == 1
        assert result["endpoint"]["h32"][metric] is None
        overall = result["prefix"]["h32"]
        assert overall["valid_coordinates"] == 31 * 25
        assert overall["valid_timesteps"] == 31
        assert overall[f"hits@{threshold}"] == 10
        assert overall[f"coordinate_hits@{threshold}"] == 10 * 25
        group = overall["groups"]["left_xyz"]
        assert group["count_per_dim"] == [31, 0, 31]
        assert group[f"hits_per_dim@{threshold}"] == [10, 0, 10]
        assert group[f"accuracy_per_dim@{threshold}"][1] is None


@pytest.mark.parametrize("error,expected", [(0.0, 1.0), (1.0, 0.0)])
def test_accuracy_all_hit_all_miss_and_empty_shard(error, expected):
    """Valid zero error is a hit; an all-masked shard contributes no numerator."""
    target = torch.zeros(32, 26)
    prediction = torch.full_like(target, error)
    valid = torch.ones(32, dtype=torch.bool)
    result = validation.summarize_errors(
        validation.error_sums(prediction, target, valid, accuracy=True),
        timestep_sums=validation.timestep_accuracy_sums(prediction, target, valid),
    )["prefix"]["h32"]
    empty = validation.error_sums(target, target, ~valid, accuracy=True)
    empty_steps = validation.timestep_accuracy_sums(target, target, ~valid)
    assert not empty.any()
    assert not empty_steps.any()
    for threshold in (0.5, 0.1):
        assert result[f"accuracy@{threshold}"] == expected
        assert result[f"hits@{threshold}"] == int(expected * 32)
        missing = validation.summarize_errors(empty, timestep_sums=empty_steps)["prefix"]["h32"]
        assert missing["valid_coordinates"] == 0
        assert missing[f"accuracy@{threshold}"] is None


def test_accuracy_unequal_rank_valid_counts_reduce_before_division():
    """One good timestep and nine bad timesteps yield 1/10, not a rank average."""
    target = torch.zeros(32, 26)
    shards = []
    timestep_shards = []
    for error, timesteps in ((0.0, 1), (1.0, 9), (0.0, 0)):
        valid = torch.zeros_like(target, dtype=torch.bool)
        valid[:timesteps] = True
        shards.append(
            validation.error_sums(
                torch.full_like(target, error), target, valid, accuracy=True
            )
        )
        timestep_shards.append(validation.timestep_accuracy_sums(torch.full_like(target, error), target, valid))
    result = validation.summarize_errors(
        torch.stack(shards).sum(0), timestep_sums=torch.stack(timestep_shards).sum(0)
    )["prefix"]["h32"]
    for threshold in (0.5, 0.1):
        assert result["valid_coordinates"] == 260
        assert result["valid_timesteps"] == 10
        assert result[f"hits@{threshold}"] == 1
        assert result[f"accuracy@{threshold}"] == pytest.approx(0.1)
        group = result["groups"]["left_xyz"]
        assert group["valid_coordinates"] == 30
        assert group[f"accuracy@{threshold}"] == pytest.approx(0.1)
        assert group[f"accuracy_per_dim@{threshold}"] == [0.1, 0.1, 0.1]


def test_one_wrong_gripper_fails_timestep_without_penalizing_other_groups():
    """A single wrong coordinate cannot be averaged away by the other 25."""
    target = torch.zeros(32, 26)
    prediction = target.clone()
    prediction[:, 9] = 1
    valid = torch.ones(32, dtype=torch.bool)
    result = validation.summarize_errors(
        validation.error_sums(prediction, target, valid, accuracy=True),
        timestep_sums=validation.timestep_accuracy_sums(prediction, target, valid),
    )["prefix"]["h32"]
    for threshold in validation.ACCURACY_THRESHOLDS:
        assert result[f"accuracy@{threshold}"] == 0
        assert result[f"coordinate_accuracy@{threshold}"] == pytest.approx(25 / 26)
        assert result["groups"]["left_gripper_command"][f"accuracy@{threshold}"] == 0
        assert result["groups"]["left_xyz"][f"accuracy@{threshold}"] == 1


def test_timestep_weights_are_not_coordinate_or_whole_chunk_weights():
    """Timesteps with different coverage still get one vote each, not one per dim."""
    target = torch.zeros(32, 26)
    prediction = torch.zeros_like(target)
    prediction[1, 0] = 1
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[0, 0] = True
    valid[1] = True
    result = validation.summarize_errors(
        validation.error_sums(prediction, target, valid, accuracy=True),
        timestep_sums=validation.timestep_accuracy_sums(prediction, target, valid),
    )["prefix"]["h32"]
    assert result["valid_timesteps"] == 2
    assert result["accuracy@0.1"] == 0.5
    assert result["coordinate_accuracy@0.1"] == pytest.approx(26 / 27)


def test_timestep_accuracy_rejects_valid_nan_but_ignores_masked_nan():
    """Masked dimensions are absent, not automatically successful timesteps."""
    target = torch.zeros(32, 26)
    prediction = torch.full_like(target, float("nan"))
    valid = torch.zeros_like(target, dtype=torch.bool)
    assert not validation.timestep_accuracy_sums(prediction, target, valid).any()
    valid[0, 0] = True
    with pytest.raises(ValueError, match="Non-finite"):
        validation.timestep_accuracy_sums(prediction, target, valid)
    prediction[0, 0] = 0
    sums = validation.timestep_accuracy_sums(prediction.unsqueeze(0), target, valid)
    assert sums[0, 2, :, 0].tolist() == [1, 1, 1]
    with pytest.raises(ValueError, match="validity"):
        validation.timestep_accuracy_sums(prediction, target, valid[:1])


def test_hold_baseline_only_uses_explicit_achieved_eef_fields():
    """Missing source EEF is explicit; state gripper units never become commands."""
    prediction, valid = validation.hold_current_eef(
        {"action": torch.ones(32, 26), "state": {"default": torch.ones(33, 20)}}
    )
    assert not valid.any()
    raw = {
        "observation.states.end.position": torch.tensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        ),
        "observation.states.end.orientation": torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2),
    }
    prediction, valid = validation.hold_current_eef(raw)
    assert valid.sum() == 32 * 18
    assert not valid[:, [9, 19, 20, 21, 22, 23, 24, 25]].any()
    torch.testing.assert_close(
        prediction[0, :9], torch.tensor([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    )


class ToyProcessor:
    action_state_transforms = None

    def __init__(self, shape, stats, train):
        self.normalizer = LinearNormalizer(shape, False, "min/max", None, stats)
        self.is_train = train

    def train(self):
        self.is_train = True

    def eval(self):
        self.is_train = False


class ToyDataset:
    skip_padding_as_possible = False

    def __init__(self, source, fail=False, fm_ready=False):
        self.lerobot_dataset = source
        self.fail = fail
        self.fm_ready = fm_ready
        self.reads = []

    def __getitem__(self, index):
        if self.fail:
            raise OSError("intentional per-rank read failure")
        source = self.lerobot_dataset
        self.reads.append(index)
        assert not source.processor.is_train
        assert source.return_images
        raw = source.raw_window(index)
        normalizers = source.processor.normalizer.normalizers
        video = torch.full((3, 9, 16, 16), float("nan"))
        video[:, 0] = index / 100
        proprio = normalizers["state"]["default"].forward(raw["state"]["default"][:-1])
        proprio[1:] = float("nan")
        sample = {
            "video": video,
            "action": normalizers["action"]["default"].forward(
                raw["action"]["default"]
            ),
            "proprio": proprio,
            "context": torch.ones(2, 4),
            "context_mask": torch.ones(2, dtype=torch.bool),
            "action_is_pad": raw["action_is_pad"],
            "video_latent_cache_index": index,
            "future_skills": object(),
            "video_full": object(),
            "past_video": object(),
        }
        if self.fm_ready:
            for key in ("future_skills", "video_full", "past_video"):
                del sample[key]
        return sample


class ToyModel(torch.nn.Module):
    model_variant = "predictive_prefill"
    action_condition_denoise_steps = 0
    action_condition_sigma = 1.0
    injection = None
    proprio_dim = 20
    device = torch.device("cpu")
    torch_dtype = torch.float32
    expected_image_shape = (3, 16, 16)
    loss_lambda_action = 1.0

    def __init__(self):
        super().__init__()
        self.dit = torch.nn.Linear(1, 1)
        self.vae = torch.nn.Linear(1, 1)
        self.eval()
        self.dit.train()
        self.vae.requires_grad_(False)
        self.action_expert = SimpleNamespace(action_dim=26)
        self.train_action_scheduler = WanContinuousFlowMatchScheduler()
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler()
        self.calls = []
        self.cache_calls = []
        self.loss_calls = []
        self.fail = False

    def training_loss(self, sample):
        assert not torch.is_grad_enabled() and not self.training
        assert sample["action"].shape == (1, 32, 26)
        noise = torch.randn_like(sample["action"])
        timestep = self.train_action_scheduler.sample_training_t(1, "cpu", torch.float32)
        loss = (noise - sample["action"]).square().mean()
        loss = loss * self.train_action_scheduler.training_weight(timestep).mean()
        self.loss_calls.append(float(loss))
        return loss + 999, {"loss_action": float(loss), "loss_world": 999.0}

    def _predict_action_noise_with_cache(self, **kwargs):
        self.cache_calls.append(kwargs)
        if self.fail:
            raise ValueError("intentional inference failure")
        return kwargs["latents_action"] * 0.25

    def infer_action(
        self,
        *,
        prompt,
        input_image,
        proprio,
        context,
        context_mask,
        action_horizon,
        num_video_frames,
        num_inference_steps,
        seed,
        predictive_video_seed,
        rand_device,
    ):
        self.eval()
        assert prompt is None and action_horizon == 32 and num_video_frames == 9
        assert proprio.shape == (20,)
        assert input_image.shape == self.expected_image_shape
        assert torch.isfinite(input_image).all() and torch.isfinite(proprio).all()
        assert rand_device == "cpu"
        self.calls.append(
            (seed, predictive_video_seed, input_image.clone(), proprio.clone())
        )
        random.random()
        np.random.rand()
        torch.rand(1)
        latents = torch.randn(1, 32, 26, generator=torch.Generator().manual_seed(seed))
        condition = {
            "context": context,
            "context_mask": context_mask,
            "video_kv_cache": [{"k": torch.ones(1), "v": torch.ones(1)}],
            "attention_mask": torch.ones(1),
            "video_seq_len": 1,
        }
        for _ in range(num_inference_steps):
            latents = self._predict_action_noise_with_cache(
                latents_action=latents,
                timestep_action=torch.tensor([1000.0]),
                **condition,
            )
        return {"action": latents[0]}


class ToyAccelerator:
    device = torch.device("cpu")
    distributed_type = "MULTI_CPU"
    state = SimpleNamespace(deepspeed_plugin=None)

    def __init__(self, rank=0, world=1):
        self.process_index = rank
        self.num_processes = world
        self.is_main_process = rank == 0

    def unwrap_model(self, model):
        return model

    def autocast(self):
        return nullcontext()

    def reduce(self, value, reduction):
        assert reduction == "sum"
        if self.num_processes > 1:
            torch.distributed.all_reduce(value)
        return value


def make_trainer(root, *, rank=0, world=1, fail=False, windows_per_episode=2,
                 legacy_diagnostics=True, action_loss_mc_samples=0):
    manifest_path = Path(root) / "manifest.json"
    manifest = make_manifest(tasks=1, train=3, val=1)
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest))
    shape = {
        "action": [{"key": "default", "raw_shape": 26, "shape": 26}],
        "state": [{"key": "default", "raw_shape": 20, "shape": 20}],
        "images": [],
    }
    sources = [
        AgiBotWindowDataset(root, manifest_path, split, shape)
        for split in validation.SPLITS
    ]
    stats = {
        "agibot_supervision": "achieved_eef_waist_head_next_state_gripper_base_command",
        "agibot_normalization_split": "train",
        "agibot_train_episodes": sources[0].train_episode_ids,
        "agibot_action_horizon": 32,
    }
    for category, dimension in (("action", 26), ("state", 20)):
        stats[category] = {
            "default": {
                f"global_{key}": torch.full((dimension,), value)
                for key, value in (
                    ("min", -2.0),
                    ("max", 6.0),
                    ("mean", 1.0),
                    ("std", 2.0),
                )
            }
        }
    for source in sources:
        source.processor = ToyProcessor(shape, deepcopy(stats), source.split == "train")
        episodes = []
        for record in source.records:
            arrays = episode_arrays(record["length"])
            action, proprio = encode_episode(arrays)
            episodes.append(
                {
                    "action": action,
                    "proprio": proprio,
                    "current_eef": {
                        key: torch.from_numpy(arrays[key])
                        for key in (
                            "observation.states.end.position",
                            "observation.states.end.orientation",
                        )
                    },
                }
            )
        source._episode = lambda index, episodes=episodes: episodes[index]
    # Mirror a train-only latent cache's image flag; evaluation restores it.
    sources[0]._set_return_images(False)
    train, val = [
        ToyDataset(source, fail=fail and source.split == "validation",
                   fm_ready=bool(action_loss_mc_samples))
        for source in sources
    ]
    cfg = OmegaConf.create(
        {
            "output_dir": str(Path(root) / "out"),
            "eval_num_inference_steps": 2,
            "agibot_validation": {
                "seed": 1729,
                "windows_per_episode": windows_per_episode,
                "train_episodes_per_task": 1,
                "smoke": True,
                "legacy_diagnostics": legacy_diagnostics,
                "action_loss_mc_samples": action_loss_mc_samples,
            },
        }
    )

    def base_init(self, model, train_dataset, val_dataset, *, cfg):
        self.model, self.train_dataset, self.val_dataset, self.cfg = (
            model,
            train_dataset,
            val_dataset,
            cfg,
        )
        self.accelerator = ToyAccelerator(rank, world)
        self.output_dir = cfg.output_dir
        self.eval_num_inference_steps = cfg.eval_num_inference_steps
        self.global_step = 10
        self.oss_mgr = None
        self.logs, self.uploads = [], []
        self._wandb_log = self.logs.append
        self._enqueue_oss_upload = lambda path, key: self.uploads.append((path, key))

    with patch.object(validation.Wan22Trainer, "__init__", new=base_init):
        return validation.AgiBotValidationTrainer(ToyModel(), train, val, cfg=cfg)


def rng_snapshot():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


@pytest.mark.parametrize("action_loss_mc_samples", [0, 4])
def test_real_robot_video_dataset_schema_and_robotwin_montage(tmp_path, monkeypatch, action_loss_mc_samples):
    """Real processor/wrapper, synthetic raw RGB: no image/num_frames panel keys."""
    pytest.importorskip(
        "torchvision", reason="Real RobotVideoDataset requires installed torchvision"
    )
    import hashlib

    from vr4wam.datasets.lerobot.processors.vr4wam_processor import VR4WAMProcessor
    from vr4wam.datasets.lerobot.robot_video_dataset import (
        DEFAULT_PROMPT,
        RobotVideoDataset,
    )
    from vr4wam.datasets.lerobot.transforms.action_state_merger import ConcatLeftAlign
    from vr4wam.datasets.lerobot.transforms.image import ToTensor
    from vr4wam.datasets.lerobot.utils.normalizer import save_dataset_stats_to_json
    from vr4wam.utils import misc

    trainer = make_trainer(tmp_path, action_loss_mc_samples=action_loss_mc_samples)
    monkeypatch.setattr(misc, "get_work_dir", lambda: str(tmp_path))
    stats_path = tmp_path / "input_stats.json"
    save_dataset_stats_to_json(
        trainer.train_dataset.lerobot_dataset.processor.normalizer.stats, stats_path
    )
    prompt = DEFAULT_PROMPT.format(task="Same task description")
    cache_name = (
        hashlib.sha256(prompt.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt"
    )
    torch.save(
        {"context": torch.ones(128, 4096), "mask": torch.ones(128, dtype=torch.bool)},
        tmp_path / cache_name,
    )
    wrappers = []
    for original in (trainer.train_dataset, trainer.val_dataset):
        source = original.lerobot_dataset
        source.shape_meta["images"] = [
            {"key": camera, "raw_shape": [3, 16, 16], "shape": [3, 16, 16]}
            for camera in ("head", "hand_left", "hand_right")
        ]
        shape = OmegaConf.create(source.shape_meta)
        raw_window = source.raw_window

        def raw_rgb(index, *, images=False, raw_window=raw_window):
            sample = raw_window(index, images=False)
            if images:
                for camera, value in (
                    ("head", 32),
                    ("hand_left", 64),
                    ("hand_right", 128),
                ):
                    pixels = torch.full((33, 3, 16, 16), 255, dtype=torch.uint8)
                    pixels[0] = value
                    sample["images"][camera] = pixels
            return sample

        monkeypatch.setattr(source, "raw_window", raw_rgb)
        processor = VR4WAMProcessor(
            shape_meta=shape,
            num_obs_steps=33,
            num_output_cameras=3,
            action_output_dim=26,
            proprio_output_dim=20,
            action_state_transforms=None,
            use_stepwise_action_norm=False,
            norm_default_mode="min/max",
            norm_exception_mode=None,
            action_state_merger=ConcatLeftAlign(),
            train_transforms=[ToTensor()],
            val_transforms=[ToTensor()],
        )
        wrapper = RobotVideoDataset(
            dataset_dirs=source.dataset_dirs,
            shape_meta=shape,
            num_frames=33,
            action_video_freq_ratio=4,
            video_size=[384, 320],
            concat_multi_camera="robotwin",
            processor=processor,
            is_training_set=source.is_training_set,
            pretrained_norm_stats=str(stats_path),
            text_embedding_cache_dir=str(tmp_path),
            base_dataset=source,
        )
        wrappers.append(wrapper)
    trainer.train_dataset, trainer.val_dataset = wrappers
    trainer.model.expected_image_shape = (3, 384, 320)
    row = trainer.agibot_panels["validation"][0]
    sample = trainer.val_dataset[row.dataset_index]
    assert set(sample) == {
        "video",
        "action",
        "proprio",
        "prompt",
        "context",
        "context_mask",
        "image_is_pad",
        "action_is_pad",
        "proprio_is_pad",
    }
    assert sample["video"].shape == (3, 9, 384, 320)
    inputs = validation.inference_inputs(sample)
    assert inputs["num_video_frames"] == sample["video"].shape[1] == 9
    torch.testing.assert_close(inputs["input_image"], sample["video"][:, 0])
    torch.testing.assert_close(inputs["proprio"], sample["proprio"][0])
    assert inputs["input_image"][0, 0, 0].item() == pytest.approx(32 / 255 * 2 - 1)
    assert trainer.evaluate() is None
    torch.testing.assert_close(trainer.model.calls[2][2], sample["video"][:, 0])


@pytest.mark.parametrize("change", ["normalization", "steps", "K", "zero3"])
def test_preflight_changes_fail_before_reading_panels(tmp_path, change):
    """The fixed policy/normalization contract cannot drift between checkpoints."""
    trainer = make_trainer(tmp_path)
    if change == "normalization":
        trainer.val_dataset.lerobot_dataset.processor.normalizer.normalizers["action"][
            "default"
        ].offset += 1
    elif change == "steps":
        trainer.eval_num_inference_steps += 1
    elif change == "K":
        trainer.model.action_condition_denoise_steps = 1
    else:
        trainer.accelerator.state = SimpleNamespace(
            deepspeed_plugin=SimpleNamespace(zero_stage=3)
        )
    with pytest.raises(RuntimeError, match="training cannot continue"):
        trainer.evaluate()
    assert not trainer.train_dataset.reads and not trainer.val_dataset.reads


def test_inference_accepts_exact_dataset_keys_without_preprocessed_panel_fields(
    tmp_path,
):
    """The live dataset schema has video but neither image nor num_frames."""
    trainer = make_trainer(tmp_path)
    with validation.preserve_evaluation_state(
        trainer.model, (trainer.train_dataset, trainer.val_dataset)
    ):
        row = trainer.agibot_panels["validation"][0]
        sample = trainer.val_dataset[row.dataset_index]
        for extra in (
            "video_latent_cache_index",
            "future_skills",
            "video_full",
            "past_video",
        ):
            del sample[extra]
        sample["prompt"] = "Current task"
        sample["image_is_pad"] = torch.zeros(9, dtype=torch.bool)
        sample["proprio_is_pad"] = torch.zeros(33, dtype=torch.bool)
        assert set(sample) == {
            "video",
            "action",
            "proprio",
            "prompt",
            "context",
            "context_mask",
            "image_is_pad",
            "action_is_pad",
            "proprio_is_pad",
        }
        prediction, _ = validation.infer_and_capture(
            trainer.model, sample, row, trainer.agibot_settings, 2
        )
        assert prediction.shape == (32, 26)
        torch.testing.assert_close(trainer.model.calls[0][2], sample["video"][:, 0])
        torch.testing.assert_close(trainer.model.calls[0][3], sample["proprio"][0])


def test_raw_metrics_use_unclipped_adapter_target_not_inverse_of_clamped_labels(
    tmp_path,
):
    """Out-of-range held-out actions must keep their true physical-unit errors."""
    trainer = make_trainer(tmp_path)
    source = trainer.val_dataset.lerobot_dataset
    normalizer = source.processor.normalizer.normalizers["action"]["default"]
    row = trainer.agibot_panels["validation"][0]
    with validation.preserve_evaluation_state(
        trainer.model, (trainer.train_dataset, trainer.val_dataset)
    ):
        sample = trainer.val_dataset[row.dataset_index]
        raw = source.raw_window(row.dataset_index)
        raw["action"]["default"] = torch.full((32, 26), 1000.0)
        sample["action"] = normalizer.forward(raw["action"]["default"])
        assert torch.all(sample["action"] == 5)
        assert torch.all(normalizer.backward(sample["action"]) == 22)
        prediction, _ = validation.infer_and_capture(
            trainer.model, sample, row, trainer.agibot_settings, 2
        )
        result = validation.evaluate_window(
            trainer.model, sample, raw, row, trainer.agibot_settings, normalizer, 2
        )
        expected = validation.error_sums(
            normalizer.backward(prediction),
            raw["action"]["default"],
            ~sample["action_is_pad"],
        )
        torch.testing.assert_close(result["sampled_raw"], expected)
        torch.testing.assert_close(
            result["sampled_normalized"],
            validation.error_sums(
                prediction, sample["action"], ~sample["action_is_pad"], accuracy=True
            ),
            rtol=0,
            atol=0,
        )
        train_mean = validation.summarize_errors(result["train_mean_raw"], raw=True)
        assert train_mean["prefix"]["h32"]["groups"]["left_xyz"]["mse"] == 999**2
        normalized = validation.summarize_errors(result["train_mean_normalized"])
        assert normalized["prefix"]["h32"]["mse"] == pytest.approx(5.25**2)


def assert_rng_equal(before):
    assert random.getstate() == before[0]
    after = np.random.get_state()
    assert after[0] == before[1][0] and after[2:] == before[1][2:]
    np.testing.assert_array_equal(after[1], before[1][1])
    assert torch.equal(torch.get_rng_state(), before[2])


def test_mock_loop_uses_current_inputs_preserves_rng_scope_and_fixed_noise(tmp_path):
    """Future tensors are poisoned; current-only inference and FM still work."""
    trainer = make_trainer(tmp_path)
    before = rng_snapshot()
    model_modes = [(module, module.training) for module in trainer.model.modules()]
    gradients = [
        (parameter, parameter.requires_grad) for parameter in trainer.model.parameters()
    ]
    assert trainer.evaluate() is None
    assert_rng_equal(before)
    assert all(module.training == mode for module, mode in model_modes)
    assert all(parameter.requires_grad == enabled for parameter, enabled in gradients)
    assert trainer.train_dataset.lerobot_dataset.processor.is_train
    assert not trainer.val_dataset.lerobot_dataset.processor.is_train
    assert not trainer.train_dataset.lerobot_dataset.return_images
    first = json.loads(
        (Path(trainer.output_dir) / "eval/agibot_step_000010.json").read_text()
    )
    assert first["complete"]
    for split in validation.SPLITS:
        result = first["splits"][split]
        assert result["windows"] == 2 and result["episodes"] == 1
        assert result["baselines"]["hold_current_eef"]["status"] == "complete"
        hold = result["errors"]["hold_current_eef_raw"]["endpoint"]
        for horizon in validation.HORIZONS:
            assert hold[f"h{horizon}"]["groups"]["left_xyz"][
                "position_rmse_m"
            ] == pytest.approx(np.sqrt(3) * horizon / 100, rel=1e-5)
        assert result["baselines"]["train_mean"]["status"] == "complete"
        norm = result["errors"]["sampled_normalized"]["prefix"]["h32"]["groups"][
            "left_xyz"
        ]["mse"]
        raw = result["errors"]["sampled_raw"]["prefix"]["h32"]["groups"]["left_xyz"][
            "mse"
        ]
        assert raw == pytest.approx(norm * 16, rel=1e-5)
    assert trainer.logs and all(
        key.startswith("eval/action/") for key in trainer.logs[0]
    )
    assert len(trainer.logs[0]) == 3
    assert len(trainer.model.calls) == 4
    for split in validation.SPLITS:
        result = first["splits"][split]
        assert result["tasks"]["task_0"]["errors"] == result["errors"]
        for method, views in result["errors"].items():
            for horizons in views.values():
                for metrics in horizons.values():
                    for threshold in (0.5, 0.1):
                        name = f"accuracy@{threshold}"
                        if method == "sampled_normalized":
                            assert 0 <= metrics[name] <= 1
                            assert metrics[name] == pytest.approx(
                                metrics[f"hits@{threshold}"]
                                / metrics["valid_timesteps"]
                            )
                        else:
                            assert name not in metrics
    assert not any(
        "psnr" in key or "ssim" in key or "val_loss" in key for key in trainer.logs[0]
    )
    assert not any("/tasks/" in key for key in trainer.logs[0])
    calls = trainer.model.cache_calls[:]
    assert len(calls) == 4 * (2 + 3)
    for offset in range(0, len(calls), 5):
        assert all(
            call["video_kv_cache"] is calls[offset]["video_kv_cache"]
            for call in calls[offset : offset + 5]
        )
        assert [
            call["timestep_action"].item() for call in calls[offset + 2 : offset + 5]
        ] == [100.0, 500.0, 900.0]
    trainer.global_step = 20
    assert trainer.evaluate() is None
    second = json.loads(
        (Path(trainer.output_dir) / "eval/agibot_step_000020.json").read_text()
    )
    assert first["splits"] == second["splits"]
    assert first["protocol"] == second["protocol"]
    for before_call, after_call in zip(calls, trainer.model.cache_calls[len(calls) :]):
        torch.testing.assert_close(
            before_call["latents_action"], after_call["latents_action"]
        )
    assert_rng_equal(before)


def test_accuracy_metadata_does_not_change_panel_identity(tmp_path, monkeypatch):
    """Metric-only metadata is outside the existing fixed panel/config digest."""
    trainer = make_trainer(tmp_path)
    protocol = {"fm_training_weights": {str(sigma): 1.0 for sigma in validation.SIGMAS}}
    sums = torch.zeros(
        (2, 1, len(validation.METHODS), 2, 3, 5, 26), dtype=torch.float64
    )
    counts = torch.zeros(2, 1)
    timestep_sums = torch.zeros(2, 1, 2, 3, 3, 1 + len(ACTION_LAYOUT), dtype=torch.float64)
    first = trainer._report(protocol, ["task_0"], sums, counts, timestep_sums)
    monkeypatch.setattr(validation, "ACCURACY_THRESHOLDS", (0.25, 0.125))
    second = trainer._report(protocol, ["task_0"], sums, counts, timestep_sums)
    assert (
        first["protocol"]["sampled_normalized_accuracy"]
        != second["protocol"]["sampled_normalized_accuracy"]
    )
    assert (
        first["protocol"]["panel_sha256"]
        == second["protocol"]["panel_sha256"]
        == validation._digest(protocol)
    )


def test_report_accuracy_retains_task_breakdowns_and_global_timestep_weights(
    tmp_path,
):
    """Task accuracies of one and zero with 1:9 coverage aggregate to 0.1."""
    trainer = make_trainer(tmp_path)
    manifest = make_manifest(tasks=2, train=3, val=1)
    trainer.train_dataset.lerobot_dataset.manifest = manifest
    trainer.agibot_settings = smoke_settings(windows_per_episode=1, legacy_diagnostics=True)
    trainer.agibot_panels = validation.select_panels(manifest, trainer.agibot_settings)
    sums = torch.zeros(
        (2, 2, len(validation.METHODS), 2, 3, 5, 26), dtype=torch.float64
    )
    method_index = validation.METHODS.index("sampled_normalized")
    timestep_sums = torch.zeros(2, 2, 2, 3, 3, 1 + len(ACTION_LAYOUT), dtype=torch.float64)
    target = torch.zeros(32, 26)
    for index, (error, timesteps) in enumerate(((0.0, 1), (1.0, 9))):
        valid = torch.zeros_like(target, dtype=torch.bool)
        valid[:timesteps] = True
        sums[:, index, method_index] = validation.error_sums(
            torch.full_like(target, error), target, valid, accuracy=True
        )
        timestep_sums[:, index] = validation.timestep_accuracy_sums(torch.full_like(target, error), target, valid)
    protocol = {"fm_training_weights": {str(sigma): 1.0 for sigma in validation.SIGMAS}}
    report = trainer._report(protocol, ["task_0", "task_1"], sums, torch.ones(2, 2), timestep_sums)
    assert report["version"] == 2
    assert report["protocol"]["sampled_normalized_accuracy"]["definition"] == validation.ACCURACY_DEFINITION
    for split in validation.SPLITS:
        summary = report["splits"][split]
        overall = summary["errors"]["sampled_normalized"]["prefix"]["h32"]
        for threshold in (0.5, 0.1):
            key = f"accuracy@{threshold}"
            assert overall["valid_coordinates"] == 260
            assert overall["valid_timesteps"] == 10
            assert overall[f"hits@{threshold}"] == 1
            assert overall[key] == pytest.approx(0.1)
            for index, expected in enumerate((1.0, 0.0)):
                task = summary["tasks"][f"task_{index}"]
                assert (
                    task["errors"]["sampled_normalized"]["prefix"]["h32"][key]
                    == expected
                )


@pytest.mark.parametrize("failure", ["read", "infer", "publish"])
def test_failed_evaluation_restores_state_and_raises(tmp_path, failure):
    """Failures cannot become a missing metric or leave inference hooks installed."""
    trainer = make_trainer(tmp_path, fail=failure == "read")
    trainer.model.fail = failure == "infer"
    if failure == "publish":
        trainer._publish = lambda report: (_ for _ in ()).throw(
            OSError("publication failed")
        )
    before = rng_snapshot()
    with pytest.raises(RuntimeError, match="training cannot continue"):
        trainer.evaluate()
    assert_rng_equal(before)
    assert trainer.model.dit.training and not trainer.model.vae.training
    assert "_predict_action_noise_with_cache" not in vars(trainer.model)
    assert not (Path(trainer.output_dir) / "eval/agibot_step_000010.json").exists()


def test_default_validation_omits_train_and_fm_without_changing_sampled_metrics(tmp_path):
    """Removing probes preserves sampled errors, fixed windows and training RNG."""
    assert not validation.ValidationSettings.from_config(OmegaConf.create({})).legacy_diagnostics
    trainer = make_trainer(tmp_path)
    trainer.evaluate()
    original = json.loads((Path(trainer.output_dir) / "eval/agibot_step_000010.json").read_text())
    trainer.agibot_settings = replace(trainer.agibot_settings, legacy_diagnostics=False)
    trainer.train_dataset.reads.clear()
    trainer.train_dataset.fail = True
    trainer.model.calls.clear()
    trainer.model.cache_calls.clear()
    trainer.model.train_action_scheduler.training_weight = Mock(side_effect=AssertionError("No FM weights"))
    trainer.model.train_action_scheduler.add_noise = Mock(side_effect=AssertionError("No FM evaluation"))
    trainer.global_step = 20
    before = rng_snapshot()
    trainer.evaluate()
    assert_rng_equal(before)
    compact = json.loads((Path(trainer.output_dir) / "eval/agibot_step_000020.json").read_text())
    assert compact["version"] == 3
    assert set(compact["splits"]) == {"validation"}
    assert set(compact["protocol"]["panels"]) == {"validation"}
    assert compact["protocol"]["sigmas"] == []
    assert "fm_training_weights" not in compact["protocol"]
    assert not trainer.train_dataset.reads
    assert len(trainer.model.calls) == 2
    assert len(trainer.model.cache_calls) == 4  # Two windows, two inference steps each.
    current = compact["splits"]["validation"]
    assert "baselines" not in current
    assert set(current["errors"]) == {"sampled_normalized", "sampled_raw"}
    for method in current["errors"]:
        assert current["errors"][method] == original["splits"]["validation"]["errors"][method]
    assert len(trainer.logs[-1]) == 3
    assert trainer.model.dit.training and not trainer.model.vae.training
    assert "_predict_action_noise_with_cache" not in vars(trainer.model)


def test_constructor_rejects_train_fallback_and_normalizer_mismatch(tmp_path):
    """A cloned training dataset or mismatched scale is not held-out validation."""
    trainer = make_trainer(tmp_path)
    with pytest.raises(ValueError, match="explicit held-out"):
        trainer._prepare_panels(trainer.train_dataset, trainer.train_dataset)
    norm = trainer.val_dataset.lerobot_dataset.processor.normalizer.normalizers[
        "action"
    ]["default"]
    norm.scale = norm.scale * 2
    with pytest.raises(ValueError, match="normalization differs"):
        trainer._prepare_panels(trainer.train_dataset, trainer.val_dataset)


def test_periodic_id_loss_matches_standalone_replay_and_restores_training(tmp_path):
    """A periodic point reuses the replay definition without updating training."""
    from vr4wam.research.agibot_action_loss import evaluate_window as action_loss

    trainer = make_trainer(tmp_path, legacy_diagnostics=False, action_loss_mc_samples=4)
    trainer.train_dataset.fail = True
    before = rng_snapshot()
    weights = [parameter.detach().clone() for parameter in trainer.model.parameters()]
    trainer.evaluate()
    assert_rng_equal(before)
    report = json.loads((Path(trainer.output_dir) / "eval/agibot_step_000010.json").read_text())
    assert report["version"] == 4
    assert report["protocol"]["action_loss"]["mc_samples"] == 4
    assert report["protocol"]["action_loss"]["name"] == "agibot_id_training_fm_v1"
    assert not trainer.train_dataset.reads
    assert len(trainer.val_dataset.reads) == 2
    assert len(trainer.model.loss_calls) == 8
    heldout = report["splits"]["validation"]
    assert heldout["loss_action"] == pytest.approx(sum(trainer.model.loss_calls) / 8)
    assert trainer.logs[-1]["eval/action/validation/loss_action"] == heldout["loss_action"]
    assert len(trainer.logs[-1]) == 4
    assert trainer.model.dit.training and not trainer.model.vae.training
    assert not trainer.model.vae.weight.requires_grad
    for actual, expected in zip(trainer.model.parameters(), weights):
        assert torch.equal(actual, expected) and actual.grad is None
    with validation.preserve_evaluation_state(trainer.model, [trainer.val_dataset]):
        rows = [
            action_loss(trainer.model, trainer.val_dataset[row.dataset_index], row, mc_samples=4)
            for row in trainer.agibot_panels["validation"]
        ]
    assert heldout["loss_action"] == pytest.approx(sum(row["loss_action"] for row in rows) / len(rows))
    trainer.global_step = 20
    trainer.evaluate()
    repeated = json.loads((Path(trainer.output_dir) / "eval/agibot_step_000020.json").read_text())
    assert repeated["splits"] == report["splits"]
    assert_rng_equal(before)


def test_id_loss_averages_windows_not_rank_or_task_means(tmp_path):
    """Unequal task sizes still produce a window-weighted global objective."""
    trainer = make_trainer(tmp_path, legacy_diagnostics=False, action_loss_mc_samples=4)
    sums = torch.zeros(2, 2, len(validation.METHODS), 2, 3, 5, 26, dtype=torch.float64)
    timesteps = torch.zeros(2, 2, 2, 3, 3, 1 + len(ACTION_LAYOUT), dtype=torch.float64)
    counts = torch.tensor([[0, 0], [1, 3]], dtype=torch.float64)
    draws = torch.tensor([[1, 3, 5, 7], [6, 12, 18, 24]], dtype=torch.float64)
    report = trainer._report({}, ["task_0", "task_1"], sums, counts, timesteps, action_loss_sums=draws)
    heldout = report["splits"]["validation"]
    assert heldout["loss_action"] == 4.75
    assert heldout["loss_action_draw_means"] == [1.75, 3.75, 5.75, 7.75]
    assert heldout["tasks"]["task_0"]["loss_action"] == 4.0
    assert heldout["tasks"]["task_1"]["loss_action"] == 5.0


def test_action_loss_failure_cannot_publish_or_change_training_state(tmp_path):
    """A failed original forward restores patches, RNG and module state."""
    trainer = make_trainer(tmp_path, legacy_diagnostics=False, action_loss_mc_samples=4)
    original_noise = torch.randn_like
    original_time = trainer.model.train_action_scheduler.sample_training_t
    trainer.model.training_loss = Mock(side_effect=RuntimeError("original action loss failed"))
    before = rng_snapshot()
    with pytest.raises(RuntimeError, match="original action loss failed"):
        trainer.evaluate()
    assert_rng_equal(before)
    assert torch.randn_like is original_noise
    assert trainer.model.train_action_scheduler.sample_training_t == original_time
    assert trainer.model.dit.training and not trainer.model.vae.training
    assert not trainer.logs and not (Path(trainer.output_dir) / "eval").exists()


@pytest.mark.parametrize("mode", ["pca", "semantic_vae"])
@pytest.mark.parametrize("override", [
    {}, {"state_profile_name": "dinov3_4l"}, {"state_space": "vae_dino"},
    {"state_topology": "dual"}, {"state_protocol": "vr4wam"},
    {"state_dim": 16}, {"action_condition_denoise_steps": 1},
])
def test_validation_accepts_only_matched_agibot_single_space(tmp_path, mode, override):
    """The online codec path shares action metrics, not a relaxed model contract."""
    trainer = make_trainer(tmp_path)
    model = Mock(
        spec=VR4WAMFutureState,
        model_variant="future_state_v3_wam1_shared_dino_agibot_dinov3_4l",
        state_profile_name="agibot_dinov3_4l", state_protocol="wam1",
        state_topology="shared", state_space="dino", state_dim=32,
        state_projection_mode=mode, action_condition_denoise_steps=0,
        action_condition_sigma=1.0, injection=None, proprio_dim=20,
        action_expert=SimpleNamespace(action_dim=26),
    )
    for key, value in override.items():
        setattr(model, key, value)
    if override:
        with pytest.raises(ValueError, match="only supports the 26D/20D"):
            trainer._validate_model(model)
    else:
        trainer._validate_model(model)
        model._validate_future_state.assert_called_once_with(require_teacher=True)
        model._validate_future_state.side_effect = RuntimeError("not authorized")
        with pytest.raises(RuntimeError, match="not authorized"):
            trainer._validate_model(model)


def test_constructor_checks_validation_contract_before_training(tmp_path, monkeypatch):
    """An unsupported denoising setting must not wait until step 5k to fail."""
    monkeypatch.setattr(ToyModel, "action_condition_sigma", 0.5)
    with pytest.raises(ValueError, match="only supports the 26D/20D"):
        make_trainer(tmp_path)


def distributed_worker(root, rank, world, fail, windows_per_episode, legacy_diagnostics,
                       action_loss_mc_samples=0):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{root}/process_group",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=40),
    )
    try:
        trainer = make_trainer(
            root,
            rank=rank,
            world=world,
            fail=fail and rank == 1,
            windows_per_episode=windows_per_episode,
            legacy_diagnostics=legacy_diagnostics,
            action_loss_mc_samples=action_loss_mc_samples,
        )
        try:
            trainer.evaluate()
            result = {"ok": True}
        except RuntimeError as exc:
            result = {"ok": False, "error": str(exc)}
        result["reads"] = trainer.train_dataset.reads + trainer.val_dataset.reads
        (Path(root) / f"rank_{rank}.json").write_text(json.dumps(result))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "fail,windows_per_episode", [(False, 2), (True, 2), (False, 4)]
)
@pytest.mark.parametrize("legacy_diagnostics,action_loss_mc_samples", [(False, 0), (True, 0), (False, 4)])
def test_distributed_uneven_empty_shards_and_collective_failure(
    tmp_path, fail, windows_per_episode, legacy_diagnostics, action_loss_mc_samples
):
    """Three real CPU ranks match one rank, or all report a single-rank failure."""
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available()
    ):
        pytest.skip("Gloo distributed backend unavailable")
    reference_root = tmp_path / "reference"
    reference_root.mkdir()
    reference = make_trainer(reference_root, windows_per_episode=windows_per_episode,
                             legacy_diagnostics=legacy_diagnostics,
                             action_loss_mc_samples=action_loss_mc_samples)
    reference.evaluate()
    root = tmp_path / "distributed"
    root.mkdir()
    make_trainer(root, windows_per_episode=windows_per_episode,
                 legacy_diagnostics=legacy_diagnostics,
                 action_loss_mc_samples=action_loss_mc_samples)
    context = torch.multiprocessing.get_context("spawn")
    processes = [
        context.Process(
            target=distributed_worker,
            args=(str(root), rank, 3, fail, windows_per_episode, legacy_diagnostics, action_loss_mc_samples),
        )
        for rank in range(3)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=55)
        assert all(not process.is_alive() for process in processes), (
            "Validation collectives hung"
        )
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    statuses = [
        json.loads((root / f"rank_{rank}.json").read_text()) for rank in range(3)
    ]
    output = root / "out/eval/agibot_step_000010.json"
    if windows_per_episode == 2:
        assert not statuses[2]["reads"]
    else:
        expected_reads = [4, 2, 2] if legacy_diagnostics else [2, 1, 1]
        assert [len(status["reads"]) for status in statuses] == expected_reads
    if fail:
        assert not any(result["ok"] for result in statuses)
        assert all("rank 1" in result["error"] for result in statuses)
        assert not output.exists()
    else:
        assert all(result["ok"] for result in statuses)
        single = json.loads(
            (reference_root / "out/eval/agibot_step_000010.json").read_text()
        )
        multi = json.loads(output.read_text())
        if windows_per_episode == 2:
            assert multi["splits"] == single["splits"]
        else:
            # Unequal shard grouping may change the last bit of FP64 error sums.
            def compare(expected, actual):
                if isinstance(expected, dict):
                    assert expected.keys() == actual.keys()
                    for key in expected:
                        compare(expected[key], actual[key])
                elif isinstance(expected, list):
                    assert len(expected) == len(actual)
                    for first, second in zip(expected, actual):
                        compare(first, second)
                elif isinstance(expected, float):
                    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
                else:
                    assert actual == expected

            compare(single["splits"], multi["splits"])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA training RNG requires CUDA"
)
def test_cuda_rng_is_restored(tmp_path):
    """CUDA RNG preservation is a separate GPU gate, not implied by CPU tests."""
    trainer = make_trainer(tmp_path)
    torch.cuda.init()
    before = torch.cuda.get_rng_state_all()
    with validation.preserve_evaluation_state(
        trainer.model, (trainer.train_dataset, trainer.val_dataset)
    ):
        torch.cuda.manual_seed_all(17)
        torch.rand(2, device="cuda")
    assert all(
        torch.equal(first, second)
        for first, second in zip(before, torch.cuda.get_rng_state_all())
    )
