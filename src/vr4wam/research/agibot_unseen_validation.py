# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Evaluation-only task holdout, using the existing action metric implementation."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from omegaconf import OmegaConf

from vr4wam.datasets.lerobot.agibot_dataset import AgiBotWindowDataset
from vr4wam.research import agibot_validation as metrics
from vr4wam.research.agibot_unseen_protocol import PROTOCOL, digest, validate_split


class AgiBotUnseenTaskDataset(AgiBotWindowDataset):
    """Reuse original train statistics without placing unseen data in train."""

    def __init__(self, *, training_manifest_path, **kwargs):
        if kwargs.get("split") != "validation":
            raise ValueError("Unseen-task source is evaluation-only")
        super().__init__(**kwargs)
        self.training_manifest = json.loads(Path(training_manifest_path).read_text())
        validate_split(self.manifest, self.training_manifest)
        # The base validator checks this list against the original stats artifact.
        self.train_episode_ids = [
            [task["dataset"], row["episode_index"]]
            for task in self.training_manifest["tasks"] for row in task["train"]
        ]


def build_dataset(cfg):
    """Clone the ID validation loader, changing only task selection and text cache."""
    from hydra.utils import instantiate

    config = OmegaConf.create(OmegaConf.to_container(cfg.data.val, resolve=True))
    config.base_dataset._target_ = (
        "vr4wam.research.agibot_unseen_validation.AgiBotUnseenTaskDataset"
    )
    config.base_dataset.training_manifest_path = config.base_dataset.manifest_path
    config.base_dataset.manifest_path = cfg.agibot_unseen_validation.manifest_path
    cache = OmegaConf.select(cfg, "agibot_unseen_validation.text_cache_dir")
    if cache:
        config.text_embedding_cache_dir = cache
    return instantiate(config)


def prepare_panel(dataset):
    source = dataset.lerobot_dataset
    if not isinstance(source, AgiBotUnseenTaskDataset) or source.is_training_set:
        raise ValueError("An explicit unseen-task validation dataset is required")
    if dataset.skip_padding_as_possible or source.processor.action_state_transforms:
        raise ValueError("Do not change fixed-window loading or action encoding")
    source.validate_dataset_stats(source.processor.normalizer.stats)
    rows = [metrics.PanelWindow(**row) for row in source.manifest["panels"]]
    for row in rows:
        index, start = source.locate(row.dataset_index)
        record = source.records[index]
        if (record["dataset"], record["episode_index"], start) != (
            row.dataset, row.episode_index, row.frame_start,
        ):
            raise ValueError("Unseen panel indices disagree with source")
    if len(rows) != 1600:
        raise ValueError("Expected 1,600 unseen-task windows")
    return rows


def summarize(values, timestep_values, count, *, legacy_diagnostics=False):
    errors = {
        method: metrics.summarize_errors(
            values[index] if method == "sampled_normalized" else values[index, :, :, :3],
            raw=method.endswith("_raw"),
            timestep_sums=timestep_values if method == "sampled_normalized" else None,
        )
        for index, method in enumerate(metrics.METHODS)
        if legacy_diagnostics or method in metrics.METHODS[:2]
    }
    if not legacy_diagnostics:
        return {"windows": int(count), "errors": errors}
    hold = values[metrics.METHODS.index("hold_current_eef_raw"), 0, 0, 0]
    coverage = hold[[*range(9), *range(10, 19)]]
    return {
        "windows": int(count), "errors": errors,
        "baselines": {
            "hold_current_eef": {
                "available_windows": int(coverage.min()),
                "windows_per_eef_dim": coverage.int().tolist(),
                "status": "complete" if (coverage == count).all() else "partial",
                "source": "Raw current EEF state, not provided as extra policy input",
            },
            "train_mean": {"source": "Original train-only normalizer mean"},
        },
    }


def make_report(source, rows, tasks, sums, timestep_sums, counts, protocol, run, *,
                step=30000, action_loss_sums=None):
    expected = Counter(row.dataset for row in rows)
    if counts.tolist() != [expected[name] for name in tasks]:
        raise ValueError("Incomplete or duplicated unseen-task reduction")
    report = {
        "complete": True, "version": 3 if action_loss_sums is not None else 2, "step": step,
        "scope": source.manifest["scope"], "protocol": protocol,
        "task_metadata": {
            task["dataset"]: {"semantic_review": task["semantic_review"],
                              "instruction": task["validation"][0]["tasks"][0]}
            for task in source.manifest["tasks"]
        },
        "splits": {"unseen_task": {
            **summarize(sums.sum(0), timestep_sums.sum(0), counts.sum()),
            "episodes": len({(row.dataset, row.episode_index) for row in rows}),
            "tasks": {
                name: summarize(sums[index], timestep_sums[index], counts[index])
                for index, name in enumerate(tasks)
            },
        }},
    }
    mc_samples = protocol["settings"].get("action_loss_mc_samples", 0)
    if mc_samples:
        if (
            action_loss_sums is None
            or action_loss_sums.shape != (len(tasks), mc_samples)
            or not torch.isfinite(action_loss_sums).all()
            or (action_loss_sums < 0).any()
            or (counts <= 0).any()
        ):
            raise ValueError("Invalid OOD action loss reduction")

        def loss_summary(draw_sums, count):
            means = draw_sums / count
            return {"loss_action": float(means.mean()), "loss_action_draw_means": means.tolist()}

        heldout = report["splits"]["unseen_task"]
        heldout.update(loss_summary(action_loss_sums.sum(0), counts.sum()))
        for index, task in enumerate(tasks):
            heldout["tasks"][task].update(loss_summary(action_loss_sums[index], counts[index]))
    if run is not None:
        report.update(
            checkpoint=f"{run['checkpoint_prefix']}/step_{step:06d}.pt",
            **{name: run[name] for name in ("training_job", "wandb_path", "source_archive")},
        )
    return report


def prepare_protocol(model, dataset, *, inference_steps=10, action_loss_mc_samples=0):
    settings = metrics.ValidationSettings(
        expected_train_per_task=500, expected_val_per_task=20,
        action_loss_mc_samples=action_loss_mc_samples,
    )
    rows = prepare_panel(dataset)
    tasks = sorted({row.dataset for row in rows})
    source = dataset.lerobot_dataset
    protocol = {
        "action_dim": source.action_dim,
        "proprio_interface": source.proprio_interface,
        "name": PROTOCOL, "settings": asdict(settings),
        "manifest_sha256": digest(source.manifest),
        "training_manifest_sha256": digest(source.training_manifest),
        "normalization_sha256": metrics._normalization_identity(dataset),
        "panels": [asdict(row) for row in rows], "inference_steps": inference_steps,
        "inference_sigma_shift": model.infer_action_scheduler.shift,
        "sampled_normalized_accuracy": {"definition": metrics.ACCURACY_DEFINITION,
                                         "thresholds": metrics.ACCURACY_THRESHOLDS},
        "sigmas": (), "target_offsets": {name: (0 if name.endswith("command") else 1)
                                         for name in source.action_layout},
        "horizons": metrics.HORIZONS,
        "metric_profile": (
            "heldout_sampled_actions_with_ood_loss_v1" if action_loss_mc_samples
            else "heldout_sampled_actions_v1"
        ),
        "raw_target": "Unclipped raw labels; prediction inverse-normalized using original train stats",
    }
    if action_loss_mc_samples:
        scheduler = model.train_action_scheduler
        protocol["action_loss"] = {
            "name": "agibot_ood_training_fm_v1", "split": "unseen_task",
            "mc_samples": action_loss_mc_samples, "seed": settings.seed,
            "loss": "original model.training_loss loss_action, arithmetic mean",
            "loss_lambda_action": model.loss_lambda_action,
            "scheduler": {
                "num_train_timesteps": scheduler.num_train_timesteps,
                "shift": scheduler.shift,
            },
            "sampling": "paired per window/draw; independent of rank and checkpoint",
            "model_mode": "eval", "no_optimizer": True,
        }
    return settings, rows, tasks, source, protocol


@torch.no_grad()
def evaluate(model, dataset, accelerator, run=None, *, publish, step=30000,
             inference_steps=10, action_loss_mc_samples=0):
    """No trainer, optimizer, training panel, or shared W&B writer is created."""
    error, protocol = None, None
    try:
        if type(step) is not int or step < 0 or type(inference_steps) is not int or inference_steps < 1:
            raise ValueError("Expected a nonnegative checkpoint step and positive inference steps")
        settings, rows, tasks, source, protocol = prepare_protocol(
            model, dataset, inference_steps=inference_steps,
            action_loss_mc_samples=action_loss_mc_samples,
        )
    except Exception as exc:  # noqa: BLE001 - every rank must reach the status collective
        error = f"{type(exc).__name__}: {exc}"
    statuses = metrics._collective_status(accelerator, {
        "error": error, "protocol": digest(protocol) if error is None else None, "step": step,
    })
    metrics._raise_collective_errors(statuses)
    if len({(status["protocol"], status["step"]) for status in statuses}) != 1:
        raise ValueError("Unseen protocol differs across ranks")
    sums = torch.zeros(
        (len(tasks), len(metrics.METHODS), 2, 3, 5, source.action_dim), dtype=torch.float64,
    )
    timestep_sums = torch.zeros(
        (len(tasks), 2, 3, 3, 1 + len(source.action_layout)), dtype=torch.float64,
    )
    counts = torch.zeros(len(tasks), dtype=torch.float64)
    action_loss_sums = (
        torch.zeros((len(tasks), action_loss_mc_samples), dtype=torch.float64)
        if action_loss_mc_samples else None
    )
    normalizer = source.processor.normalizer.normalizers["action"]["default"]
    task_indices = {name: index for index, name in enumerate(tasks)}
    error = None
    with metrics.preserve_evaluation_state(model, (dataset,)):
        try:
            shard = rows[accelerator.process_index::accelerator.num_processes]
            for index, row in enumerate(shard):
                metrics._seed_sample(row.seed(settings.seed, "sample"))
                sample = dataset[row.dataset_index]
                raw = source.raw_window(row.dataset_index, images=False)
                if int(raw["idx"]) != row.dataset_index:
                    raise ValueError("Raw window identity differs")
                if ("video_latent_cache_index" in sample
                        and int(sample["video_latent_cache_index"]) != row.dataset_index):
                    raise ValueError("Sample window identity differs")
                values = metrics.evaluate_window(model, sample, raw, row, settings, normalizer, inference_steps)
                task_index = task_indices[row.dataset]
                if action_loss_sums is not None:
                    from vr4wam.research.agibot_action_loss import evaluate_window as evaluate_action_loss

                    action_loss = evaluate_action_loss(
                        model, sample, row, mc_samples=action_loss_mc_samples, seed=settings.seed,
                    )
                    action_loss_sums[task_index] += torch.tensor(
                        [draw["loss_action"] for draw in action_loss["draws"]], dtype=torch.float64,
                    )
                for method, value in values.items():
                    if method == "sampled_timestep_accuracy":
                        timestep_sums[task_index] += value
                    else:
                        sums[task_index, metrics.METHODS.index(method), :, :, :value.shape[-2]] += value
                counts[task_index] += 1
                if (index + 1) % 20 == 0:
                    print(f"UNSEEN_PROGRESS rank={accelerator.process_index} windows={index + 1}/{len(shard)}", flush=True)
        except Exception as exc:  # noqa: BLE001 - propagate errors to all ranks
            error = f"{type(exc).__name__}: {exc}"
        metrics._raise_collective_errors(metrics._collective_status(accelerator, {"error": error}))
        sums = accelerator.reduce(sums.to(accelerator.device), reduction="sum").cpu()
        timestep_sums = accelerator.reduce(timestep_sums.to(accelerator.device), reduction="sum").cpu()
        counts = accelerator.reduce(counts.to(accelerator.device), reduction="sum").cpu()
        if action_loss_sums is not None:
            action_loss_sums = accelerator.reduce(
                action_loss_sums.to(accelerator.device), reduction="sum",
            ).cpu()
        error = None
        if accelerator.is_main_process:
            try:
                publish(make_report(
                    source, rows, tasks, sums, timestep_sums, counts, protocol, run,
                    step=step, action_loss_sums=action_loss_sums,
                ))
            except Exception as exc:  # noqa: BLE001 - propagate publication failures
                error = f"{type(exc).__name__}: {exc}"
        metrics._raise_collective_errors(metrics._collective_status(accelerator, {"error": error}))
