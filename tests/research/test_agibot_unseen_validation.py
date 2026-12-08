# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU validation bridge checks. Real-weight evaluation is a separate run."""

import importlib.util
import json
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

torch = pytest.importorskip("torch")

from vr4wam.research import agibot_validation as metrics
from vr4wam.research.agibot_unseen_protocol import build_split
from vr4wam.research.agibot_unseen_validation import (
    AgiBotUnseenTaskDataset,
    evaluate,
    make_report,
    prepare_panel,
    summarize,
)


def inputs():
    spec = importlib.util.spec_from_file_location(
        "unseen_test_data", Path(__file__).with_name("test_agibot_unseen_protocol.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.inputs()


def test_unseen_dataset_checks_original_training_stats(tmp_path):
    """Accept original train-only stats and reject fitting on the new holdout."""
    population, training, selection = inputs()
    manifest = build_split(population, training, selection)
    train_path, val_path = tmp_path / "train.json", tmp_path / "unseen.json"
    train_path.write_text(json.dumps(training))
    val_path.write_text(json.dumps(manifest))
    shape = {"images": [], "action": [{"key": "default", "raw_shape": 26, "shape": 26}],
             "state": [{"key": "default", "raw_shape": 20, "shape": 20}]}
    source = AgiBotUnseenTaskDataset(
        training_manifest_path=train_path, data_root=tmp_path, manifest_path=val_path,
        split="validation", shape_meta=shape,
    )
    stats = {
        "agibot_supervision": "achieved_eef_waist_head_next_state_gripper_base_command",
        "agibot_normalization_split": "train", "agibot_action_horizon": 32,
        "agibot_train_episodes": [["task_1", 0]],
        **{category: {"default": {f"global_{name}": [0.0] * dimension
                                    for name in ("min", "max", "mean", "std")}}
           for category, dimension in (("action", 26), ("state", 20))},
    }
    source.validate_dataset_stats(stats)
    source.processor = SimpleNamespace(action_state_transforms=None, normalizer=SimpleNamespace(stats=stats))
    wrapper = SimpleNamespace(lerobot_dataset=source, skip_padding_as_possible=False)
    assert len(prepare_panel(wrapper)) == 1600
    bad = deepcopy(stats)
    bad["agibot_train_episodes"] = [["task_100", 0]]
    with pytest.raises(ValueError, match="agibot_train_episodes"):
        source.validate_dataset_stats(bad)
    with pytest.raises(ValueError, match="train only"):
        source.get_dataset_stats(Mock())


def test_unseen_summary_uses_existing_metric_reductions():
    """All-dimension accuracy, raw errors and hold-current counts stay compatible."""
    prediction = torch.zeros(32, 26)
    target = torch.zeros_like(prediction)
    prediction[0, 0] = 1.0
    valid = torch.ones(32, dtype=torch.bool)
    errors = metrics.error_sums(prediction, target, valid, accuracy=True)
    timestep = metrics.timestep_accuracy_sums(prediction, target, valid)
    values = torch.zeros(len(metrics.METHODS), 2, 3, 5, 26, dtype=torch.float64)
    for index, method in enumerate(metrics.METHODS):
        values[index, :, :, :5 if method == "sampled_normalized" else 3] = (
            errors if method == "sampled_normalized" else errors[:, :, :3]
        )
    result = summarize(values, timestep, 1, legacy_diagnostics=True)
    actual = result["errors"]["sampled_normalized"]["prefix"]["h32"]
    expected = metrics.summarize_errors(errors, timestep_sums=timestep)["prefix"]["h32"]
    assert actual == expected
    assert actual["accuracy@0.5"] == 31 / 32
    assert result["baselines"]["hold_current_eef"]["status"] == "complete"
    compact = summarize(values, timestep, 1)
    assert set(compact["errors"]) == {"sampled_normalized", "sampled_raw"}
    assert compact["errors"]["sampled_normalized"] == result["errors"]["sampled_normalized"]
    assert "baselines" not in compact


def test_loop_uses_only_validation_and_restores_state(tmp_path, monkeypatch):
    """Exercise the new loop with existing poisoned-future synthetic model inputs."""
    spec = importlib.util.spec_from_file_location(
        "agibot_metric_test_helpers", Path(__file__).with_name("test_agibot_validation.py"),
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    trainer = helper.make_trainer(tmp_path)
    source = trainer.val_dataset.lerobot_dataset
    source.training_manifest = deepcopy(source.manifest)
    source.manifest["scope"] = "synthetic unseen test"
    for task in source.manifest["tasks"]:
        task["semantic_review"] = {"goal": task["dataset"]}
    rows = [replace(row, split="unseen_task") for row in trainer.agibot_panels["validation"]]
    monkeypatch.setattr("vr4wam.research.agibot_unseen_validation.prepare_panel", lambda _: rows)
    before = helper.rng_snapshot()
    reports = []
    evaluate(trainer.model, trainer.val_dataset, trainer.accelerator,
             {"checkpoint_prefix": "test", "training_job": 1, "wandb_path": "test/test/test",
              "source_archive": "test"}, publish=reports.append)
    helper.assert_rng_equal(before)
    assert len(reports) == 1 and reports[0]["complete"]
    assert set(reports[0]["splits"]) == {"unseen_task"}
    assert reports[0]["splits"]["unseen_task"]["windows"] == len(rows)
    assert reports[0]["protocol"]["inference_steps"] == 10
    assert reports[0]["protocol"]["sigmas"] == ()
    assert set(reports[0]["splits"]["unseen_task"]["errors"]) == {"sampled_normalized", "sampled_raw"}
    assert len(trainer.model.cache_calls) == len(rows) * 10
    assert len(metrics._wandb_metrics(reports[0])) == 3


def test_setup_failure_reaches_collective_error_path(monkeypatch):
    """A local setup error is gathered before peers compare protocol digests."""
    collective = Mock(side_effect=lambda _, status: [status])
    monkeypatch.setattr(metrics, "_collective_status", collective)
    monkeypatch.setattr("vr4wam.research.agibot_unseen_validation.prepare_protocol",
                        Mock(side_effect=ValueError("bad local data")))
    with pytest.raises(RuntimeError, match="bad local data"):
        evaluate(None, None, None, {}, publish=Mock())
    assert collective.call_count == 1
    assert collective.call_args.args[1]["protocol"] is None


def paired_trainer(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "agibot_paired_helpers", Path(__file__).with_name("test_agibot_validation.py"),
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    trainer = helper.make_trainer(tmp_path, legacy_diagnostics=False)
    unseen = deepcopy(trainer.val_dataset)
    source = unseen.lerobot_dataset
    source.training_manifest = deepcopy(trainer.train_dataset.lerobot_dataset.manifest)
    source.manifest["scope"] = "synthetic unseen tasks"
    for task in source.manifest["tasks"]:
        task["semantic_review"] = {"goal": task["dataset"]}
    rows = [replace(row, split="unseen_task") for row in trainer.agibot_panels["validation"]]
    monkeypatch.setattr("vr4wam.research.agibot_unseen_validation.prepare_panel", lambda _: rows)
    builder = Mock(return_value=unseen)
    monkeypatch.setattr("vr4wam.research.agibot_unseen_validation.build_dataset", builder)
    trainer.cfg.agibot_unseen_validation = {"manifest_path": "frozen-unseen.json"}
    return trainer, unseen, helper, builder


def test_periodic_validation_publishes_id_and_ood_once_at_current_step(tmp_path, monkeypatch):
    trainer, unseen, helper, builder = paired_trainer(tmp_path, monkeypatch)
    trainer.train_dataset.fail = True
    before = helper.rng_snapshot()
    trainer.global_step = 5000
    trainer.evaluate()
    helper.assert_rng_equal(before)
    path = Path(trainer.output_dir) / "eval/agibot_step_005000.json"
    report = json.loads(path.read_text())
    assert report["step"] == 5000
    assert set(report["splits"]) == {"validation", "unseen_task"}
    assert report["protocol"]["unseen_task"]["inference_steps"] == trainer.eval_num_inference_steps
    assert report["protocol"]["unseen_task"]["normalization_sha256"] == report["protocol"]["normalization_sha256"]
    assert len(trainer.logs) == 1 and len(trainer.logs[0]) == 6
    assert not any("mae" in key or "/train/" in key or "fm_sigma" in key for key in trainer.logs[0])
    assert not trainer.train_dataset.reads
    assert len(unseen.reads) == len(trainer.val_dataset.reads) == 2
    assert trainer.model.dit.training and not trainer.model.vae.training
    original_id = deepcopy(report["splits"]["validation"])
    trainer.global_step = 10000
    trainer.evaluate()
    builder.assert_called_once()
    second = json.loads((path.parent / "agibot_step_010000.json").read_text())
    assert second["splits"] == report["splits"]
    trainer.cfg.agibot_unseen_validation.manifest_path = None
    trainer.global_step = 15000
    trainer.evaluate()
    id_only = json.loads((path.parent / "agibot_step_015000.json").read_text())
    assert id_only["splits"]["validation"] == original_id
    assert len(trainer.logs[-1]) == 3


@pytest.mark.parametrize("ood_mc_samples", [0, 4])
def test_action_loss_does_not_change_sampled_id_or_ood(tmp_path, monkeypatch, ood_mc_samples):
    """Adding original-objective replay must not alter deployment predictions."""
    trainer, unseen, helper, _ = paired_trainer(tmp_path, monkeypatch)
    trainer.train_dataset.fail = True
    trainer.evaluate()
    path = Path(trainer.output_dir) / "eval/agibot_step_000010.json"
    original = json.loads(path.read_text())
    trainer.agibot_settings = replace(trainer.agibot_settings, action_loss_mc_samples=4)
    trainer.cfg.agibot_unseen_validation.action_loss_mc_samples = ood_mc_samples
    trainer.val_dataset.fm_ready = True
    unseen.fm_ready = True
    trainer.val_dataset.reads.clear()
    unseen.reads.clear()
    before = helper.rng_snapshot()
    weights = [parameter.detach().clone() for parameter in trainer.model.parameters()]
    trainer.evaluate()
    helper.assert_rng_equal(before)
    updated = json.loads(path.read_text())
    assert updated["splits"]["unseen_task"]["errors"] == original["splits"]["unseen_task"]["errors"]
    assert updated["splits"]["validation"]["errors"] == original["splits"]["validation"]["errors"]
    assert len(trainer.model.loss_calls) == 8 + 2 * ood_mc_samples
    assert len(trainer.val_dataset.reads) == len(unseen.reads) == 2
    assert len(trainer.logs[-1]) == 7 + bool(ood_mc_samples)
    assert "eval/action/validation/loss_action" in trainer.logs[-1]
    assert not trainer.train_dataset.reads
    assert trainer.model.dit.training and not trainer.model.vae.training
    assert not trainer.model.vae.weight.requires_grad
    for actual, expected in zip(trainer.model.parameters(), weights):
        assert torch.equal(actual, expected) and actual.grad is None
    if not ood_mc_samples:
        assert updated["splits"]["unseen_task"] == original["splits"]["unseen_task"]
        return

    from vr4wam.research.agibot_action_loss import evaluate_window as action_loss

    heldout = updated["splits"]["unseen_task"]
    protocol = updated["protocol"]["unseen_task"]["action_loss"]
    assert protocol["mc_samples"] == 4 and protocol["seed"] == 1729
    assert protocol["name"] == "agibot_ood_training_fm_v1"
    assert trainer.logs[-1]["eval/action/unseen_task/loss_action"] == heldout["loss_action"]
    panel = [metrics.PanelWindow(**row) for row in updated["protocol"]["unseen_task"]["panels"]]
    with metrics.preserve_evaluation_state(trainer.model, [unseen]):
        rows = [
            action_loss(trainer.model, unseen[row.dataset_index], row, mc_samples=4)
            for row in panel
        ]
    assert heldout["loss_action"] == pytest.approx(sum(row["loss_action"] for row in rows) / len(rows))
    assert heldout["loss_action_draw_means"] == pytest.approx([
        sum(row["draws"][draw]["loss_action"] for row in rows) / len(rows) for draw in range(4)
    ])
    assert heldout["tasks"][next(iter(heldout["tasks"]))]["loss_action"] == heldout["loss_action"]
    helper.assert_rng_equal(before)
    trainer.global_step = 5000
    trainer.evaluate()
    repeated = json.loads((path.parent / "agibot_step_005000.json").read_text())
    assert repeated["splits"] == updated["splits"]
    helper.assert_rng_equal(before)


def test_ood_loss_failure_cannot_publish_partial_id_report(tmp_path, monkeypatch):
    """A failed original OOD forward restores training and publishes no partial point."""
    trainer, unseen, helper, _ = paired_trainer(tmp_path, monkeypatch)
    trainer.cfg.agibot_unseen_validation.action_loss_mc_samples = 4
    unseen.fm_ready = True
    trainer.model.training_loss = Mock(side_effect=RuntimeError("OOD loss failed"))
    before = helper.rng_snapshot()
    original_noise = torch.randn_like
    original_time = trainer.model.train_action_scheduler.sample_training_t
    with pytest.raises(RuntimeError, match="OOD loss failed"):
        trainer.evaluate()
    helper.assert_rng_equal(before)
    assert torch.randn_like is original_noise
    assert trainer.model.train_action_scheduler.sample_training_t == original_time
    assert trainer.model.dit.training and not trainer.model.vae.training
    assert not trainer.logs and not (Path(trainer.output_dir) / "eval").exists()


def test_ood_loss_averages_windows_not_task_means():
    """Unequal task sizes retain the same window/draw average as standalone replay."""
    tasks = ["task_0", "task_1"]
    rows = [metrics.PanelWindow("unseen_task", task, 0, index, index)
            for index, task in enumerate(["task_0", "task_1", "task_1", "task_1"])]
    source = SimpleNamespace(manifest={
        "scope": "synthetic", "tasks": [
            {"dataset": name, "semantic_review": {}, "validation": [{"tasks": [name]}]}
            for name in tasks
        ],
    })
    sums = torch.zeros(2, len(metrics.METHODS), 2, 3, 5, 26, dtype=torch.float64)
    timesteps = torch.zeros(2, 2, 3, 3, 1 + len(metrics.ACTION_LAYOUT), dtype=torch.float64)
    counts = torch.tensor([1, 3], dtype=torch.float64)
    draws = torch.tensor([[1, 3, 5, 7], [6, 12, 18, 24]], dtype=torch.float64)
    report = make_report(
        source, rows, tasks, sums, timesteps, counts,
        {"settings": {"action_loss_mc_samples": 4}}, None, action_loss_sums=draws,
    )
    heldout = report["splits"]["unseen_task"]
    assert heldout["loss_action"] == 4.75
    assert heldout["loss_action_draw_means"] == [1.75, 3.75, 5.75, 7.75]
    assert heldout["tasks"]["task_0"]["loss_action"] == 4.0
    assert heldout["tasks"]["task_1"]["loss_action"] == 5.0


def distributed_ood_worker(root, rank, fail):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{root}/process_group", rank=rank, world_size=3,
        timeout=timedelta(seconds=40),
    )
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            trainer, unseen, helper, _ = paired_trainer(Path(root), monkeypatch)
            trainer.accelerator = helper.ToyAccelerator(rank, 3)
            trainer.cfg.agibot_unseen_validation.action_loss_mc_samples = 4
            unseen.fm_ready = True
            if fail and rank == 1:
                trainer.model.training_loss = Mock(side_effect=RuntimeError("OOD loss failed"))
            before = helper.rng_snapshot()
            try:
                trainer.evaluate()
                result = {"ok": True}
            except RuntimeError as exc:
                result = {"ok": False, "error": str(exc)}
            helper.assert_rng_equal(before)
            result["ood_reads"] = unseen.reads
            (Path(root) / f"rank_{rank}.json").write_text(json.dumps(result))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("fail", [False, True])
def test_ood_loss_distributed_empty_shard_and_collective_failure(tmp_path, monkeypatch, fail):
    """Three ranks for two windows must agree with one rank or all fail together."""
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("Gloo distributed backend unavailable")
    reference_root, root = tmp_path / "reference", tmp_path / "distributed"
    reference_root.mkdir()
    root.mkdir()
    trainer, unseen, _, _ = paired_trainer(reference_root, monkeypatch)
    trainer.cfg.agibot_unseen_validation.action_loss_mc_samples = 4
    unseen.fm_ready = True
    trainer.evaluate()
    paired_trainer(root, monkeypatch)  # Write the shared synthetic manifest before spawning.
    context = torch.multiprocessing.get_context("spawn")
    processes = [context.Process(target=distributed_ood_worker, args=(str(root), rank, fail))
                 for rank in range(3)]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=55)
        assert all(not process.is_alive() and process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    results = [json.loads((root / f"rank_{rank}.json").read_text()) for rank in range(3)]
    assert not results[2]["ood_reads"]
    output = root / "out/eval/agibot_step_000010.json"
    if fail:
        assert all(not result["ok"] and "rank 1" in result["error"] for result in results)
        assert not output.exists()
    else:
        assert all(result["ok"] for result in results)
        reference = json.loads((reference_root / "out/eval/agibot_step_000010.json").read_text())
        assert json.loads(output.read_text())["splits"] == reference["splits"]


@pytest.mark.parametrize("failure", ["load", "normalization", "manifest"])
def test_unseen_failure_does_not_publish_partial_id_or_change_rng(tmp_path, monkeypatch, failure):
    trainer, unseen, helper, _ = paired_trainer(tmp_path, monkeypatch)
    if failure == "load":
        unseen.fail = True
    elif failure == "normalization":
        unseen.lerobot_dataset.processor.normalizer.normalizers["action"]["default"].scale[0] += 1
    else:
        unseen.lerobot_dataset.training_manifest["test_changed"] = True
    before = helper.rng_snapshot()
    with pytest.raises(RuntimeError):
        trainer.evaluate()
    helper.assert_rng_equal(before)
    assert trainer.model.dit.training and not trainer.model.vae.training
    assert not trainer.logs and not (Path(trainer.output_dir) / "eval").exists()


def test_unseen_loader_clones_original_validation_contract(monkeypatch):
    from vr4wam.research.agibot_unseen_validation import build_dataset

    cfg = OmegaConf.create({
        "data": {"val": {
            "base_dataset": {"_target_": "old", "manifest_path": "original-train.json", "split": "validation"},
            "is_training_set": False, "pretrained_norm_stats": "train-only-stats.json",
            "text_embedding_cache_dir": "train-text", "num_frames": 33,
            "processor": {"shape_meta": {"action": 26, "state": 20}},
        }},
        "agibot_unseen_validation": {"manifest_path": "unseen.json", "text_cache_dir": "unseen-text"},
    })
    before = deepcopy(cfg)
    constructor = Mock(side_effect=lambda config: config)
    monkeypatch.setattr("hydra.utils.instantiate", constructor)
    actual = build_dataset(cfg)
    assert cfg == before
    assert actual.base_dataset.training_manifest_path == "original-train.json"
    assert actual.base_dataset.manifest_path == "unseen.json"
    assert actual.base_dataset.split == "validation" and not actual.is_training_set
    assert actual.text_embedding_cache_dir == "unseen-text"
    for key in ("pretrained_norm_stats", "num_frames", "processor"):
        assert actual[key] == cfg.data.val[key]
