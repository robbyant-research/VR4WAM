# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_ROOT = PROJECT_ROOT / "benchmarks"
if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))

runtime = importlib.import_module("robodojo.runtime")
protocol_module = importlib.import_module("robodojo.protocol")
load_protocol = protocol_module.load_protocol
logical_tasks = protocol_module.logical_tasks
runnable_tasks = protocol_module.runnable_tasks
select_runnable_tasks = protocol_module.select_runnable_tasks
shard_runnable_tasks = protocol_module.shard_runnable_tasks
required_policy_files = protocol_module.required_policy_files
POLICY_SOURCES = PROJECT_ROOT / "benchmarks" / "robodojo" / "xpolicylab_vr4wam"


def _compose(config_name: str, overrides=()):
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(PROJECT_ROOT / "configs"),
    ):
        return compose(config_name=config_name, overrides=list(overrides))


def test_robodojo_finetune_config_is_explicit():
    """The RoboDojo fine-tuning protocol of the paper: 15k steps at batch 4 per GPU, three cameras, EEF16 data.
    Composed as the deploy policy composes it: ``sim_robotwin.yaml`` with the model's training overrides."""
    cfg = _compose(
        "sim_robotwin.yaml",
        overrides=["benchmark=robodojo_finetune", "space=vjepa21", "finetune_checkpoint=pretrained.pt"],
    )

    assert cfg.batch_size == 4
    assert cfg.max_steps == 15_000
    assert cfg.learning_rate == 1e-4
    assert cfg.model.action_interface == "relative_canonical"
    assert cfg.model.skip_dit_load_from_pretrain is True
    assert [entry.key for entry in cfg.data.train.shape_meta.images][0] == "cam_high"
    assert cfg.data.train.concat_multi_camera == "robotwin"
    assert cfg.data.train.num_frames == 33


def test_robodojo_protocol_has_42_logical_tasks_and_54_runnable_tasks():
    protocol = load_protocol()
    logical = logical_tasks(protocol)
    runnable = runnable_tasks(protocol)

    assert len(logical) == len(set(logical)) == 42
    assert len(runnable) == len(set(runnable)) == 54
    assert protocol["evaluation"]["required_cells"] == 126
    assert protocol["evaluation"]["seeds"] == [0, 1, 2]
    assert protocol["evaluation"]["standalone_episodes"] == 50
    assert protocol["evaluation"]["paired_half_episodes"] == 25

    generalization = protocol["evaluation"]["dimensions"]["generalization"]
    for task in generalization:
        assert task in runnable
        assert f"{task}_random" in runnable


def test_robodojo_protocol_pins_the_end_effector_runtime():
    """The default protocol is RoboDojo Verified (87c83151) with its XPolicyLab submodule and end-effector actions."""
    protocol = load_protocol()
    sources = protocol["sources"]

    assert protocol["name"] == "87c83151"
    assert {name: sources[name]["commit"] for name in ("robodojo", "xpolicylab", "isaaclab", "curobo")} == {
        "robodojo": "87c83151bcd040c9d22dfeb81873321b60e4f477",
        "xpolicylab": "e17e8b0934d193374a1aa16d90c9f0c64ca46d2e",
        "isaaclab": "afca7b09d60d8beb9c1cb28b43066499940b969b",
        "curobo": "d17b54ce32cba095c0b000c4c58777075d11de0e",
    }
    assert sources["assets"]["revision"] == "7289160159f99f9a65d3dc56921b053e14676326"
    assert (sources["assets"]["file_count"], sources["assets"]["total_bytes"]) == (15018, 41312024836)
    assert protocol["evaluation"]["action_type"] == "ee"
    assert load_protocol("87c83151") == protocol
    assert protocol["environment"] == {
        "python": "3.11",
        "isaac_sim": "5.1.0",
        "isaac_lab": "2.3.2",
        "torch": "2.7.0+cu128",
        "requires_rt_cores": True,
    }
    # This XPolicyLab checks action chunks as joint actions unless the slot's deploy.py passes the action type.
    assert required_policy_files(protocol, "ee") == ["deploy.py"]
    assert required_policy_files(protocol, "joint") == []


def test_robodojo_earlier_pin_keeps_the_tasks_and_the_evaluation_settings():
    """``f57e163`` stays selectable: other commits and assets, the same tasks, seeds, episode counts and weights."""
    verified = load_protocol()
    earlier = load_protocol("f57e163")

    assert earlier["name"] == "f57e163"
    assert {name: earlier["sources"][name]["commit"] for name in ("robodojo", "xpolicylab", "isaaclab", "curobo")} == {
        "robodojo": "f57e1633ffed59761bc8e568cfe7530c4b33381c",
        "xpolicylab": "5d0be1499634d3176258c8f2e31f5fe816497b0a",
        "isaaclab": "afca7b09d60d8beb9c1cb28b43066499940b969b",
        "curobo": "d17b54ce32cba095c0b000c4c58777075d11de0e",
    }
    assert earlier["sources"]["assets"]["revision"] == "1127bda94f172d757386945af3eb3a6754d1a4e6"
    assert earlier["evaluation"] == verified["evaluation"]
    assert earlier["environment"] == verified["environment"]
    assert earlier["runtime_weights_s"] == verified["runtime_weights_s"]
    assert earlier["metrics"]["per_cell"] == verified["metrics"]["per_cell"]
    assert earlier["metrics"]["overall"] == verified["metrics"]["overall"]
    assert required_policy_files(earlier, "ee") == []
    assert sorted(protocol_module.PROTOCOL_PATHS) == ["87c83151", "f57e163"]
    with pytest.raises(ValueError, match="Unknown RoboDojo protocol"):
        load_protocol("e0703b03")


def test_robodojo_sharding_keeps_generalization_pairs_together():
    protocol = load_protocol()
    shards = [
        shard_runnable_tasks(protocol, shard_count=8, shard_index=index)
        for index in range(8)
    ]
    flattened = [task for shard in shards for task in shard]

    assert set(flattened) == set(runnable_tasks(protocol))
    assert len(flattened) == len(set(flattened))
    for base in protocol["evaluation"]["dimensions"]["generalization"]:
        owners = [index for index, shard in enumerate(shards) if base in shard]
        random_owners = [
            index for index, shard in enumerate(shards) if f"{base}_random" in shard
        ]
        assert owners == random_owners


def test_robodojo_targeted_selection_is_exact_and_canonical():
    protocol = load_protocol()

    selected = select_runnable_tasks(
        protocol,
        ["fasten_screws", "stack_bowls_random", "stack_bowls"],
    )

    assert selected == ["stack_bowls", "stack_bowls_random", "fasten_screws"]


def test_runtime_revision_manifest_supports_gitless_source_archive(
    tmp_path,
    monkeypatch,
):
    protocol = load_protocol()
    root = tmp_path / "RoboDojo"
    repositories = {
        "robodojo": root,
        "xpolicylab": root / "XPolicyLab",
        "isaaclab": root / "third_party" / "IsaacLab",
        "curobo": root / "third_party" / "curobo",
    }
    for repo_dir in repositories.values():
        repo_dir.mkdir(parents=True, exist_ok=True)
    commits = {name: protocol["sources"][name]["commit"] for name in repositories}
    (root / runtime.SOURCE_REVISIONS_MANIFEST).write_text(
        '{"schema_version": 1, "commits": ' + json.dumps(commits) + "}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        runtime,
        "_git_head",
        lambda _repo_dir: (_ for _ in ()).throw(RuntimeError("gitless")),
    )

    actual, sources = runtime._runtime_revisions(root, repositories)

    assert actual == commits
    assert set(sources.values()) == {runtime.SOURCE_REVISIONS_MANIFEST}


def test_runtime_overlay_is_reversible(tmp_path, monkeypatch):
    """The FastWAM source and simulator compatibility patches restore exactly."""
    protocol = load_protocol()
    robodojo_root = tmp_path / "RoboDojo"
    xpolicylab_root = robodojo_root / "XPolicyLab"
    isaaclab_root = robodojo_root / "third_party" / "IsaacLab"
    curobo_root = robodojo_root / "third_party" / "curobo"
    policy_dir = xpolicylab_root / "policy" / "FastWAM"
    nested_fastwam = policy_dir / "FastWAM"
    repo_root = tmp_path / "FastWAM"

    required_files = [
        robodojo_root / "scripts" / "robodojo.sh",
        robodojo_root / "scripts" / "eval_policy.sh",
        robodojo_root / "scripts" / "internal" / "summarize_result.py",
        robodojo_root / "src" / "eval_client" / "main.py",
        robodojo_root / "utils" / "load_file.py",
        robodojo_root / "task" / "RoboDojo" / "config" / "_task.yml",
        xpolicylab_root / "setup_policy_server.py",
        policy_dir / "model.py",
        isaaclab_root / "source" / "isaaclab" / "isaaclab" / "__init__.py",
        curobo_root / "curobo" / "__init__.py",
    ]
    for file_path in required_files:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("\n", encoding="utf-8")
    nested_fastwam.mkdir(parents=True)
    (nested_fastwam / "UPSTREAM").write_text("official\n", encoding="utf-8")
    deploy_file = policy_dir / "deploy.yml"
    deploy_file.write_text(
        "sim_cfg_name: sim_robotwin.yaml\nsim_overrides: null\n",
        encoding="utf-8",
    )
    eval_policy_file = robodojo_root / "scripts" / "eval_policy.sh"
    original_eval_policy = """#!/usr/bin/env bash
PROJECT_ROOT="/tmp/RoboDojo"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"
sim_cfg_name="$(python3 -c 'print(\"sim_config\")')"
protocol="$(python3 -c 'print(\"ws\")')"
render_interval="$(python3 -c 'print(1)')"
num_envs="$(python3 -c 'print(1)')"
"""
    eval_policy_file.write_text(original_eval_policy, encoding="utf-8")
    eval_client_file = robodojo_root / "src" / "eval_client" / "main.py"
    original_eval_client = """import argparse
from isaaclab.app import AppLauncher
"""
    eval_client_file.write_text(original_eval_client, encoding="utf-8")
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "configs" / "sim_robotwin.yaml").write_text(
        "defaults: []\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        runtime,
        "_git_head",
        lambda repo_dir: {
            "RoboDojo": protocol["sources"]["robodojo"]["commit"],
            "XPolicyLab": protocol["sources"]["xpolicylab"]["commit"],
            "IsaacLab": protocol["sources"]["isaaclab"]["commit"],
            "curobo": protocol["sources"]["curobo"]["commit"],
        }[repo_dir.name],
    )
    monkeypatch.setattr(
        runtime,
        "_official_runnable_tasks",
        lambda _root: runnable_tasks(protocol),
    )

    payload = runtime.prepare_runtime(robodojo_root, repo_root=repo_root, deploy_settings={"sim_overrides": '["benchmark=robodojo_finetune", "space=vjepa21"]'})
    assert nested_fastwam.is_symlink()
    assert nested_fastwam.resolve() == repo_root.resolve()
    assert "sim_cfg_name: sim_robotwin.yaml" in deploy_file.read_text(encoding="utf-8")
    assert 'sim_overrides: ["benchmark=robodojo_finetune", "space=vjepa21"]' in deploy_file.read_text(encoding="utf-8")
    patched_eval_policy = eval_policy_file.read_text(encoding="utf-8")
    assert patched_eval_policy.count('="$(CONDA_PREFIX= python3 -c ') == 4
    assert (
        'export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/third_party/curobo:'
        '${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"' in patched_eval_policy
    )
    assert (robodojo_root / "scripts" / "eval_policy.sh.upstream").read_text(
        encoding="utf-8"
    ) == original_eval_policy
    assert payload["eval_policy_sha256"] == runtime._sha256(eval_policy_file)
    assert eval_client_file.read_text(encoding="utf-8").startswith(
        "import argparse\nimport utils as _robodojo_local_utils\n\n"
    )
    assert payload["eval_client_sha256"] == runtime._sha256(eval_client_file)
    assert (robodojo_root / "utils" / "__init__.py").read_text(
        encoding="utf-8"
    ) == runtime.ROBODOJO_UTILS_INIT
    assert payload["utils_init_created"] is True

    runtime.prepare_runtime(robodojo_root, repo_root=repo_root, deploy_settings={"sim_overrides": '["benchmark=robodojo_finetune", "space=vjepa21"]'})
    assert eval_policy_file.read_text(encoding="utf-8") == patched_eval_policy

    runtime.restore_runtime(robodojo_root, repo_root=repo_root)
    assert nested_fastwam.is_dir()
    assert not nested_fastwam.is_symlink()
    assert (nested_fastwam / "UPSTREAM").read_text(encoding="utf-8") == "official\n"
    assert deploy_file.read_text(encoding="utf-8").startswith(
        "sim_cfg_name: sim_robotwin.yaml"
    )
    assert eval_policy_file.read_text(encoding="utf-8") == original_eval_policy
    assert eval_client_file.read_text(encoding="utf-8") == original_eval_client
    assert not (robodojo_root / "scripts" / "eval_policy.sh.upstream").exists()
    assert not (robodojo_root / "src" / "eval_client" / "main.py.upstream").exists()
    assert not (robodojo_root / "utils" / "__init__.py").exists()


def test_runtime_restore_recovers_identical_tar_overlay_collision(
    tmp_path,
    monkeypatch,
):
    """A persistent stage can recover when tar replaces the active symlink."""
    protocol = load_protocol()
    robodojo_root = tmp_path / "RoboDojo"
    xpolicylab_root = robodojo_root / "XPolicyLab"
    policy_dir = xpolicylab_root / "policy" / "FastWAM"
    nested_fastwam = policy_dir / "FastWAM"
    repo_root = tmp_path / "FastWAM"

    required_files = [
        robodojo_root / "scripts" / "robodojo.sh",
        robodojo_root / "scripts" / "eval_policy.sh",
        robodojo_root / "scripts" / "internal" / "summarize_result.py",
        robodojo_root / "src" / "eval_client" / "main.py",
        robodojo_root / "utils" / "load_file.py",
        robodojo_root / "task" / "RoboDojo" / "config" / "_task.yml",
        xpolicylab_root / "setup_policy_server.py",
        policy_dir / "model.py",
        robodojo_root
        / "third_party"
        / "IsaacLab"
        / "source"
        / "isaaclab"
        / "isaaclab"
        / "__init__.py",
        robodojo_root / "third_party" / "curobo" / "curobo" / "__init__.py",
    ]
    for file_path in required_files:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("\n", encoding="utf-8")
    nested_fastwam.mkdir(parents=True)
    (nested_fastwam / "UPSTREAM").write_text("official\n", encoding="utf-8")
    deploy_file = policy_dir / "deploy.yml"
    deploy_file.write_text(
        "sim_cfg_name: sim_robotwin.yaml\nsim_overrides: null\n",
        encoding="utf-8",
    )
    eval_policy_file = robodojo_root / "scripts" / "eval_policy.sh"
    eval_policy_file.write_text(
        """#!/usr/bin/env bash
PROJECT_ROOT="/tmp/RoboDojo"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"
a="$(python3 -c 'print(1)')"
b="$(python3 -c 'print(2)')"
c="$(python3 -c 'print(3)')"
d="$(python3 -c 'print(4)')"
""",
        encoding="utf-8",
    )
    eval_client_file = robodojo_root / "src" / "eval_client" / "main.py"
    original_eval_client = """import argparse
from isaaclab.app import AppLauncher
"""
    eval_client_file.write_text(original_eval_client, encoding="utf-8")
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "configs" / "sim_robotwin.yaml").write_text(
        "defaults: []\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        runtime,
        "_git_head",
        lambda repo_dir: {
            "RoboDojo": protocol["sources"]["robodojo"]["commit"],
            "XPolicyLab": protocol["sources"]["xpolicylab"]["commit"],
            "IsaacLab": protocol["sources"]["isaaclab"]["commit"],
            "curobo": protocol["sources"]["curobo"]["commit"],
        }[repo_dir.name],
    )
    monkeypatch.setattr(
        runtime,
        "_official_runnable_tasks",
        lambda _root: runnable_tasks(protocol),
    )

    runtime.prepare_runtime(robodojo_root, repo_root=repo_root, deploy_settings={"sim_overrides": '["benchmark=robodojo_finetune", "space=vjepa21"]'})
    upstream_backup = policy_dir / "FastWAM.upstream"
    nested_fastwam.unlink()
    shutil.copytree(upstream_backup, nested_fastwam, symlinks=True)

    runtime.restore_runtime(robodojo_root, repo_root=repo_root)

    assert nested_fastwam.is_dir()
    assert not nested_fastwam.is_symlink()
    assert (nested_fastwam / "UPSTREAM").read_text(encoding="utf-8") == "official\n"
    assert not upstream_backup.exists()
    assert not (robodojo_root / runtime.RUNTIME_MANIFEST).exists()
    assert not (robodojo_root / "utils" / "__init__.py").exists()
    assert eval_client_file.read_text(encoding="utf-8") == original_eval_client


def _stub_runtime(tmp_path, monkeypatch, protocol):
    """A RoboDojo tree with the files and patch anchors the overlay needs, at the protocol's commits."""
    robodojo_root = tmp_path / "RoboDojo"
    xpolicylab_root = robodojo_root / "XPolicyLab"
    policy_dir = xpolicylab_root / "policy" / "FastWAM"
    repo_root = tmp_path / "VR4WAM"
    for file_path in [
        robodojo_root / "scripts" / "robodojo.sh",
        robodojo_root / "scripts" / "internal" / "summarize_result.py",
        robodojo_root / "utils" / "load_file.py",
        robodojo_root / "task" / "RoboDojo" / "config" / "_task.yml",
        xpolicylab_root / "setup_policy_server.py",
        robodojo_root / "third_party" / "IsaacLab" / "source" / "isaaclab" / "isaaclab" / "__init__.py",
        robodojo_root / "third_party" / "curobo" / "curobo" / "__init__.py",
    ]:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("\n", encoding="utf-8")
    (policy_dir / "FastWAM").mkdir(parents=True)
    (policy_dir / "model.py").write_text("UPSTREAM MODEL\n", encoding="utf-8")
    (policy_dir / "deploy.py").write_text("UPSTREAM DEPLOY\n", encoding="utf-8")
    (policy_dir / "deploy.yml").write_text("sim_cfg_name: upstream.yaml\n", encoding="utf-8")
    (robodojo_root / "scripts" / "eval_policy.sh").write_text(
        """#!/usr/bin/env bash
PROJECT_ROOT="/tmp/RoboDojo"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"
sim_cfg_name="$(python3 -c 'print(\"sim_config\")')"
protocol="$(python3 -c 'print(\"ws\")')"
render_interval="$(python3 -c 'print(1)')"
num_envs="$(python3 -c 'print(1)')"
""",
        encoding="utf-8",
    )
    (robodojo_root / "src" / "eval_client").mkdir(parents=True)
    (robodojo_root / "src" / "eval_client" / "main.py").write_text(
        "import argparse\nfrom isaaclab.app import AppLauncher\n", encoding="utf-8"
    )
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "configs" / "sim_robotwin.yaml").write_text("defaults: []\n", encoding="utf-8")
    monkeypatch.setattr(
        runtime,
        "_git_head",
        lambda repo_dir: {
            "RoboDojo": protocol["sources"]["robodojo"]["commit"],
            "XPolicyLab": protocol["sources"]["xpolicylab"]["commit"],
            "IsaacLab": protocol["sources"]["isaaclab"]["commit"],
            "curobo": protocol["sources"]["curobo"]["commit"],
        }[repo_dir.name],
    )
    monkeypatch.setattr(runtime, "_official_runnable_tasks", lambda _root: runnable_tasks(protocol))
    return robodojo_root, policy_dir, repo_root


def test_runtime_installs_and_restores_the_three_policy_files(tmp_path, monkeypatch):
    """``--policy-file`` puts this repository's wrapper, deploy file and episode loop into the policy slot; each
    upstream file is kept as ``<name>.upstream`` and comes back with ``--restore``."""
    robodojo_root, policy_dir, repo_root = _stub_runtime(tmp_path, monkeypatch, load_protocol())
    policy_files = {
        "model.py": str(POLICY_SOURCES / "model.py"),
        "deploy.yml": str(POLICY_SOURCES / "deploy_ee.yml"),
        "deploy.py": str(POLICY_SOURCES / "deploy.py"),
    }
    overrides = '["benchmark=robodojo_finetune", "space=vjepa21"]'

    payload = runtime.prepare_runtime(
        robodojo_root, repo_root=repo_root, deploy_settings={"sim_overrides": overrides}, policy_files=policy_files
    )

    for name in ("model.py", "deploy.py"):
        assert (policy_dir / name).read_text(encoding="utf-8") == (POLICY_SOURCES / name).read_text(encoding="utf-8")
        assert payload["policy_files"][name]["sha256"] == runtime._sha256(POLICY_SOURCES / name)
        assert payload["policy_files"][name]["created"] is False
    assert (policy_dir / "model.py.upstream").read_text(encoding="utf-8") == "UPSTREAM MODEL\n"
    assert (policy_dir / "deploy.py.upstream").read_text(encoding="utf-8") == "UPSTREAM DEPLOY\n"
    deploy_text = (policy_dir / "deploy.yml").read_text(encoding="utf-8")
    assert "sim_cfg_name: sim_robotwin.yaml" in deploy_text
    assert f"sim_overrides: {overrides}" in deploy_text
    assert "image_preprocess_mode: train_equivalent" in deploy_text
    assert (policy_dir / "deploy.yml.upstream").read_text(encoding="utf-8") == "sim_cfg_name: upstream.yaml\n"

    runtime.restore_runtime(robodojo_root, repo_root=repo_root)

    assert (policy_dir / "model.py").read_text(encoding="utf-8") == "UPSTREAM MODEL\n"
    assert (policy_dir / "deploy.py").read_text(encoding="utf-8") == "UPSTREAM DEPLOY\n"
    assert (policy_dir / "deploy.yml").read_text(encoding="utf-8") == "sim_cfg_name: upstream.yaml\n"
    assert not list(policy_dir.glob("*.upstream"))


def test_manager_asks_for_deploy_py_before_an_end_effector_run(tmp_path, monkeypatch):
    """On RoboDojo Verified an end-effector run without this repository's ``deploy.py`` fails at the first policy
    query, after the simulator has started. The manager says so before anything runs."""
    manager = importlib.import_module("robodojo.run_robodojo_manager")
    monkeypatch.delenv(protocol_module.PROTOCOL_ENV, raising=False)
    base = [
        "run_robodojo_manager.py", "--dry-run",
        "--robodojo-root", str(tmp_path / "RoboDojo"), "--checkpoint-dir", str(tmp_path / "run"),
        "--policy-file", f"model.py={POLICY_SOURCES / 'model.py'}",
        "--policy-file", f"deploy.yml={POLICY_SOURCES / 'deploy_ee.yml'}",
    ]  # fmt: skip

    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(ValueError, match=r"RoboDojo 87c83151 with `ee` actions needs --policy-file for deploy\.py"):
        manager.main()

    # With the file, with joint actions, or on the earlier pin, the manager goes on to check the RoboDojo checkout.
    for extra in (
        ["--policy-file", f"deploy.py={POLICY_SOURCES / 'deploy.py'}"],
        ["--action-type", "joint"],
        ["--protocol", "f57e163"],
    ):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(FileNotFoundError, match="RoboDojo runtime is incomplete"):
            manager.main()


def test_manager_dry_run_lists_the_policy_files_and_the_official_commands(tmp_path, monkeypatch, capsys):
    """A dry run on RoboDojo Verified: pins and inventory checked, the three policy files resolved, one official
    command per seed printed, and the RoboDojo checkout left as it was."""
    manager = importlib.import_module("robodojo.run_robodojo_manager")
    monkeypatch.delenv(protocol_module.PROTOCOL_ENV, raising=False)
    protocol = load_protocol()
    robodojo_root, policy_dir, repo_root = _stub_runtime(tmp_path, monkeypatch, protocol)
    (policy_dir / "setup_eval_policy_server.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    run_dir = tmp_path / "robodojo_finetune_vjepa21"
    (run_dir / "checkpoints" / "weights").mkdir(parents=True)
    (run_dir / "checkpoints" / "weights" / "step_015000.pt").write_bytes(b"weights")
    (run_dir / "dataset_stats.json").write_text("{}", encoding="utf-8")
    before = {path: path.read_bytes() for path in robodojo_root.rglob("*") if path.is_file()}
    monkeypatch.setattr(sys, "argv", [
        "run_robodojo_manager.py", "--dry-run", "--robodojo-root", str(robodojo_root), "--repo-root", str(repo_root),
        "--checkpoint-dir", str(run_dir), "--gpu-ids", "0,1",
        "--policy-file", f"model.py={POLICY_SOURCES / 'model.py'}",
        "--policy-file", f"deploy.yml={POLICY_SOURCES / 'deploy_ee.yml'}",
        "--policy-file", f"deploy.py={POLICY_SOURCES / 'deploy.py'}",
        "--deploy-set", 'sim_overrides=["benchmark=robodojo_finetune", "space=vjepa21"]',
    ])  # fmt: skip

    manager.main()

    out = capsys.readouterr().out
    manifest = json.loads(out[: out.index("\n+ ")])
    assert manifest["runtime"]["protocol"] == "protocol.json"
    assert manifest["runtime"]["commits"]["robodojo"] == "87c83151bcd040c9d22dfeb81873321b60e4f477"
    assert sorted(manifest["runtime"]["policy_files"]) == ["deploy.py", "deploy.yml", "model.py"]
    assert manifest["action_type"] == "ee" and manifest["checkpoint_label"] == "robodojo_finetune_vjepa21"
    assert len(manifest["tasks"]) == 54 and manifest["seeds"] == [0, 1, 2]
    commands = [line for line in out.splitlines() if line.startswith("+ ")]
    assert len(commands) == 3 and all(" --dry-run" in command for command in commands)
    assert {path: path.read_bytes() for path in robodojo_root.rglob("*") if path.is_file()} == before


EE_STEP = {
    "left_ee_pose": [0.0] * 7,
    "left_ee_joint_state": [0.0],
    "right_ee_pose": [0.0] * 7,
    "right_ee_joint_state": [0.0],
}


def _stub_action_check(monkeypatch):
    """``XPolicyLab.utils.action_chunks`` reduced to how e17e8b09 picks the action type: the environment's
    ``action_type``, else ``deploy_cfg["action_type"]``, else joint. Returns the list of (action type, environment)
    the check was called with."""
    seen = []

    def validate_action_chunk(actions, env=None):
        cfg = getattr(env, "deploy_cfg", {}) or {}
        action_type = getattr(env, "action_type", None) or cfg.get("action_type") or "joint"
        seen.append((action_type, env))
        if action_type == "joint" and any("left_arm_joint_state" not in step for step in actions):
            raise KeyError("Missing action keys: ['left_arm_joint_state', 'right_arm_joint_state']")

    def validate_action_batch(chunks, num_envs, env=None):
        assert len(chunks) == num_envs
        for chunk in chunks:
            validate_action_chunk(chunk, env)
        return min(len(chunk) for chunk in chunks)

    module = types.ModuleType("XPolicyLab.utils.action_chunks")
    module.validate_action_chunk = validate_action_chunk
    module.validate_action_batch = validate_action_batch
    for name in ("XPolicyLab", "XPolicyLab.utils"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils.action_chunks", module)
    return seen


def _load_deploy(path=POLICY_SOURCES / "deploy.py"):
    spec = importlib.util.spec_from_file_location("vr4wam_robodojo_deploy_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Env:
    """What RoboDojo 87c83151 gives the episode loop: no ``action_type``, none in ``deploy_cfg``."""

    def __init__(self, additional_info="", episode_steps=3):
        self.deploy_cfg = {"policy_name": "FastWAM", "port": 17157}
        self.additional_info = additional_info
        self.robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
        self.steps = 0
        self.episode_steps = episode_steps

    def is_episode_end(self):
        return self.steps >= self.episode_steps

    def get_obs(self):
        return {}

    def take_action(self, action):
        self.steps += 1

    def get_running_env_idx_list(self):
        return [] if self.is_episode_end() else [0, 1]

    def get_obs_batch(self, env_idx_list):
        return [{} for _ in env_idx_list]

    def take_action_batch(self, actions, env_idx_list):
        assert len(actions) == len(env_idx_list)
        self.steps += 1


class _Client:
    def call(self, *, func_name, **kwargs):
        if func_name == "get_action":
            return [dict(EE_STEP), dict(EE_STEP)]
        if func_name == "get_action_batch":
            return [[dict(EE_STEP), dict(EE_STEP)] for _ in kwargs["obs"]]
        return None


def test_deploy_passes_the_action_type_of_the_run_to_the_action_check(monkeypatch):
    """RoboDojo 87c83151 does not tell XPolicyLab's action check that the run uses end-effector actions, and the
    check then refuses the chunk as an incomplete joint action. ``deploy.py`` reads the type from the run's
    ``additional_info`` and hands the check a view of the environment that names it."""
    seen = _stub_action_check(monkeypatch)
    deploy = _load_deploy()
    env = _Env("ckpt_name=model-step_015000,action_type=ee")

    deploy.eval_one_episode(env, _Client())

    assert env.steps == 3  # one chunk of two actions, then the episode ends inside the second chunk
    assert [action_type for action_type, _ in seen] == ["ee", "ee"]
    view = seen[0][1]
    assert view is not env and view.robot_action_dim_info is env.robot_action_dim_info
    assert not hasattr(env, "action_type") and "action_type" not in env.deploy_cfg

    batch_env = _Env("ckpt_name=model-step_015000,action_type=ee")
    del seen[:]
    deploy.eval_one_episode_batch(batch_env, _Client())
    assert batch_env.steps == 3
    assert {action_type for action_type, _ in seen} == {"ee"}


def test_deploy_keeps_the_action_check_as_it_is(monkeypatch, tmp_path):
    """Nothing is skipped: a run without a known action type is checked as upstream checks it, an environment that
    names its type is passed on unchanged, and the ``deploy.yml`` next to the file is the second source."""
    seen = _stub_action_check(monkeypatch)
    deploy = _load_deploy()

    env = _Env("ckpt_name=model-step_015000")
    with pytest.raises(KeyError, match="left_arm_joint_state"):
        deploy.eval_one_episode(env, _Client())
    assert seen[-1] == ("joint", env) and env.steps == 0

    joint_env = _Env("ckpt_name=model-step_015000,action_type=joint")
    with pytest.raises(KeyError, match="left_arm_joint_state"):
        deploy.eval_one_episode(joint_env, _Client())

    named = _Env("ckpt_name=model-step_015000")
    named.deploy_cfg["action_type"] = "ee"
    deploy.eval_one_episode(named, _Client())
    assert seen[-1] == ("ee", named)

    lines = (("action_type: ee", "ee"), ("action_type: 'ee'  # set by the launch", "ee"), ("action_type: null", None))
    for index, (line, expected) in enumerate(lines):
        slot = tmp_path / f"slot{index}"
        slot.mkdir()
        shutil.copy2(POLICY_SOURCES / "deploy.py", slot / "deploy.py")
        (slot / "deploy.yml").write_text(f"policy_name: FastWAM\n{line}\n", encoding="utf-8")
        installed = _load_deploy(slot / "deploy.py")
        env = _Env("")
        if expected is None:
            with pytest.raises(KeyError, match="left_arm_joint_state"):
                installed.eval_one_episode(env, _Client())
        else:
            installed.eval_one_episode(env, _Client())
            assert seen[-1][0] == expected and env.steps == 3


def test_deploy_belongs_to_the_xpolicylab_with_the_action_check(monkeypatch):
    """Earlier XPolicyLab versions have no ``utils/action_chunks.py`` and keep their own ``deploy.py``."""
    monkeypatch.setitem(sys.modules, "XPolicyLab", None)
    with pytest.raises(ImportError, match="XPolicyLab e17e8b09"):
        _load_deploy()
