# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Every benchmark x space x coupling composition resolves to a complete config."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BENCHMARKS = sorted(p.stem for p in (CONFIGS / "benchmark").glob("*.yaml"))
SPACES = sorted(p.stem for p in (CONFIGS / "space").glob("*.yaml"))
COUPLINGS = sorted(p.stem for p in (CONFIGS / "coupling").glob("*.yaml") if p.stem != "none")
INTERFACES = {"wan_vae": ["native", "pca"], "flux2_ae": ["native", "pca"]}


def _compose(overrides):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name="train", overrides=list(overrides))
    return OmegaConf.to_container(cfg, resolve=True)


def _benchmark_args(benchmark):
    return [f"benchmark={benchmark}"] + (["finetune_checkpoint=pretrained.pt"] if benchmark.endswith("_finetune") else [])


@pytest.mark.parametrize("space", SPACES)
@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_single_space_composes_on_every_benchmark(benchmark, space):
    """One space: the world Transformer predicts that space's state (Wan VAE natively, any encoder via its interface)."""
    cfg = _compose([*_benchmark_args(benchmark), f"space={space}"])
    assert cfg["model"]["variant"] in {"predictive_prefill", "future_state"}
    assert cfg["model"]["_target_"]
    assert cfg["data"]["train"]["_target_"]


@pytest.mark.parametrize("space", SPACES)
def test_every_interface_of_every_space_composes(space):
    """pca / raw / svae for encoder spaces, native / pca for the two reconstruction spaces."""
    for interface in INTERFACES.get(space, ["pca", "raw", "svae"]):
        cfg = _compose(["benchmark=robotwin", f"space={space}", f"space.interface={interface}"])
        if cfg["model"]["variant"] == "future_state":
            projection = cfg["model"]["variant_config"]["state_projection_config"]
            assert projection["output_dim"] == cfg["model"]["variant_config"]["shared_adapter_config"]["state_dim"]


@pytest.mark.parametrize("space", [s for s in SPACES if s not in INTERFACES])
@pytest.mark.parametrize("benchmark", ["libero", "agibot", "robotwin", "robocasa"])
def test_raw_interface_reads_its_normalization_where_the_camera_layout_needs_it(benchmark, space):
    """LIBERO: the frozen feature reader normalizes each camera; three cameras: the model normalizes the canvas."""
    cfg = _compose([f"benchmark={benchmark}", f"space={space}", "space.interface=raw"])
    variant = cfg["model"]["variant_config"]
    path = f"{cfg['benchmark']['interface_dir']}/{space}/raw/normalization.pt"
    teacher = variant["state_teacher_config"]
    if benchmark == "libero":
        assert teacher["name"] == "single_space_repa" and teacher["projection_mode"] == "raw"
        assert teacher["raw_normalization_artifact"] == path
        assert variant["state_profile_name"] is None and variant["raw_state_normalization_config"] is None
    else:
        assert variant["state_profile_name"].startswith("agibot_")
        assert variant["raw_state_normalization_config"] == {"artifact_path": path}
        assert "raw_normalization_artifact" not in teacher
    assert variant["state_projection_config"]["mode"] == "identity"


def _pair_args(space, space2):
    args = [f"space={space}", f"space2={space2}"]
    args += ["space.interface=pca"] if space == "flux2_ae" else []
    args += ["space2.interface=pca"] if space2 == "flux2_ae" else []
    return args


@pytest.mark.parametrize("coupling", COUPLINGS)
@pytest.mark.parametrize("space", SPACES)
def test_every_pair_composes_with_every_coupling(space, coupling):
    """Any two different spaces combine with any coupling (FLUX.2 AE joins through its 32-D PCA interface)."""
    for space2 in SPACES:
        if space2 == space:
            continue
        cfg = _compose(["benchmark=robotwin", *_pair_args(space, space2), f"coupling={coupling}"])
        spaces = cfg["model"]["variant_config"]["spaces"]
        assert len(spaces) == 2 and spaces[0]["name"] != spaces[1]["name"]


@pytest.mark.parametrize("coupling", COUPLINGS)
def test_same_space_control_composes(coupling):
    """A space paired with its own alias (the paper's same-space control)."""
    cfg = _compose(["benchmark=robotwin", "space=vjepa21", "space2=vjepa21_self", f"coupling={coupling}"])
    names = [s["name"] for s in cfg["model"]["variant_config"]["spaces"]]
    assert names == ["agibot_vjepa21", "agibot_vjepa21_self"]


def test_finetune_benchmarks_select_the_finetune_init():
    cfg = _compose(["benchmark=robotwin_finetune", "space=vjepa21", "finetune_checkpoint=pretrained.pt"])
    assert cfg["init"]["name"] == "finetune" and cfg["model"]["skip_dit_load_from_pretrain"] is True


@pytest.mark.parametrize("benchmark", ["libero_finetune", "robocasa_finetune", "robotwin_finetune", "robodojo_finetune"])
def test_simulation_finetunes_jitter_the_training_clips(benchmark):
    """Fine-tuning on the simulation benchmarks uses color jitter (0.2 each); training from scratch does not."""
    cfg = _compose([*_benchmark_args(benchmark), "space=wan_vae"])
    assert cfg["data"]["train"]["color_jitter"] == {"brightness": 0.2, "contrast": 0.2, "enabled": True,
                                                    "saturation": 0.2}
    scratch = _compose([f"benchmark={benchmark.removesuffix('_finetune')}", "space=wan_vae"]) \
        if benchmark != "robodojo_finetune" else None
    assert scratch is None or not scratch["data"]["train"].get("color_jitter")


def test_finetune_benchmark_without_checkpoint_fails_before_building_the_model(tmp_path):
    """A *_finetune benchmark skips the Wan2.2 weights, so a missing finetune_checkpoint must stop the run."""
    from vr4wam.runtime import run_training

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["benchmark=robotwin_finetune", "space=vjepa21",
                                                      f"output_dir={tmp_path}"])
    assert cfg.finetune_checkpoint is None
    with pytest.raises(ValueError, match="finetune_checkpoint"):
        run_training(cfg)
