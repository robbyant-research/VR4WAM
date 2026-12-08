# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import hashlib
import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import vr4wam
from vr4wam import hub
from vr4wam.checkpoint_io import save_checkpoint_safetensors


def _make_mock_hf_cache(tmp_path: Path) -> tuple[Path, Path]:
    """Build a realistic Hugging Face Hub cache with snapshots/<rev>/... symlinks -> blobs/<sha256>."""
    cache_repo = tmp_path / "models--Robbyant-Research--VR4WAM"
    blobs = cache_repo / "blobs"
    snapshot = cache_repo / "snapshots" / "0123456789abcdef0123456789abcdef01234567"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)

    def _put_blob(rel: str, data: bytes) -> Path:
        sha = hashlib.sha256(data).hexdigest()
        blob = blobs / sha
        blob.write_bytes(data)
        dst = snapshot / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(blob)
        return dst

    pca_tmp = tmp_path / "_pca.safetensors"
    save_checkpoint_safetensors(
        {
            "format_version": 1,
            "kind": "centered_pca",
            "input_dim": 4,
            "output_dim": 2,
            "mean": torch.zeros(4),
            "components": torch.eye(2, 4),
            "metadata": {"profile": "agibot_vjepa21", "projection_kind": "pca"},
        },
        pca_tmp,
    )
    _put_blob("interfaces/vjepa21/pca/encoder.safetensors", pca_tmp.read_bytes())

    w_tmp = tmp_path / "_weights.safetensors"
    save_checkpoint_safetensors({"mot": {"w": torch.ones(2, 2)}, "step": 21700}, w_tmp)
    w_bytes = w_tmp.read_bytes()

    spaces = {
        "wan_vae": (["space=wan_vae"], False),
        "vjepa21": (["space=vjepa21"], True),
        "vjepa21_wan_vae_ff": (["space=vjepa21", "space2=wan_vae", "coupling=feature_forcing"], True),
    }
    benchmarks = [
        ("pretrain", "benchmark=pretrain", 500000, False),
        ("libero", "benchmark=libero_finetune", 21700, True),
        ("robotwin", "benchmark=robotwin_finetune", 30000, True),
        ("robocasa", "benchmark=robocasa_finetune", 30000, True),
        ("robodojo", "benchmark=robodojo_finetune", 15000, True),
    ]
    models = {}
    for b_dir, b_ov, step, has_stats in benchmarks:
        for m_dir, (s_ovs, needs_pca) in spaces.items():
            name = f"{b_dir}/{m_dir}"
            w_rel = f"{name}/model.safetensors"
            _put_blob(w_rel, w_bytes)
            files = [w_rel]
            stats_rel = None
            if has_stats:
                stats_rel = f"{name}/dataset_stats.json"
                _put_blob(stats_rel, b'{"num_episodes": 10}\n')
                files.append(stats_rel)
            if needs_pca:
                files.append("interfaces/vjepa21/pca/encoder.safetensors")
            models[name] = {
                "files": files,
                "weights": w_rel,
                "dataset_stats": stats_rel,
                "overrides": [b_ov, *s_ovs],
                "step": step,
            }

    index = {"vr4wam_index_version": 1, "model_type": "vr4wam", "models": models}
    _put_blob("config.json", (json.dumps(index, indent=2) + "\n").encode("utf-8"))
    return snapshot, blobs


@pytest.fixture()
def mock_hf_hub(tmp_path, monkeypatch):
    import huggingface_hub

    hub._download_model.cache_clear()
    snapshot, _ = _make_mock_hf_cache(tmp_path)
    calls: list[tuple[str, str, str | None]] = []

    def fake_download(repo_id: str, filename: str, revision: str | None = None, **kwargs):
        assert repo_id == "Robbyant-Research/VR4WAM"
        calls.append((repo_id, filename, revision))
        target = snapshot / filename
        assert target.exists(), f"missing {filename} in mock snapshot"
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    yield snapshot, calls
    hub._download_model.cache_clear()


def test_parse_hub_name_handles_double_and_pathlib_collapsed_slashes():
    assert hub.is_hub_name("hf://Robbyant-Research/VR4WAM/libero/wan_vae")
    assert hub.is_hub_name(Path("hf://Robbyant-Research/VR4WAM/libero/wan_vae"))
    assert not hub.is_hub_name("runs/libero/step_021700.pt")
    assert hub.parse_hub_name(Path("hf://Robbyant-Research/VR4WAM/libero/vjepa21_wan_vae_ff")) == (
        "Robbyant-Research/VR4WAM",
        "libero/vjepa21_wan_vae_ff",
    )
    with pytest.raises(ValueError, match="not a released model name"):
        hub.parse_hub_name("hf://Robbyant-Research/VR4WAM")


def test_download_and_resolvers_preserve_hf_snapshot_symlinks(mock_hf_hub):
    snapshot, calls = mock_hf_hub
    uri = "hf://Robbyant-Research/VR4WAM/libero/vjepa21_wan_vae_ff"
    m = hub.download_model(uri)
    assert m.root == snapshot
    assert m.weights == snapshot / "libero/vjepa21_wan_vae_ff/model.safetensors"
    assert m.weights.is_symlink()  # symlink to blobs/<sha>, as in real HF Hub caches
    assert m.dataset_stats == snapshot / "libero/vjepa21_wan_vae_ff/dataset_stats.json"
    assert calls[0][1] == "config.json"
    # Every model download pins subsequent files to the snapshot's commit hash.
    assert all(rev == snapshot.name for _, fname, rev in calls[1:] if fname != "config.json")

    assert hub.resolve_checkpoint(uri) == str(m.weights)
    assert hub.resolve_checkpoint_dir(uri) == str(snapshot / "libero/vjepa21_wan_vae_ff")
    assert hub.resolve_dataset_stats(None, uri) == str(m.dataset_stats)
    with pytest.raises(ValueError, match="no dataset_stats.json"):
        hub.resolve_dataset_stats(None, "hf://Robbyant-Research/VR4WAM/pretrain/wan_vae")


def test_hub_interface_dir_works_on_symlinked_hf_cache_and_ignores_training_runs(mock_hf_hub, tmp_path):
    snapshot, _ = mock_hf_hub
    uri = "hf://Robbyant-Research/VR4WAM/robotwin/vjepa21_wan_vae_ff"
    ckpt_str = hub.resolve_checkpoint(uri)

    # Works both on hf:// URI and on the resolved symlink inside snapshots/<rev>/...
    expected_iface = str(snapshot / "interfaces")
    assert hub.hub_interface_dir(uri) == expected_iface
    assert hub.hub_interface_dir(ckpt_str) == expected_iface

    cfg = OmegaConf.create({"benchmark": {"interface_dir": str(tmp_path / "missing_pretrain_dir")}})
    assert hub.use_hub_interfaces(cfg, ckpt_str) == expected_iface
    assert cfg.benchmark.interface_dir == expected_iface

    # Normal training run directory without interfaces/ is untouched.
    train_ckpt = tmp_path / "runs" / "robotwin" / "20261208" / "checkpoints" / "weights" / "step_030000.pt"
    train_ckpt.parent.mkdir(parents=True)
    train_ckpt.write_bytes(b"x")
    assert hub.hub_interface_dir(train_ckpt) is None


def test_robotwin_and_robodojo_checkpoint_helpers_handle_released_safetensors(mock_hf_hub):
    from benchmarks.robodojo.run_robodojo_manager import _resolve_checkpoint_dir, _resolve_checkpoint_label
    from benchmarks.robotwin.eval_robotwin_single import _resolve_ckpt_tag, _resolve_dataset_stats_path, _resolve_path

    snapshot, _ = mock_hf_hub
    rt_ckpt = _resolve_path(
        hub.resolve_checkpoint("hf://Robbyant-Research/VR4WAM/robotwin/vjepa21_wan_vae_ff"),
        base=Path.cwd(),
    )
    # _resolve_path must not dereference the HF snapshot symlink to blobs/<sha256>.
    assert rt_ckpt.parent.name == "vjepa21_wan_vae_ff"
    assert _resolve_ckpt_tag(rt_ckpt) == "vjepa21_wan_vae_ff_model"
    cfg = OmegaConf.create({"EVALUATION": {"dataset_stats_path": None}})
    stats = _resolve_dataset_stats_path(cfg, rt_ckpt)
    assert stats.read_text().strip() == '{"num_episodes": 10}'

    rd_dir, rd_ckpt, rd_stats, rd_id = _resolve_checkpoint_dir(
        "hf://Robbyant-Research/VR4WAM/robodojo/vjepa21_wan_vae_ff"
    )
    assert rd_dir == snapshot / "robodojo/vjepa21_wan_vae_ff"
    assert rd_ckpt == snapshot / "robodojo/vjepa21_wan_vae_ff/model.safetensors"
    assert rd_stats == snapshot / "robodojo/vjepa21_wan_vae_ff/dataset_stats.json"
    assert _resolve_checkpoint_label(rd_dir, None) == "vjepa21_wan_vae_ff"
    assert rd_id["checkpoint_bytes"] > 0


def test_from_pretrained_composes_all_15_models_with_skip_pretrain_and_hub_interfaces(mock_hf_hub, monkeypatch):
    import hydra.utils

    snapshot, _ = mock_hf_hub
    captured = []

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.loaded_from = None

        def load_checkpoint(self, path: str):
            self.loaded_from = path

    def fake_instantiate(model_cfg, **kwargs):
        captured.append((OmegaConf.to_container(model_cfg, resolve=True), kwargs))
        return DummyModel()

    monkeypatch.setattr(hydra.utils, "instantiate", fake_instantiate)

    assert vr4wam.VR4WAM.from_pretrained is not None
    index, _ = hub.read_index("Robbyant-Research/VR4WAM")
    assert len(index["models"]) == 15

    for model_name in ("pretrain/vjepa21_wan_vae_ff", "libero/vjepa21", "robodojo/wan_vae"):
        captured.clear()
        m = vr4wam.from_pretrained("Robbyant-Research/VR4WAM", model_name, device="cpu", load_text_encoder=True)
        assert isinstance(m, DummyModel)
        assert m.loaded_from == str(snapshot / model_name / "model.safetensors")
        assert m.pretrained.name == model_name
        assert m.pretrained_config.benchmark.interface_dir == str(snapshot / "interfaces")
        resolved_model_cfg, kwargs = captured[0]
        assert resolved_model_cfg["skip_dit_load_from_pretrain"] is True
        assert resolved_model_cfg["action_dit_pretrained_path"] is None
        assert resolved_model_cfg["load_text_encoder"] is True
        assert kwargs["device"] == "cpu"
