# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import json

import pytest
import torch

from vr4wam.checkpoint_io import (
    compare_checkpoint_payloads,
    load_checkpoint_payload,
    resolve_artifact_path,
    save_checkpoint_safetensors,
)
from scripts.model.convert_to_safetensors import main as convert_main


def _model_payload():
    shared = torch.randn(4, 3)
    return {
        "mot": {
            "mixtures.video.blocks.0.weight": torch.randn(8, 4).to(torch.bfloat16),
            "mixtures.video.tied": shared,
            "mixtures.action.tied": shared,
            "mixtures.video.flag": torch.tensor(True),
            "mixtures.video.index": torch.tensor(3, dtype=torch.int64),
        },
        "step": 500000,
        "torch_dtype": "torch.bfloat16",
        "model_variant": "composition",
        "proprio_encoder": {"weight": torch.randn(2, 5), "bias": torch.randn(2)},
        "composition": {"method": "dino_forcing", "spaces": [{"name": "wan_vae", "dim": 48}], "slot_norm": None},
        "finetune_source": {"checkpoint": "pretrain.pt", "step": 500000, "reset_modules": ["proprio_encoder"]},
    }


def _pca_payload():
    return {
        "format_version": 1,
        "kind": "centered_pca",
        "mean": torch.randn(6),
        "components": torch.randn(2, 6),
        "output_calibration": {"source_mean": torch.randn(2), "target_std": torch.rand(2)},
        "metadata": {"profile": "agibot_vjepa21", "projection_kind": "pca"},
    }


@pytest.mark.parametrize("make_payload", [_model_payload, _pca_payload])
def test_safetensors_round_trip_returns_the_same_dictionary(tmp_path, make_payload):
    """Entries, order, tensors (dtype, shape, values) and plain values survive the safetensors file."""
    payload = make_payload()
    path = tmp_path / "model.safetensors"
    save_checkpoint_safetensors(payload, path)
    loaded = load_checkpoint_payload(path)
    assert compare_checkpoint_payloads(payload, loaded) == []
    assert list(loaded) == list(payload)


def test_compare_reports_a_changed_tensor_and_value():
    """The comparison used by the conversion flags value, dtype and plain-value changes."""
    payload = _model_payload()
    changed = _model_payload()
    changed["mot"] = dict(payload["mot"])
    changed["mot"]["mixtures.video.blocks.0.weight"] = payload["mot"]["mixtures.video.blocks.0.weight"] + 1
    changed["proprio_encoder"] = {k: v.double() for k, v in payload["proprio_encoder"].items()}
    changed["step"] = 1
    problems = compare_checkpoint_payloads(payload, changed)
    assert any("blocks.0.weight: values differ" in p for p in problems)
    assert any(p.startswith("proprio_encoder.weight: torch.float32") for p in problems)
    assert any(p.startswith("step:") for p in problems)


def test_save_refuses_values_that_json_would_change(tmp_path):
    """Tuples would come back as lists, so they are refused rather than silently changed."""
    with pytest.raises(ValueError, match="JSON"):
        save_checkpoint_safetensors({"spaces": ("a", "b")}, tmp_path / "x.safetensors")
    with pytest.raises(ValueError, match="mixes tensors"):
        save_checkpoint_safetensors({"cfg": {"a": torch.ones(1), "b": 1}}, tmp_path / "y.safetensors")


def test_load_refuses_a_safetensors_file_without_vr4wam_metadata(tmp_path):
    """A foreign safetensors file is not mistaken for a checkpoint."""
    from safetensors.torch import save_file

    path = tmp_path / "foreign.safetensors"
    save_file({"w": torch.ones(2)}, str(path))
    with pytest.raises(ValueError, match="not a VR4WAM checkpoint"):
        load_checkpoint_payload(path)


def test_pt_files_still_load_through_torch(tmp_path):
    """Training checkpoints (.pt) keep loading as before."""
    payload = _model_payload()
    path = tmp_path / "step_000010.pt"
    torch.save(payload, path)
    assert compare_checkpoint_payloads(payload, load_checkpoint_payload(path)) == []


def test_resolve_artifact_path_finds_the_released_safetensors_file(tmp_path):
    """A config naming encoder.pt finds encoder.safetensors when only the released file is there."""
    pt = tmp_path / "encoder.pt"
    st = tmp_path / "encoder.safetensors"
    assert resolve_artifact_path(pt) is None
    save_checkpoint_safetensors(_pca_payload(), st)
    assert resolve_artifact_path(pt) == str(st)
    torch.save(_pca_payload(), pt)
    assert resolve_artifact_path(pt) == str(pt)
    assert resolve_artifact_path(None) is None


def test_convert_script_writes_a_verified_file(tmp_path, capsys):
    """The conversion script writes the file only after it reads back identical."""
    source = tmp_path / "step_030000.pt"
    torch.save(_model_payload(), source)
    output = tmp_path / "out" / "model.safetensors"
    assert convert_main([str(source), str(output)]) == 0
    assert "OK" in capsys.readouterr().out
    assert not output.with_name("model.partial.safetensors").exists()
    assert compare_checkpoint_payloads(torch.load(source), load_checkpoint_payload(output)) == []
    from safetensors import safe_open

    with safe_open(str(output), framework="pt") as handle:
        layout = json.loads(handle.metadata()["vr4wam"])
    assert layout["values"]["model_variant"] == "composition"
