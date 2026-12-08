# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Single-space checkpoints record their state space in plain fields and load anywhere."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from vr4wam.models.wan22.state_projection import FrozenPCAProjection
from vr4wam.models.wan22.vr4wam import VR4WAM
from vr4wam.models.wan22.vr4wam_future_state import VR4WAMFutureState


class _MoT(nn.Module):
    def __init__(self):
        super().__init__()
        self.mixtures = nn.ModuleDict(
            {"video": nn.Linear(2, 2), "action": nn.Linear(2, 2)}
        )


class _NamedSingleSpaceModel(nn.Module):
    """The checkpoint code of VR4WAMFutureState on a model without the Wan backbone."""

    model_variant = "future_state_v2_wam1_shared"
    torch_dtype = torch.float32
    _state_space_record = VR4WAMFutureState._state_space_record
    _validate_checkpoint_payload_before_load = (
        VR4WAMFutureState._validate_checkpoint_payload_before_load
    )
    _extra_checkpoint_payload = VR4WAMFutureState._extra_checkpoint_payload
    save_checkpoint = VR4WAM.save_checkpoint
    load_checkpoint = VR4WAM.load_checkpoint

    def __init__(self, *, interface="pca", profile="agibot_vjepa21"):
        super().__init__()
        self.mot = _MoT()
        self.state_profile_name = profile
        self.state_projection_mode = interface
        self.state_dim = 32
        self.state_projection = (
            FrozenPCAProjection(mean=torch.zeros(1408), components=torch.eye(32, 1408))
            if interface == "pca"
            else None
        )
        self.proprio_encoder = None
        self.injection = None
        self.multiview = None

    def _native_tokenizer(self):
        return None


def test_checkpoint_records_the_state_space_without_paths_or_hashes(tmp_path):
    """A saved checkpoint names the profile, interface and width, and nothing else."""
    model = _NamedSingleSpaceModel()
    path = tmp_path / "policy.pt"
    model.save_checkpoint(path, step=7)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["state_space"] == {
        "profile": "agibot_vjepa21",
        "interface": "pca",
        "dim": 32,
    }
    assert "single_space_provenance" not in payload
    _NamedSingleSpaceModel().load_checkpoint(path)


def test_checkpoint_with_old_provenance_fields_still_loads(tmp_path):
    """Records of where and with which files an older checkpoint was trained are ignored."""
    model = _NamedSingleSpaceModel()
    payload = {
        "mot": model.mot.state_dict(),
        "step": 300000,
        "torch_dtype": "torch.bfloat16",
        "model_variant": model.model_variant,
        "single_space_provenance": {
            "format": "fastwam_single_space_checkpoint_provenance_v1",
            "vision_source": {
                "source": "/mnt/somewhere/vjepa21_vitg384_target_encoder.pt",
                "files": [{"path": "vjepa21_vitg384_target_encoder.pt", "sha256": "c" * 64}],
                "implementation": {"code_archive": "3a0a64e_9e882fc6e4bd.tar.gz"},
            },
            "encoder_artifact_sha256": "a" * 64,
            "encoder_compute_state_sha256": "b" * 64,
        },
    }
    path = tmp_path / "old.pt"
    torch.save(payload, path)
    restored = _NamedSingleSpaceModel()
    loaded = restored.load_checkpoint(path)
    assert loaded["step"] == 300000
    for key, value in model.mot.state_dict().items():
        torch.testing.assert_close(restored.mot.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize(
    "recorded",
    [
        {"profile": "agibot_vjepa21", "interface": "semantic_vae", "dim": 32},
        {"profile": "agibot_dinov3_4l", "interface": "pca", "dim": 32},
        {"profile": "agibot_vjepa21", "interface": "pca", "dim": 16},
    ],
)
def test_checkpoint_of_another_state_space_is_refused(tmp_path, recorded):
    """The recorded profile, interface and width must match the configured model."""
    model = _NamedSingleSpaceModel()
    path = tmp_path / "policy.pt"
    model.save_checkpoint(path, step=1)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["state_space"] = recorded
    torch.save(payload, path)
    with pytest.raises(ValueError, match="state space"):
        _NamedSingleSpaceModel().load_checkpoint(path)
