# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa-GR1: transfer of a 26-D pretrained model to 29 joint dimensions, the processor and the config."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from vr4wam.datasets.lerobot.processors.robocasa_gr1_joint29_processor import (
    ROBOCASA_GR1_CAMERA,
    RoboCasaGR1Joint29Processor,
)
from vr4wam.datasets.lerobot.robocasa_gr1_joint29 import (
    RelativeJoint29KeepHandsTransform,
    action29_to_env_dict,
    audit_export,
    env_obs_to_state29,
)
from vr4wam.datasets.lerobot.transforms.action_state_merger import ConcatLeftAlign
from vr4wam.datasets.lerobot.transforms.image import ToTensor
from vr4wam.datasets.lerobot.transforms.relative_joint import RelativeJointKeepGripperTransform
from vr4wam.models.wan22.vr4wam import VR4WAM
from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition
from vr4wam.research.libero_finetune import ACTION_INTERFACE as LIBERO_INTERFACE
from vr4wam.research.libero_finetune import validate_transfer_checkpoint
from vr4wam.research.pretrain import ACTION_INTERFACE as PRETRAIN_INTERFACE
from vr4wam.research.robocasa_gr1_finetune import (
    ACTION_INTERFACE as GR1_INTERFACE,
    RESET_ACTION_HEAD_KEYS,
    ROBOCASA_GR1_ACTION_DIM,
    ROBOCASA_GR1_HAND_INDICES,
    ROBOCASA_GR1_PROPRIO_DIM,
    ROBOCASA_GR1_RELATIVE_INDICES,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


class _ActionExpert(nn.Module):
    def __init__(self, action_dim: int, hidden_dim: int = 16):
        super().__init__()
        self.action_dim = action_dim
        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.block = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, action_dim)


class _VideoExpert(nn.Module):
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)


class _MoT(nn.Module):
    def __init__(self, action_dim: int, hidden_dim: int = 16):
        super().__init__()
        self.mixtures = nn.ModuleDict({"video": _VideoExpert(hidden_dim), "action": _ActionExpert(action_dim, hidden_dim)})


class _Model(nn.Module):
    """A small model that runs the real ``VR4WAM.load_checkpoint``."""

    def __init__(self, action_dim: int, proprio_dim: int, action_interface: dict, hidden_dim: int = 16):
        super().__init__()
        self.mot = _MoT(action_dim, hidden_dim)
        self.action_expert = self.mot.mixtures["action"]
        self.video_expert = self.mot.mixtures["video"]
        self.proprio_encoder = nn.Linear(proprio_dim, hidden_dim)
        self.injection = None
        self.multiview = None
        self.model_variant = "predictive_prefill"
        self.action_interface = dict(action_interface)
        self.proprio_interface = None

    load_checkpoint = VR4WAM.load_checkpoint

    def payload(self, **extra) -> dict:
        return {"mot": self.mot.state_dict(), "proprio_encoder": self.proprio_encoder.state_dict(),
                "model_variant": self.model_variant, "action_interface": self.action_interface, **extra}


class _CompositionModel(_Model):
    """The same model behind the real checks of ``VR4WAMComposition`` (two coupled spaces)."""

    def __init__(self, *args, method: str = "dino_forcing", **kwargs):
        super().__init__(*args, **kwargs)
        self.model_variant = "composition"
        self.method = method

    def _validate_composition(self):
        return None

    def _composition_payload(self):
        spaces = [{"name": "agibot_vjepa21", "interface": "pca", "dim": 32}, {"name": "wan_vae", "interface": "native", "dim": 48}]
        return {"composition": {"method": self.method, "spaces": spaces, "slot_norm": "layernorm"}}

    _comparable_composition = staticmethod(VR4WAMComposition._comparable_composition)
    _validate_checkpoint_payload_before_load = VR4WAMComposition._validate_checkpoint_payload_before_load
    load_checkpoint = VR4WAMComposition.load_checkpoint

    def payload(self, **extra) -> dict:
        return super().payload(**{**self._composition_payload(), **extra})


def _pretrained(cls=_Model, seed: int = 0):
    torch.manual_seed(seed)
    return cls(action_dim=26, proprio_dim=20, action_interface=PRETRAIN_INTERFACE)


def _gr1(cls=_Model, seed: int = 99):
    torch.manual_seed(seed)
    return cls(action_dim=29, proprio_dim=29, action_interface=GR1_INTERFACE)


def _assert_transferred(source, target, fresh_heads, fresh_proprio):
    source_state, target_state = source.mot.state_dict(), target.mot.state_dict()
    for key in target_state:
        if key in RESET_ACTION_HEAD_KEYS:
            assert torch.equal(target_state[key], fresh_heads[key]), f"{key} must keep its fresh 29-D values"
        else:
            assert torch.equal(target_state[key], source_state[key]), f"{key} was not loaded"
    for key, value in fresh_proprio.items():
        assert torch.equal(target.proprio_encoder.state_dict()[key], value)


@pytest.mark.parametrize("cls", [_Model, _CompositionModel])
def test_transfer_loads_every_weight_except_the_four_projections_and_the_proprio_input(tmp_path, cls):
    """26 -> 29 action dimensions: the action expert's input and output projections and the proprio projection
    start fresh; every other tensor comes from the pretrained model, with one space or two coupled spaces."""
    source = _pretrained(cls)
    torch.save(source.payload(), tmp_path / "pretrained.pt")
    target = _gr1(cls)
    fresh_heads = {key: target.mot.state_dict()[key].clone() for key in RESET_ACTION_HEAD_KEYS}
    fresh_proprio = {key: value.clone() for key, value in target.proprio_encoder.state_dict().items()}

    target.load_checkpoint(str(tmp_path / "pretrained.pt"), optimizer=None, reset_proprio=True)

    _assert_transferred(source, target, fresh_heads, fresh_proprio)


@pytest.mark.parametrize("cls", [_Model, _CompositionModel])
def test_fine_tuned_checkpoint_reloads_exactly_and_never_through_the_wrong_interface(tmp_path, cls):
    source = _pretrained(cls, seed=1)
    torch.save(source.payload(), tmp_path / "pretrained.pt")
    trained = _gr1(cls)
    with pytest.raises(ValueError, match="interface mismatch"):  # evaluation and resume never reset anything
        trained.load_checkpoint(str(tmp_path / "pretrained.pt"), reset_proprio=False)

    torch.save(trained.payload(), tmp_path / "gr1.pt")
    reloaded = _gr1(cls, seed=77)
    reloaded.load_checkpoint(str(tmp_path / "gr1.pt"), reset_proprio=False)
    for key, value in trained.mot.state_dict().items():
        assert torch.equal(reloaded.mot.state_dict()[key], value)
    for key, value in trained.proprio_encoder.state_dict().items():
        assert torch.equal(reloaded.proprio_encoder.state_dict()[key], value)

    torch.manual_seed(5)
    other = cls(action_dim=29, proprio_dim=29, action_interface={**GR1_INTERFACE, "name": "another_interface"})
    with pytest.raises(ValueError, match="interface mismatch"):
        other.load_checkpoint(str(tmp_path / "gr1.pt"), reset_proprio=False)


def test_only_the_action_experts_two_projections_depend_on_the_action_dimension():
    """In the real action expert, 26 -> 29 action dimensions changes the input projection's weight and the output
    projection's weight and bias, and nothing else. The transfer starts both layers fresh, biases included."""
    from vr4wam.models.wan22.action_dit import ActionDiT

    def shapes(action_dim: int) -> dict:
        expert = ActionDiT(hidden_dim=32, action_dim=action_dim, ffn_dim=64, text_dim=16, freq_dim=32, eps=1e-6,
                           num_heads=2, attn_head_dim=8, num_layers=2, use_gradient_checkpointing=False)
        return {f"mixtures.action.{key}": tuple(value.shape) for key, value in expert.state_dict().items()}

    pretrained, gr1 = shapes(26), shapes(29)

    assert set(pretrained) == set(gr1)
    changed = {key for key in gr1 if gr1[key] != pretrained[key]}
    assert changed == set(RESET_ACTION_HEAD_KEYS) - {"mixtures.action.action_encoder.bias"}
    assert set(RESET_ACTION_HEAD_KEYS) == {f"mixtures.action.{layer}.{part}" for layer in ("action_encoder", "head")
                                           for part in ("weight", "bias")}


def test_transfer_refuses_a_source_with_other_shapes():
    source, target = _pretrained(), _gr1()
    wrong_block = {**source.payload(), "mot": {**source.mot.state_dict(), "mixtures.video.proj.weight": torch.zeros(8, 8)}}
    with pytest.raises(ValueError, match="complete matching world/action/adapter weights"):
        validate_transfer_checkpoint(target, wrong_block, reset_proprio=True)

    wrong_head = {**source.payload(), "mot": {**source.mot.state_dict(), "mixtures.action.head.weight": torch.zeros(20, 16)}}
    with pytest.raises(ValueError, match="26D source tensor mixtures.action.head.weight"):
        validate_transfer_checkpoint(target, wrong_head, reset_proprio=True)

    missing = {**source.payload(), "mot": {k: v for k, v in source.mot.state_dict().items() if k != "mixtures.action.block.bias"}}
    with pytest.raises(ValueError, match="complete matching world/action/adapter weights"):
        validate_transfer_checkpoint(target, missing, reset_proprio=True)


def test_transfer_keeps_its_rules_for_the_26d_benchmarks():
    """A 26-D target still needs the complete 26-D source; only RoboCasa-GR1 may change the action dimensions."""
    source = _pretrained()
    torch.manual_seed(3)
    libero = _Model(action_dim=26, proprio_dim=8, action_interface=LIBERO_INTERFACE)
    validate_transfer_checkpoint(libero, source.payload(), reset_proprio=True)
    assert set(source.payload()["mot"]) == set(libero.mot.state_dict())

    torch.manual_seed(4)
    wide_libero = _Model(action_dim=29, proprio_dim=8, action_interface=LIBERO_INTERFACE)
    with pytest.raises(ValueError, match="complete matching world/action/adapter weights"):
        validate_transfer_checkpoint(wide_libero, source.payload(), reset_proprio=True)


def test_composition_transfer_still_refuses_another_coupling(tmp_path):
    source = _pretrained(_CompositionModel)
    torch.save(source.payload(composition={"method": "repa", "spaces": []}), tmp_path / "other_coupling.pt")
    target = _gr1(_CompositionModel)

    with pytest.raises(ValueError, match="trained with another coupling"):
        target.load_checkpoint(str(tmp_path / "other_coupling.pt"), optimizer=None, reset_proprio=True)

    torch.save({**target.payload(), "mot": {k: v for k, v in target.mot.state_dict().items()
                                            if k not in RESET_ACTION_HEAD_KEYS}}, tmp_path / "no_heads.pt")
    with pytest.raises(ValueError, match="missing or incompatible MoT/heads"):
        _gr1(_CompositionModel, seed=7).load_checkpoint(str(tmp_path / "no_heads.pt"), reset_proprio=False)


def test_env_dictionaries_round_trip_and_refuse_bad_vectors():
    packed = np.random.default_rng(7).normal(size=29).astype(np.float32)

    action = action29_to_env_dict(packed)
    assert set(action) == {"action.left_arm", "action.left_hand", "action.right_arm", "action.right_hand", "action.waist"}
    assert [len(action[key]) for key in sorted(action)] == [7, 6, 7, 6, 3]
    state = env_obs_to_state29({key.replace("action.", "state."): value for key, value in action.items()})
    assert np.array_equal(state, packed)

    bad = packed.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        action29_to_env_dict(bad)
    with pytest.raises(ValueError, match="29-D"):
        action29_to_env_dict(packed[:26])
    with pytest.raises(KeyError, match="state.left_hand"):
        env_obs_to_state29({"state.left_arm": packed[:7]})


def test_relative_joint_transform_inverts_and_keeps_the_other_dimensions():
    transform = RelativeJointKeepGripperTransform(relative_indices=[0, 2])
    state = torch.tensor([[1.0, 2.0, 3.0]]).repeat(5, 1)
    action = torch.arange(12, dtype=torch.float32).reshape(4, 3)

    relative = transform.forward({"action": {"default": action.clone()}, "state": {"default": state}})["action"]["default"]
    assert torch.equal(relative[:, 1], action[:, 1])
    assert torch.equal(relative[:, [0, 2]], action[:, [0, 2]] - torch.tensor([1.0, 3.0]))
    restored = transform.backward({"action": {"default": relative}, "state": {"default": state}})["action"]["default"]
    assert torch.equal(restored, action) and torch.equal(transform.decode(relative, state[0]), action)
    with pytest.raises(ValueError, match="relative_indices"):
        RelativeJointKeepGripperTransform(relative_indices=[1, 1])


def _processor() -> RoboCasaGR1Joint29Processor:
    shape_meta = {
        "images": [{"key": ROBOCASA_GR1_CAMERA, "raw_shape": [3, 256, 256], "shape": [3, 256, 256]}],
        "action": [{"key": "default", "raw_shape": 29, "shape": 29}],
        "state": [{"key": "default", "raw_shape": 29, "shape": 29}],
    }
    return RoboCasaGR1Joint29Processor(
        shape_meta=shape_meta, num_obs_steps=33, num_output_cameras=3,
        action_output_dim=ROBOCASA_GR1_ACTION_DIM, proprio_output_dim=ROBOCASA_GR1_PROPRIO_DIM,
        action_state_transforms=[RelativeJoint29KeepHandsTransform()], use_stepwise_action_norm=True,
        norm_default_mode="min/max", norm_exception_mode=None,
        action_state_merger=ConcatLeftAlign(action_target_dim=29, state_target_dim=29),
        train_transforms=[ToTensor()], val_transforms=[ToTensor()],
    ).eval()


def test_processor_round_trips_actions_with_a_constant_hand_dimension():
    """Arms and waist are relative, hands absolute; a hand command that never changes decodes to its constant."""
    with pytest.raises(ValueError, match="must stay absolute"):
        RelativeJoint29KeepHandsTransform(relative_indices=[0, 7])
    processor = _processor()
    action_min = torch.full((32, 29), -0.5)
    action_max = torch.full((32, 29), 0.5)
    for index in ROBOCASA_GR1_HAND_INDICES:
        action_min[:, index], action_max[:, index] = -3.0, 3.0
    action_min[:, 25] = action_max[:, 25] = 3.0  # one hand command is constant in the demonstrations
    stats = {
        "action": {"default": {
            "stepwise_min": action_min, "stepwise_max": action_max,
            "stepwise_mean": torch.zeros(32, 29), "stepwise_std": torch.ones(32, 29),
            "global_min": action_min.min(0).values, "global_max": action_max.max(0).values,
            "global_mean": torch.zeros(29), "global_std": torch.ones(29)}},
        "state": {"default": {
            "global_min": torch.full((29,), -2.0), "global_max": torch.full((29,), 2.0),
            "global_mean": torch.zeros(29), "global_std": torch.ones(29)}},
    }
    processor.set_normalizer_from_stats(stats)
    generator = torch.Generator().manual_seed(12)
    state = torch.randn(1, 29, generator=generator) * 0.4
    action = torch.randn(32, 29, generator=generator) * 0.1 + state
    for index in ROBOCASA_GR1_HAND_INDICES:
        action[:, index] = torch.tensor([-3.0, -1.5, 0.0, 1.5, 3.0])[torch.randint(0, 5, (32,), generator=generator)]
    action[:, 25] = 3.0

    batch = {"action": {"default": action.clone()}, "state": {"default": state.repeat(33, 1)}}
    relative = processor.action_state_transform(batch)
    for index in ROBOCASA_GR1_HAND_INDICES:
        assert torch.allclose(relative["action"]["default"][:, index], action[:, index])
    for index in ROBOCASA_GR1_RELATIVE_INDICES:
        assert torch.allclose(relative["action"]["default"][:, index], action[:, index] - state[0, index])
    normalized = processor.normalizer.forward(relative)

    assert torch.allclose(normalized["action"]["default"][:, 25], torch.zeros(32), atol=1e-6)
    decoded = processor.decode_action(normalized["action"]["default"].unsqueeze(0), state)
    assert torch.allclose(decoded[0], action, atol=1e-5)
    assert torch.allclose(processor.encode_state(state), state / 2.0, atol=1e-6)

    # A model's output is never exactly zero: on the constant dimension it must still decode to the constant,
    # and on every other dimension to what the output says.
    predicted = normalized["action"]["default"].clone()
    predicted[:16, 25], predicted[16:, 25] = 0.42, -0.35
    predicted[:, 0] += 0.1
    predicted[:, 24] += 0.1
    decoded = processor.decode_action(predicted.unsqueeze(0), state)
    assert torch.equal(decoded[0, :, 25], torch.full((32,), 3.0))
    assert torch.allclose(decoded[0, :, 0], action[:, 0] + 0.05, atol=1e-5)
    assert torch.allclose(decoded[0, :, 24], action[:, 24] + 0.3, atol=1e-5)
    untouched = [index for index in range(29) if index not in (0, 24, 25)]
    assert torch.allclose(decoded[0][:, untouched], action[:, untouched], atol=1e-5)

    one_step = {**stats["action"]["default"], "stepwise_min": action_min[:1], "stepwise_max": action_max[:1]}
    with pytest.raises(ValueError, match=r"stepwise action statistics must have shape \(32, 29\)"):
        processor.set_normalizer_from_stats({"action": {"default": one_step}, "state": stats["state"]})


def test_processor_canvas_has_the_ego_view_on_top_and_black_below():
    ego = np.full((256, 256, 3), 180, dtype=np.uint8)

    canvas = _processor().model_input_image({ROBOCASA_GR1_CAMERA: ego})

    assert tuple(canvas.shape) == (1, 3, 384, 320)
    assert torch.allclose(canvas[..., 256:, :], torch.full((1, 3, 128, 320), -1.0), atol=1e-6)
    assert torch.allclose(canvas[..., :256, :], torch.full((1, 3, 256, 320), 180.0 / 255.0 * 2.0 - 1.0), atol=1e-4)


def test_audit_export_reads_only_the_converters_record(tmp_path):
    with pytest.raises(ValueError, match="not a converted RoboCasa-GR1 export"):
        audit_export(tmp_path)
    (tmp_path / "meta").mkdir()
    record = {"protocol": "robocasa_gr1_joint29_v1", "total_episodes": 2, "total_frames": 400, "action_dim": 29}
    path = tmp_path / "meta" / "vr4wam_robocasa_gr1_joint29.json"

    import json
    path.write_text(json.dumps(record))
    assert audit_export(tmp_path) == record
    path.write_text(json.dumps({**record, "protocol": "other"}))
    with pytest.raises(ValueError, match="Unknown RoboCasa-GR1 export protocol"):
        audit_export(tmp_path)
    path.write_text(json.dumps({**record, "action_dim": 26}))
    with pytest.raises(ValueError, match="action_dim=29"):
        audit_export(tmp_path)


@pytest.mark.parametrize("overrides", [["space=wan_vae"], ["space=vjepa21"],
                                       ["space=vjepa21", "space2=wan_vae", "coupling=feature_forcing"]])
def test_benchmark_config_builds_a_29d_policy_from_a_pretrained_model(overrides):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["benchmark=robocasa_gr1_finetune", "finetune_checkpoint=p.pt", *overrides])

    assert cfg.init.name == "finetune" and cfg.model.skip_dit_load_from_pretrain is True
    assert cfg.model._target_ == "vr4wam.research.robocasa_gr1_finetune.create_robocasa_gr1_vr4wam"
    assert cfg.model.action_interface == "relative_joint"
    assert (cfg.model.proprio_dim, cfg.model.action_dit_config.action_dim, cfg.model.video_dit_config.action_dim) == (29, 29, 29)
    assert (cfg.max_steps, cfg.batch_size, cfg.gradient_accumulation_steps) == (50000, 8, 1)
    train = cfg.data.train
    assert [image.key for image in train.shape_meta.images] == [ROBOCASA_GR1_CAMERA]
    assert train.color_jitter.enabled is True and train.processor.use_stepwise_action_norm is True
    assert train.processor.norm_default_mode == "min/max" and train.concat_multi_camera == "robotwin"
