# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torchvision.transforms.functional as transforms_F


REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_POLICY_PATH = (
    REPO_ROOT / "benchmarks" / "robotwin" / "vr4wam_policy" / "deploy_policy.py"
)


def _load_deploy_policy_module():
    spec = importlib.util.spec_from_file_location(
        "robotwin_deploy_policy_image_preprocess",
        DEPLOY_POLICY_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _observation_cameras() -> dict:
    rng = np.random.default_rng(42)
    return {
        "head_camera": {"rgb": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)},
        "left_camera": {"rgb": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)},
        "right_camera": {"rgb": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)},
    }


def _training_reference(obs_data: dict) -> torch.Tensor:
    cameras = []
    for key in ("head_camera", "left_camera", "right_camera"):
        image = torch.from_numpy(obs_data[key]["rgb"]).permute(2, 0, 1).unsqueeze(0)
        image = image.to(torch.float32) / 255.0
        image = transforms_F.resize(
            image,
            size=[240, 320],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        cameras.append(image)

    sizes = ([256, 320], [128, 160], [128, 160])
    resized = [
        transforms_F.resize(
            camera,
            size=size,
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        for camera, size in zip(cameras, sizes)
    ]
    return torch.cat([resized[0], torch.cat(resized[1:], dim=-1)], dim=-2)


def test_legacy_direct_mode_preserves_the_original_policy_pixels() -> None:
    deploy_policy = _load_deploy_policy_module()
    obs_data = _observation_cameras()

    head = deploy_policy._resize_rgb(obs_data["head_camera"]["rgb"], (320, 256))
    left = deploy_policy._resize_rgb(obs_data["left_camera"]["rgb"], (160, 128))
    right = deploy_policy._resize_rgb(obs_data["right_camera"]["rgb"], (160, 128))
    expected = np.concatenate([head, np.concatenate([left, right], axis=1)], axis=0)
    expected = torch.from_numpy(expected).permute(2, 0, 1).unsqueeze(0)

    actual = deploy_policy._build_robotwin_image_tensor(obs_data, "legacy_direct")

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_train_equivalent_mode_matches_the_training_two_stage_resize() -> None:
    deploy_policy = _load_deploy_policy_module()
    obs_data = _observation_cameras()

    actual = deploy_policy._build_robotwin_image_tensor(obs_data, "train_equivalent")
    expected = _training_reference(obs_data)

    assert actual.shape == (1, 3, 384, 320)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_train_equivalent_mode_is_an_active_intervention() -> None:
    deploy_policy = _load_deploy_policy_module()
    obs_data = _observation_cameras()

    legacy = deploy_policy._build_robotwin_image_tensor(
        obs_data,
        "legacy_direct",
    ).to(torch.float32) / 255.0
    train_equivalent = deploy_policy._build_robotwin_image_tensor(
        obs_data,
        "train_equivalent",
    )

    assert not torch.equal(legacy, train_equivalent)
    assert torch.mean(torch.abs(legacy - train_equivalent)).item() > 0.001


def test_unknown_image_preprocess_mode_is_rejected() -> None:
    deploy_policy = _load_deploy_policy_module()

    with pytest.raises(ValueError, match="image_preprocess_mode"):
        deploy_policy._normalize_image_preprocess_mode("nearest")


@pytest.mark.parametrize(
    ("requires_fp32", "expected_dtype"),
    [(False, torch.bfloat16), (True, torch.float32)],
)
def test_policy_preserves_model_requested_observation_dtype(
    requires_fp32: bool,
    expected_dtype: torch.dtype,
) -> None:
    deploy_policy = _load_deploy_policy_module()
    policy = object.__new__(deploy_policy.WorldActionRobotWinPolicy)
    policy.model = SimpleNamespace(
        device=torch.device("cpu"),
        torch_dtype=torch.bfloat16,
        requires_fp32_observation_input=requires_fp32,
    )
    policy.image_preprocess_mode = "train_equivalent"

    image = policy._build_robotwin_image_tensor(
        {"observation": _observation_cameras()}
    )

    assert image.dtype is expected_dtype
