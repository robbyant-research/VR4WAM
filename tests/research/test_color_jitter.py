# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Color jitter of the training clips: one draw per clip, and empty camera slots stay black."""

from __future__ import annotations

import inspect

import torch
from torchvision import transforms

from vr4wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset


def test_color_jitter_is_clip_consistent_and_off_by_default():
    """One factor per clip: frames that are equal stay equal; without the option there is no jitter."""
    dataset = RobotVideoDataset.__new__(RobotVideoDataset)
    dataset.color_jitter = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2}
    frame = torch.rand(3, 16, 20)
    clip = torch.stack([frame, frame, frame])
    torch.manual_seed(0)
    out = dataset._apply_color_jitter(clip)
    assert out.shape == clip.shape and float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert torch.equal(out[0], out[1]) and torch.equal(out[1], out[2]) and not torch.allclose(out[0], frame)
    uint8 = dataset._apply_color_jitter((clip * 255).to(torch.uint8))
    assert uint8.dtype == torch.float32 and float(uint8.max()) <= 1.0
    assert inspect.signature(RobotVideoDataset.__init__).parameters["color_jitter"].default is None


def _jittered_canvas(num_real_cameras: int) -> torch.Tensor:
    """The three-view canvas of one sample whose third (and second) camera slots are zeros, after contrast jitter."""
    dataset = RobotVideoDataset.__new__(RobotVideoDataset)
    fills = [0.75, 0.50 if num_real_cameras >= 2 else 0.0, 0.0]
    dataset.lerobot_dataset = [{
        "pixel_values": torch.stack([torch.full((9, 3, 240, 320), fill, dtype=torch.float32) for fill in fills]),
        "action": torch.zeros((32, 26), dtype=torch.float32),
        "proprio": torch.zeros((33, 8), dtype=torch.float32),
        "action_is_pad": torch.zeros(32, dtype=torch.bool),
        "image_is_pad": torch.zeros(9, dtype=torch.bool),
        "proprio_is_pad": torch.zeros(33, dtype=torch.bool),
        "instruction": "dummy",
        "idx": 0,
    }]
    dataset.skip_padding_as_possible = False
    dataset.max_padding_retry = 0
    dataset.video_sample_indices = list(range(9))
    dataset.concat_multi_camera = "robotwin"
    dataset.color_jitter = {"brightness": 0.0, "contrast": 0.5, "saturation": 0.0}
    dataset._num_real_cameras = num_real_cameras
    dataset.resize_transform = transforms.Resize((384, 320), antialias=True)
    dataset.crop_transform = transforms.CenterCrop((384, 320))
    dataset.normalize_transform = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    dataset.emit_past_video = False
    dataset.emit_full_video = False
    dataset._emit_video_latent_cache_index = False
    dataset._emit_action_dim_is_pad = False
    dataset.override_instruction = None
    dataset._get_cached_text_context = lambda _prompt: (torch.zeros(4, 8), torch.ones(4, dtype=torch.bool))
    torch.manual_seed(3)  # the contrast factor of this draw is below 1, which lifts zeros toward the frame mean
    return dataset._get(0)["video"]  # [C, T, 384, 320] in [-1, 1]


def test_color_jitter_keeps_the_empty_slot_black_with_two_cameras():
    """LIBERO fills two of the three slots: the empty bottom-right slot is black in training as in evaluation."""
    video = _jittered_canvas(num_real_cameras=2)
    assert torch.equal(video[:, :, 256:, 160:], torch.full_like(video[:, :, 256:, 160:], -1.0))
    assert not torch.allclose(video[:, :, :256, :], torch.full_like(video[:, :, :256, :], 0.5))
    assert not torch.allclose(video[:, :, 256:, :160], torch.full_like(video[:, :, 256:, :160], 0.0))


def test_color_jitter_keeps_both_empty_slots_black_with_one_camera():
    """A single camera fills the top slot only: both bottom slots stay black."""
    video = _jittered_canvas(num_real_cameras=1)
    assert torch.equal(video[:, :, 256:, :], torch.full_like(video[:, :, 256:, :], -1.0))
    assert not torch.allclose(video[:, :, :256, :], torch.full_like(video[:, :, :256, :], 0.5))


def test_color_jitter_leaves_three_camera_canvases_as_they_were():
    """With three cameras nothing is reset: a dark third view is jittered like the others."""
    video = _jittered_canvas(num_real_cameras=3)
    assert float(video[:, :, 256:, 160:].min()) > -1.0
