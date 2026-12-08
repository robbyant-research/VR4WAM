# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Native LIBERO commands in the left-arm slots of an AgiBot26 policy."""

import torch
from torchvision.transforms import functional as TF

from ..transforms.rotation import PoseRotationTransform
from .vr4wam_processor import VR4WAMProcessor


class Libero26ActionTransform(PoseRotationTransform):
    def __init__(self):
        super().__init__("axis_angle_to_rotation_6d", {"action": ["default"]})

    def _forward(self, pose):
        result = super()._forward(pose)
        # The AgiBot checkpoints retain the recorded 0=open, 1=closed convention.
        result[..., -1] = 1 - result[..., -1]
        return result

    def _backward(self, pose):
        result = super()._backward(pose)
        result[..., -1] = 1 - result[..., -1]
        return result


class Libero26Processor(VR4WAMProcessor):
    def set_normalizer_from_stats(self, dataset_stats=None):
        super().set_normalizer_from_stats(dataset_stats)
        normalizer = self.normalizer.normalizers["action"]["default"]
        if normalizer.scale.shape != (10,):
            raise ValueError(
                "LIBERO26 requires newly fitted LIBERO EEF10 action statistics."
            )
        # Preserve the row-based rotation representation used by the AgiBot action heads.
        normalizer.scale[3:9] = 1
        normalizer.offset[3:9] = 0

    def decode_action(self, action):
        if action.shape[-1] != 26:
            raise ValueError("LIBERO26 inference must produce 26D actions.")
        batch = {
            "action": {
                "default": self.normalizer.normalizers["action"]["default"].backward(
                    action[..., :10]
                )
            }
        }
        for transform in reversed(self.action_state_transforms):
            batch = transform.backward(batch)
        return batch["action"]["default"]

    def model_input_image(self, images):
        """Match RobotVideoDataset's two resize stages, including the black slot."""
        frames = {
            key: torch.as_tensor(images[key].copy()).permute(2, 0, 1).unsqueeze(0)
            for key in ("image", "wrist_image")
        }
        pixels = self.transform_image_window(frames)
        top = TF.resize(pixels[0], [256, 320], antialias=True)
        left = TF.resize(pixels[1], [128, 160], antialias=True)
        right = TF.resize(pixels[2], [128, 160], antialias=True)
        canvas = torch.cat((top, torch.cat((left, right), dim=-1)), dim=-2)
        return canvas * 2 - 1
