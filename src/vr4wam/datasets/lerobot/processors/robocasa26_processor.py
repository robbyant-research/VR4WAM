# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa (Panda, robosuite OSC_POSE delta) commands in the LIBERO26 action slots, three real views.

RoboCasa kitchen tasks use the same robosuite OSC_POSE delta controller and Panda arm as LIBERO, so the
7-D action (delta position, delta axis-angle, gripper) and the 8-D state (eef position, eef axis-angle,
gripper qpos) reuse the LIBERO26 transform and normalizer unchanged. The only difference is the camera
set: RoboCasa has three real views (left and right third-person, wrist), which fill the three slots of
the RoboTwin canvas instead of LIBERO's two views plus a black slot.
"""

import torch
from torchvision.transforms import functional as TF

from .libero26_processor import Libero26ActionTransform, Libero26Processor

__all__ = ["ROBOCASA_CAMERAS", "Libero26ActionTransform", "RoboCasa26Processor"]

# Canvas order: top (256x320) = left third-person, bottom-left = right third-person, bottom-right = wrist.
ROBOCASA_CAMERAS = ("agentview_left", "agentview_right", "eye_in_hand")


class RoboCasa26Processor(Libero26Processor):
    def model_input_image(self, images):
        """Match RobotVideoDataset's two resize stages for the three RoboCasa views."""
        frames = {
            key: torch.as_tensor(images[key].copy()).permute(2, 0, 1).unsqueeze(0)
            for key in ROBOCASA_CAMERAS
        }
        pixels = self.transform_image_window(frames)
        top = TF.resize(pixels[0], [256, 320], antialias=True)
        left = TF.resize(pixels[1], [128, 160], antialias=True)
        right = TF.resize(pixels[2], [128, 160], antialias=True)
        canvas = torch.cat((top, torch.cat((left, right), dim=-1)), dim=-2)
        return canvas * 2 - 1
