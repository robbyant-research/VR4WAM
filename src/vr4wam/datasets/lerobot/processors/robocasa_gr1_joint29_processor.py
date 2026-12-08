# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa-GR1: 29-D joint states and actions, one ego view on the three-view canvas.

Training (``RobotVideoDataset`` with ``concat_multi_camera="robotwin"`` and ``num_output_cameras=3``) lists one
real view, ``ego_view``. The processor pads the two other camera slots with zeros, and the dataset places the
ego view in the top 256x320 slot. The bottom slots stay black, also after color jitter.

Evaluation builds the same canvas from one simulator frame (``model_input_image``), normalizes the 29-D state
(``encode_state``), and turns a predicted chunk back into absolute joint targets (``decode_action``): it
de-normalizes, then adds the chunk-start state on the 17 arm and waist joints. The 12 hand dimensions are
commands and stay as predicted, except a hand command that never changes in the demonstrations (one of the right
hand's does): min/max normalization maps a constant ``c`` to 0 with scale 1, so the model's output ``z`` would
decode to ``c + z``. ``decode_action`` returns ``c`` for such a dimension.
"""

from __future__ import annotations

import torch
from torchvision.transforms import functional as TF

from vr4wam.research.robocasa_gr1_finetune import (
    ROBOCASA_GR1_ACTION_DIM,
    ROBOCASA_GR1_HAND_INDICES,
    ROBOCASA_GR1_PROPRIO_DIM,
)

from .vr4wam_processor import VR4WAMProcessor

__all__ = ["ROBOCASA_GR1_CAMERA", "RoboCasaGR1Joint29Processor"]

ROBOCASA_GR1_CAMERA = "ego_view"


class RoboCasaGR1Joint29Processor(VR4WAMProcessor):
    def set_normalizer_from_stats(self, dataset_stats=None):
        super().set_normalizer_from_stats(dataset_stats)
        action_norm = self.normalizer.normalizers["action"]["default"]
        state_norm = self.normalizer.normalizers["state"]["default"]
        horizon = int(self.num_obs_steps) - 1
        if self.use_stepwise_action_norm:
            if tuple(action_norm.scale.shape) != (horizon, ROBOCASA_GR1_ACTION_DIM):
                raise ValueError(f"RoboCasa-GR1 stepwise action statistics must have shape "
                                 f"({horizon}, {ROBOCASA_GR1_ACTION_DIM}), got {tuple(action_norm.scale.shape)}")
        elif action_norm.scale.shape[-1] != ROBOCASA_GR1_ACTION_DIM:
            raise ValueError(f"RoboCasa-GR1 requires {ROBOCASA_GR1_ACTION_DIM}-D action statistics, "
                             f"got {tuple(action_norm.scale.shape)}")
        if state_norm.scale.shape[-1] != ROBOCASA_GR1_PROPRIO_DIM:
            raise ValueError(f"RoboCasa-GR1 requires {ROBOCASA_GR1_PROPRIO_DIM}-D state statistics, "
                             f"got {tuple(state_norm.scale.shape)}")
        # Hand commands whose minimum equals their maximum at every chunk step: decode_action returns the constant.
        self._constant_hand_values: dict[int, float] = {}
        stats = (dataset_stats or {}).get("action", {}).get("default", {})
        prefix = "stepwise" if self.use_stepwise_action_norm else "global"
        low, high = stats.get(f"{prefix}_min"), stats.get(f"{prefix}_max")
        if low is not None and high is not None:
            low = torch.as_tensor(low, dtype=torch.float32)
            high = torch.as_tensor(high, dtype=torch.float32)
            for index in ROBOCASA_GR1_HAND_INDICES:
                value = low[..., index].reshape(-1)[0]
                if bool((low[..., index] == value).all()) and bool((high[..., index] == value).all()):
                    self._constant_hand_values[int(index)] = float(value)

    def encode_state(self, state29: torch.Tensor) -> torch.Tensor:
        """Absolute 29-D joint state -> normalized 29-D proprio."""
        state = torch.as_tensor(state29, dtype=torch.float32)
        if state.shape[-1] != ROBOCASA_GR1_PROPRIO_DIM:
            raise ValueError(f"Expected a {ROBOCASA_GR1_PROPRIO_DIM}-D GR1 state, got shape {tuple(state.shape)}")
        return self.normalizer.normalizers["state"]["default"].forward(state)

    def decode_action(self, action29: torch.Tensor, state29: torch.Tensor) -> torch.Tensor:
        """Normalized model output [..., T, 29] -> absolute 29-D joint targets for the simulator."""
        action = torch.as_tensor(action29, dtype=torch.float32)
        if action.shape[-1] != ROBOCASA_GR1_ACTION_DIM:
            raise ValueError(f"RoboCasa-GR1 inference must produce {ROBOCASA_GR1_ACTION_DIM}-D actions, "
                             f"got shape {tuple(action.shape)}")
        state = torch.as_tensor(state29, dtype=torch.float32, device=action.device)
        if state.shape[-1] != ROBOCASA_GR1_PROPRIO_DIM:
            raise ValueError(f"RoboCasa-GR1 decoding requires the {ROBOCASA_GR1_PROPRIO_DIM}-D chunk-start state, "
                             f"got shape {tuple(state.shape)}")
        # The anchor has shape [..., 1, 29], as the relative-joint transform expects.
        while state.ndim < action.ndim:
            state = state.unsqueeze(-2)
        batch = {
            "action": {"default": self.normalizer.normalizers["action"]["default"].backward(action)},
            "state": {"default": state[..., :1, :]},
        }
        if self.action_state_transforms is not None:
            for transform in reversed(self.action_state_transforms):
                batch = transform.backward(batch)
        decoded = batch["action"]["default"]
        constants = getattr(self, "_constant_hand_values", None)
        if constants:
            decoded = decoded.clone()
            for index, value in constants.items():
                decoded[..., index] = value
        return decoded

    def model_input_image(self, images) -> torch.Tensor:
        """Match RobotVideoDataset's canvas for one camera: ego view on top, black bottom slots."""
        if isinstance(images, dict):
            if ROBOCASA_GR1_CAMERA not in images:
                raise KeyError(f"Expected {ROBOCASA_GR1_CAMERA!r} in the images, got {sorted(images.keys())}")
            ego = images[ROBOCASA_GR1_CAMERA]
        else:
            ego = images
        frame = torch.as_tensor(ego.copy()).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        pixels = self.transform_image_window({ROBOCASA_GR1_CAMERA: frame})  # [3, 1, 3, H, W]
        top = TF.resize(pixels[0], [256, 320], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        left = TF.resize(pixels[1], [128, 160], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        right = TF.resize(pixels[2], [128, 160], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        canvas = torch.cat((top, torch.cat((left, right), dim=-1)), dim=-2)  # [1, 3, 384, 320]
        return canvas * 2 - 1
