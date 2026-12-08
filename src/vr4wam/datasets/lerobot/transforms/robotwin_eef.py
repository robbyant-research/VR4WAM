# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Absolute bimanual EEF poses, using AgiBot's row-based rotation6D layout."""

import torch

from ..utils.rotation import (
    matrix_to_quaternion,
    matrix_to_rotation_6d,
    quaternion_to_matrix,
    rotation_6d_to_matrix,
)


def reorder_eef_quaternions(value, source, destination):
    if source not in {"wxyz", "xyzw"} or destination not in {"wxyz", "xyzw"}:
        raise ValueError("Specify quaternion order explicitly as wxyz or xyzw")
    if value.shape[-1] != 16:
        raise ValueError("Expected two xyz/quaternion/gripper arms (16D)")
    result = value.clone()
    if source != destination:
        indices = [3, 0, 1, 2] if destination == "wxyz" else [1, 2, 3, 0]
        for offset in (0, 8):
            result[..., offset + 3 : offset + 7] = value[
                ..., offset + 3 : offset + 7
            ][..., indices]
    return result


class EEF16To20:
    """No time shift: consume the export's already-aligned action labels."""

    def __init__(self, quaternion_order):
        if quaternion_order not in {"wxyz", "xyzw"}:
            raise ValueError("The export must specify quaternion_order")
        self.quaternion_order = quaternion_order

    def encode(self, value):
        value = reorder_eef_quaternions(value, self.quaternion_order, "wxyz")
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite EEF pose")
        arms = []
        for offset in (0, 8):
            arm = value[..., offset : offset + 8]
            if (arm[..., 3:7].norm(dim=-1) < 1e-8).any():
                raise ValueError("Zero EEF quaternion")
            rotation = matrix_to_rotation_6d(quaternion_to_matrix(arm[..., 3:7]))
            arms.append(torch.cat((arm[..., :3], rotation, arm[..., 7:8]), -1))
        return torch.cat(arms, -1)

    def decode(self, value):
        if value.shape[-1] != 20 or not torch.isfinite(value).all():
            raise ValueError("Expected finite EEF20 actions")
        arms = []
        for offset in (0, 10):
            arm = value[..., offset : offset + 10]
            rotation = rotation_6d_to_matrix(arm[..., 3:9])
            if (torch.linalg.det(rotation).abs() < 0.5).any():
                raise ValueError("Degenerate predicted EEF rotation6D")
            quaternion = matrix_to_quaternion(rotation)
            arms.append(torch.cat((arm[..., :3], quaternion, arm[..., 9:10]), -1))
        return reorder_eef_quaternions(
            torch.cat(arms, -1), "wxyz", self.quaternion_order
        )

    def forward(self, batch):
        for category in ("action", "state"):
            if category in batch:
                batch[category]["default"] = self.encode(batch[category]["default"])
        return batch

    def backward(self, batch):
        for category in ("action", "state"):
            if category in batch:
                batch[category]["default"] = self.decode(batch[category]["default"])
        return batch


def observation_eef16(observation, quaternion_order):
    """The vendored simulator returns xyz+wxyz and open-fraction grippers."""
    pose = observation["endpose"]
    value = torch.tensor(
        [*pose["left_endpose"], pose["left_gripper"],
         *pose["right_endpose"], pose["right_gripper"]], dtype=torch.float32
    )
    return reorder_eef_quaternions(value, "wxyz", quaternion_order)


def simulator_eef_action(action, quaternion_order):
    value = reorder_eef_quaternions(action, quaternion_order, "wxyz")
    value[..., 7] = value[..., 7].clamp(0, 1)
    value[..., 15] = value[..., 15].clamp(0, 1)
    return value


ROBOTWIN_CANONICAL_BASE = (
    (0.0, 1.0, 0.0, 0.65),
    (-1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
ROBOTWIN_CANONICAL_TCP = (
    (0.0, 0.0, 1.0, 0.12),
    (-1.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
IDENTITY_FRAME = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def _rigid_frame(matrix, name):
    frame = torch.tensor([[float(value) for value in row] for row in matrix], dtype=torch.float64)
    if tuple(frame.shape) != (4, 4) or not torch.equal(frame[3], torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)):
        raise ValueError(f"{name} must be a 4x4 homogeneous transform")
    rotation = frame[:3, :3]
    if not torch.allclose(rotation @ rotation.T, torch.eye(3, dtype=torch.float64), atol=1e-6) or torch.linalg.det(rotation) < 0:
        raise ValueError(f"{name} must hold a proper rotation")
    return frame


class EEF16ToRelativeCanonical:
    """The pretraining action convention on bimanual EEF16 exports.

    Actions: per arm, the canonical TCP target relative to the observed canonical pose at the
    window start (``state[..., :1, :]``), in that pose's own frame (xyz + row rotation6D), plus
    the native open-fraction gripper. State (proprio): the absolute canonical pose9 + gripper.
    ``decode`` composes predicted relative targets with the reference observation and maps them
    back to the export's 16D endpose layout. ``canonical_base`` / ``canonical_tcp`` default to the
    RoboTwin calibration; an embodiment whose export already holds gripper-centre TCP poses passes
    ``IDENTITY_FRAME`` for both (the base frame cancels in the relative actions anyway).
    """

    def __init__(self, quaternion_order, canonical_base=None, canonical_tcp=None):
        if quaternion_order not in {"wxyz", "xyzw"}:
            raise ValueError("The export must specify quaternion_order")
        self.quaternion_order = quaternion_order
        base = _rigid_frame(ROBOTWIN_CANONICAL_BASE if canonical_base is None else canonical_base, "canonical_base")
        tcp = _rigid_frame(ROBOTWIN_CANONICAL_TCP if canonical_tcp is None else canonical_tcp, "canonical_tcp")
        self.base_rotation, self.base_translation = base[:3, :3], base[:3, 3]
        self.tcp_rotation, self.tcp_translation = tcp[:3, :3], tcp[:3, 3]

    def _canonical(self, value):
        """[..., 16] export order -> canonical (p [..., 2, 3], R [..., 2, 3, 3], grip [..., 2]), float64."""
        value = reorder_eef_quaternions(value, self.quaternion_order, "wxyz").to(torch.float64)
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite EEF pose")
        arms = value.reshape(*value.shape[:-1], 2, 8)
        quaternion = arms[..., 3:7]
        if (quaternion.norm(dim=-1) < 1e-8).any():
            raise ValueError("Zero EEF quaternion")
        rotation = quaternion_to_matrix(quaternion / quaternion.norm(dim=-1, keepdim=True))
        canonical_rotation = self.base_rotation @ rotation @ self.tcp_rotation
        canonical_position = (
            self.base_rotation @ (arms[..., :3] + rotation @ self.tcp_translation).unsqueeze(-1)
        ).squeeze(-1) + self.base_translation
        return canonical_position, canonical_rotation, arms[..., 7]

    def encode_state(self, value):
        position, rotation, grip = self._canonical(value)
        arms = torch.cat((position, matrix_to_rotation_6d(rotation), grip.unsqueeze(-1)), -1)
        return arms.reshape(*arms.shape[:-2], 20).to(value.dtype)

    def encode_action(self, value, reference):
        position, rotation, grip = self._canonical(value)
        ref_position, ref_rotation, _ = self._canonical(reference)
        ref_t = ref_rotation.transpose(-1, -2)
        relative_position = (ref_t @ (position - ref_position).unsqueeze(-1)).squeeze(-1)
        relative_rotation = matrix_to_rotation_6d(ref_t @ rotation)
        arms = torch.cat((relative_position, relative_rotation, grip.unsqueeze(-1)), -1)
        return arms.reshape(*arms.shape[:-2], 20).to(value.dtype)

    def decode(self, value, reference):
        """Relative EEF20 [..., T, 20] + reference observation [16] -> simulator EEF16 targets."""
        if value.shape[-1] != 20 or not torch.isfinite(value).all():
            raise ValueError("Expected finite relative EEF20 actions")
        reference = torch.as_tensor(reference)
        if reference.shape[-1] != 16:
            raise ValueError("The reference observation is one EEF16 vector")
        ref_position, ref_rotation, _ = self._canonical(reference.reshape(*reference.shape[:-1], 1, 16))
        arms = value.to(torch.float64).reshape(*value.shape[:-1], 2, 10)
        relative_rotation = rotation_6d_to_matrix(arms[..., 3:9])
        if (torch.linalg.det(relative_rotation).abs() < 0.5).any():
            raise ValueError("Degenerate predicted EEF rotation6D")
        rotation = ref_rotation @ relative_rotation
        position = ref_position + (ref_rotation @ arms[..., :3].unsqueeze(-1)).squeeze(-1)
        raw_rotation = self.base_rotation.T @ rotation @ self.tcp_rotation.T
        raw_position = (
            self.base_rotation.T @ (position - self.base_translation).unsqueeze(-1)
        ).squeeze(-1) - raw_rotation @ self.tcp_translation
        quaternion = matrix_to_quaternion(raw_rotation)
        out = torch.cat((raw_position, quaternion, arms[..., 9:10]), -1)
        out = out.reshape(*out.shape[:-2], 16).to(value.dtype)
        return reorder_eef_quaternions(out, "wxyz", self.quaternion_order)

    def forward(self, batch):
        if "state" not in batch:
            raise ValueError("Relative actions need the window-start observation")
        state = batch["state"]["default"]
        if "action" in batch:
            # The window start: frame t in training windows, the single row in stats/eval batches.
            batch["action"]["default"] = self.encode_action(batch["action"]["default"], state[..., :1, :])
        batch["state"]["default"] = self.encode_state(state)
        return batch

    def backward(self, batch):
        # The raw window-start pose is gone after forward(); a generic postprocess would silently mis-decode.
        raise NotImplementedError(
            "Relative canonical actions decode against the raw observation: call decode(value, reference) "
            "(the RoboTwin deploy policy's _denormalize_action does)."
        )
