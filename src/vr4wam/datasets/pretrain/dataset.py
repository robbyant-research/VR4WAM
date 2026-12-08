# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Dual-arm pretraining windows in the RoboTwin-C2R EEF26 sample layout.

Each window is 32 action steps at 30 Hz inside one annotated run (one episode, one task,
consecutive quality-checked frames). Actions are the canonical end-effector targets of both
arms relative to the observed pose at the window start, in that pose's own frame
(xyz + row rotation6D), plus the absolute gripper open fraction; proprio is the absolute
canonical pose and open fraction at the window start. Pose dimensions are normalized per
robotconfig (and per action step); the gripper uses 2 * open_fraction - 1. Dimensions 20-25
of the 26D action are padding (``action_interface.active_dim = 20``).

Video: nine frames (every 4th of the 33 at 30 Hz) of the top and both wrist cameras in the
``robotwin`` canvas (top 256x320 over two 128x160 wrists, 384x320, values in [-1, 1]).
Wider-than-4:3 frames are centre-cropped to 4:3 first.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

from vr4wam.datasets.lerobot.utils.rotation import matrix_to_rotation_6d, quaternion_to_matrix

logger = logging.getLogger(__name__)

WINDOW_FRAMES = {30: 33, 15: 17}
ACTION_STEPS = 32
VIDEO_STRIDE = 4  # 30 Hz steps between policy video frames
VIDEO_FRAMES = ACTION_STEPS // VIDEO_STRIDE + 1
ACTION_DIM, ACTIVE_DIM, PROPRIO_DIM = 26, 20, 20
CAMERAS = ("camera_top", "camera_wrist_left", "camera_wrist_right")
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
MAX_ASPECT = 4.0 / 3.0


# --------------------------------------------------------------------------- pose math


def xyzw_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of xyzw quaternions (normalized first)."""
    wxyz = torch.cat([q[..., 3:4], q[..., :3]], dim=-1)
    return quaternion_to_matrix(wxyz / wxyz.norm(dim=-1, keepdim=True))


def absolute_pose9(p: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """xyz + row rotation6D (the RoboTwin-C2R EEF20 pose layout)."""
    return torch.cat([p, matrix_to_rotation_6d(rot)], dim=-1)


def relative_pose9(p_ref, rot_ref, p, rot) -> torch.Tensor:
    """Targets in the reference end-effector frame: R_ref^T (p - p_ref), R_ref^T R."""
    rt = rot_ref.transpose(-1, -2)
    p_rel = (rt @ (p - p_ref).unsqueeze(-1)).squeeze(-1)
    return torch.cat([p_rel, matrix_to_rotation_6d(rt @ rot)], dim=-1)


def slerp(q0: torch.Tensor, q1: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Spherical interpolation of unit quaternions (any component order), ``a`` broadcast."""
    q0 = q0 / q0.norm(dim=-1, keepdim=True)
    q1 = q1 / q1.norm(dim=-1, keepdim=True)
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    small = theta < 1e-4
    sin = torch.sin(theta).clamp(min=1e-12)
    w0 = torch.where(small, 1 - a, torch.sin((1 - a) * theta) / sin)
    w1 = torch.where(small, a, torch.sin(a * theta) / sin)
    out = w0 * q0 + w1 * q1
    return out / out.norm(dim=-1, keepdim=True)


def sample_poses(p: torch.Tensor, q: torch.Tensor, positions: torch.Tensor):
    """Poses at fractional positions of a series sampled at integer times 0..M-1.

    ``p`` [M, A, 3], ``q`` [M, A, 4] (xyzw); linear xyz, slerp rotation.
    """
    lo = positions.floor().long().clamp(0, p.shape[0] - 1)
    hi = (lo + 1).clamp(max=p.shape[0] - 1)
    a = (positions - lo.to(positions.dtype)).to(p.dtype).view(-1, 1, 1)
    return (1 - a) * p[lo] + a * p[hi], slerp(q[lo], q[hi], a)


def sample_series(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of ``x`` [M, ...] at fractional positions."""
    lo = positions.floor().long().clamp(0, x.shape[0] - 1)
    hi = (lo + 1).clamp(max=x.shape[0] - 1)
    a = (positions - lo.to(positions.dtype)).to(x.dtype).view(-1, *([1] * (x.dim() - 1)))
    return (1 - a) * x[lo] + a * x[hi]


def target_positions(fps: int) -> torch.Tensor:
    """Native-frame positions of the 32 action targets at (k + 1) / 30 s."""
    return torch.arange(1, ACTION_STEPS + 1, dtype=torch.float64) * (fps / 30.0)


# --------------------------------------------------------------------------- per-window numerics


def gripper_columns(table, spec, rows) -> np.ndarray:
    """[len(rows), 2] gripper values from parquet columns (whole column or slices)."""
    parts = []
    for column, start, end in spec:
        values = table.column(column).to_numpy(zero_copy_only=False)[rows]
        values = np.stack([np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in values])
        parts.append(values if start is None else values[:, start:end])
    out = np.concatenate(parts, axis=1)
    if out.shape[1] != 2:
        raise ValueError(f"expected two gripper values per frame, got {out.shape}")
    return out


def window_numerics(state_quat, action_quat, grip_state, grip_action, fps):
    """Raw relative targets and absolute proprio of one window.

    ``state_quat`` [W, 2, 7] canonical xyz + xyzw at native frames start..start+W-1;
    ``action_quat`` [W-1, 2, 7] commanded poses (None: targets are future states);
    ``grip_state`` [W, 2]; ``grip_action`` [W-1, 2] or None. Returns
    (target_pose9 [32, 2, 9], target_grip [32, 2], proprio_pose9 [2, 9], proprio_grip [2]).
    """
    s = torch.as_tensor(state_quat, dtype=torch.float64)
    width = WINDOW_FRAMES[fps]
    if s.shape != (width, 2, 7):
        raise ValueError(f"state window {tuple(s.shape)} != {(width, 2, 7)}")
    if not torch.isfinite(s).all() or (s[..., 3:].norm(dim=-1) < 0.5).any():
        raise ValueError("invalid canonical state pose in window")
    if action_quat is None:
        series = s
    else:
        a = torch.as_tensor(action_quat, dtype=torch.float64)
        if a.shape != (width - 1, 2, 7) or not torch.isfinite(a).all() or (a[..., 3:].norm(dim=-1) < 0.5).any():
            raise ValueError("invalid commanded pose in window")
        # Target at native time m >= 1 is the command issued at m - 1; time 0 is the observation.
        series = torch.cat([s[:1], a], dim=0)
    g_state = torch.as_tensor(grip_state, dtype=torch.float64)
    g_series = g_state if grip_action is None else torch.cat(
        [g_state[:1], torch.as_tensor(grip_action, dtype=torch.float64)], dim=0)
    if not torch.isfinite(g_series).all():
        raise ValueError("invalid gripper value in window")
    positions = target_positions(fps)
    p, q = sample_poses(series[..., :3], series[..., 3:], positions)
    rot_ref = xyzw_to_matrix(s[0, :, 3:])
    target = relative_pose9(s[0, :, :3], rot_ref, p, xyzw_to_matrix(q))
    return target, sample_series(g_series, positions), absolute_pose9(s[0, :, :3], rot_ref), g_state[0]


def open_fraction(values, gripper_stats) -> torch.Tensor:
    """Per-arm open fraction in [0, 1] from raw gripper values and robotconfig stats."""
    lo = torch.as_tensor(gripper_stats["lo"], dtype=torch.float64)
    hi = torch.as_tensor(gripper_stats["hi"], dtype=torch.float64)
    open_high = torch.as_tensor(gripper_stats["open_is_high"], dtype=torch.bool)
    frac = (torch.as_tensor(values, dtype=torch.float64) - lo) / (hi - lo).clamp(min=1e-9)
    frac = torch.where(open_high, frac, 1 - frac)
    return frac.clamp(0.0, 1.0)


def scale(x, q01, q99) -> torch.Tensor:
    """Map [q01, q99] to [-1, 1], clamped to [-5, 5] like the LinearNormalizer."""
    q01 = torch.as_tensor(q01, dtype=torch.float64)
    q99 = torch.as_tensor(q99, dtype=torch.float64)
    return (2 * (x - q01) / (q99 - q01).clamp(min=1e-6) - 1).clamp(-5.0, 5.0)


def assemble(target, target_grip, proprio, proprio_grip, stats):
    """Normalized EEF26 action [32, 26] and EEF20 proprio [20] in the C2R slot order."""
    pose = scale(target.reshape(ACTION_STEPS, 18), stats["action_pose"]["q01"], stats["action_pose"]["q99"])
    pose = pose.reshape(ACTION_STEPS, 2, 9)
    grip = 2 * open_fraction(target_grip, stats["gripper"]) - 1
    action = torch.zeros(ACTION_STEPS, ACTION_DIM, dtype=torch.float64)
    action[:, :ACTIVE_DIM] = torch.cat([pose, grip.unsqueeze(-1)], dim=-1).reshape(ACTION_STEPS, ACTIVE_DIM)
    ppose = scale(proprio.reshape(18), stats["proprio_pose"]["q01"], stats["proprio_pose"]["q99"]).reshape(2, 9)
    pgrip = 2 * open_fraction(proprio_grip, stats["gripper"]) - 1
    return action.float(), torch.cat([ppose, pgrip.unsqueeze(-1)], dim=-1).reshape(PROPRIO_DIM).float()


# --------------------------------------------------------------------------- video


def robotwin_canvas(views) -> torch.Tensor:
    """Top/left/right [T, 3, H, W] in [0, 1] -> [3, T, 384, 320] in [-1, 1]."""
    out = []
    for view, size in zip(views, ((256, 320), (128, 160), (128, 160))):
        h, w = view.shape[-2:]
        if w / h > MAX_ASPECT + 1e-6:
            view = TF.center_crop(view, [h, int(round(h * MAX_ASPECT))])
        out.append(TF.resize(view, list(size), interpolation=TF.InterpolationMode.BILINEAR, antialias=True))
    canvas = torch.cat([out[0], torch.cat([out[1], out[2]], dim=-1)], dim=-2)
    return (canvas * 2 - 1).permute(1, 0, 2, 3).contiguous()


# --------------------------------------------------------------------------- text


class TextEmbeddingStore:
    """Cached T5 prompt embeddings: tokens.npy (bf16 bits as uint16) + offsets.npy per text id."""

    def __init__(self, root, max_len=128):
        self.root = Path(root)
        meta = json.loads((self.root / "meta.json").read_text())
        self.dim, self.max_len = int(meta["dim"]), int(max_len)
        if meta.get("prompt_template") != DEFAULT_PROMPT:
            raise ValueError("text cache was built with a different prompt template")
        self.meta = meta
        self._tokens = self._offsets = None

    def _open(self):
        if self._tokens is None:
            self._tokens = np.load(self.root / "tokens.npy", mmap_mode="r")
            self._offsets = np.load(self.root / "offsets.npy", mmap_mode="r")

    def get(self, text_id):
        self._open()
        lo, hi = int(self._offsets[text_id]), int(self._offsets[text_id + 1])
        tokens = torch.from_numpy(np.array(self._tokens[lo:hi])).view(torch.bfloat16)
        context = torch.zeros(self.max_len, self.dim, dtype=torch.bfloat16)
        context[: hi - lo] = tokens[: self.max_len]
        # As RobotVideoDataset: padded positions are zero and the mask is all ones.
        return context, torch.ones(self.max_len, dtype=torch.bool)


# --------------------------------------------------------------------------- dataset


def _fallback_index(idx, attempt, n):
    digest = hashlib.sha256(f"{idx}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % n


class PretrainDataset(torch.utils.data.Dataset):
    """Training windows of the index, or the frozen held-out windows (``split='heldout'``)."""

    def __init__(self, index_dir, stats_path, text_cache_dir, split="train", max_retries=8,
                 video_backend="pyav", max_open_files=8, num_frames=33, action_video_freq_ratio=4,
                 video_size=(384, 320), concat_multi_camera="robotwin", processor=None, path_map=None):
        # The layout knobs exist for the model-config interpolations; the window is fixed.
        expected = (ACTION_STEPS + 1, VIDEO_STRIDE, [384, 320], "robotwin")
        if (num_frames, action_video_freq_ratio, list(video_size), concat_multi_camera) != expected:
            raise ValueError(f"Pretraining windows are fixed to {expected}")
        dims = dict(processor or {})
        if (dims.get("action_output_dim", ACTION_DIM), dims.get("proprio_output_dim", PROPRIO_DIM)) != (ACTION_DIM,
                                                                                                         PROPRIO_DIM):
            raise ValueError("Pretraining samples are action26/proprio20")
        self.num_frames, self.action_video_freq_ratio = num_frames, action_video_freq_ratio
        self.index_dir = Path(index_dir)
        self.meta = json.loads((self.index_dir / "meta.json").read_text())
        self.dirs = json.loads((self.index_dir / "dirs.json").read_text())
        self.texts = json.loads((self.index_dir / "texts.json").read_text())
        self.stats = None  # numerics-only use (the stats builder) passes stats_path=None
        if stats_path is not None:
            stats = json.loads(Path(stats_path).read_text())
            if stats.get("index_files") != self.meta["files"]:
                raise ValueError("normalization stats were computed for a different index")
            self.stats = stats["configs"]
        self.text_store = TextEmbeddingStore(text_cache_dir) if text_cache_dir else None
        if self.text_store is not None and self.text_store.meta.get("texts_sha256") != self.meta["files"]["texts.json"]:
            raise ValueError("text cache was built for a different texts.json")
        self.split, self.max_retries, self.video_backend = split, int(max_retries), video_backend
        self.robots = list(self.meta["robots"])
        if split == "train":
            self.runs = np.load(self.index_dir / "runs.npy", mmap_mode="r")
            # Skipped directories (no info.json, crashed scan) carry no fps and hold no runs.
            fps = np.array([int(round(d.get("fps", 0))) for d in self.dirs])[self.runs["dir_id"]]
            if not np.isin(fps, list(WINDOW_FRAMES)).all():
                raise ValueError("index holds runs of a directory without a supported fps")
            width = np.where(fps == 15, WINDOW_FRAMES[15], WINDOW_FRAMES[30])
            counts = (self.runs["end"] - self.runs["start"] - width + 1).astype(np.int64)
            if (counts <= 0).any():
                raise ValueError("index holds runs shorter than one window")
            # Window starts are drawn on the 30 Hz clock: a 15 fps start stands for two 30 Hz
            # starts, so each robot's share follows its annotated hours, not its frame count.
            self.repeat = np.where(fps == 15, 2, 1).astype(np.int8)
            self.cumulative = np.cumsum(counts * self.repeat)
            self.windows = None
        elif split == "heldout":
            panel = json.loads((self.index_dir / "heldout.json").read_text())
            self.windows = [(robot, e["dir_id"], e["episode"], start, text_id)
                            for robot in self.robots for e in panel.get(robot, [])
                            for start, text_id in zip(e["starts"], e["text_ids"])]
            self.runs = self.cumulative = None
        else:
            raise ValueError(f"unknown split {split}")
        if path_map is not None:
            self._relocate(path_map)
        self._h5, self._tables, self.max_open_files = OrderedDict(), OrderedDict(), int(max_open_files)
        self.failures = 0
        if split == "train" and stats_path is not None:
            self._archive_stats(stats_path)

    def _relocate(self, path_map):
        """Read each directory from another copy of the same data (e.g. on another file system).

        ``path_map`` is a JSON file ``{"dirs_json_sha256": ..., "dirs": {dir_id: {"from": ..., "to": ...}}}``
        made for this index; every directory the split reads must be mapped, from its indexed path."""
        mapping = json.loads(Path(path_map).read_text())
        if mapping.get("dirs_json_sha256") != self.meta["files"]["dirs.json"]:
            raise ValueError("path map was made for a different dirs.json")
        if self.windows is None:
            used = np.unique(self.runs["dir_id"]).tolist()
        else:
            used = sorted({dir_id for _, dir_id, *_ in self.windows})
        for dir_id in used:
            entry = mapping["dirs"].get(str(dir_id))
            if entry is None:
                raise ValueError(f"path map has no entry for directory {dir_id}")
            if entry["from"].rstrip("/") != self.dirs[dir_id]["path"].rstrip("/"):
                raise ValueError(f"path map entry {dir_id} does not start from the indexed path")
            self.dirs[dir_id]["path"] = entry["to"]

    @staticmethod
    def _archive_stats(stats_path):
        """Copy the normalization contract to work_dir/dataset_stats.json, as RobotVideoDataset."""
        import shutil

        try:
            from accelerate import PartialState

            from vr4wam.utils import misc
        except ImportError:  # offline tools without the training stack have no work dir
            return
        work_dir = misc.get_work_dir()
        if work_dir is None or not PartialState().is_main_process:
            return
        target = Path(work_dir) / "dataset_stats.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(stats_path, target)

    def __len__(self):
        return int(self.cumulative[-1]) if self.windows is None else len(self.windows)

    # ---- location
    def locate(self, idx):
        """(dir_id, episode, episode_start, start, text_id) of window ``idx``."""
        if self.windows is not None:
            robot, dir_id, episode, start, text_id = self.windows[idx]
            ep_start = self._episode_start(dir_id, episode)
            return dir_id, episode, ep_start, int(start), int(text_id)
        r = int(np.searchsorted(self.cumulative, idx, side="right"))
        before = int(self.cumulative[r - 1]) if r else 0
        run = self.runs[r]
        return (int(run["dir_id"]), int(run["episode"]), int(run["episode_start"]),
                int(run["start"]) + (idx - before) // int(self.repeat[r]), int(run["text_id"]))

    # ---- file handles (opened lazily per worker)
    def _lru(self, cache, key, opener):
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = opener()
        cache[key] = value
        while len(cache) > self.max_open_files:
            _, old = cache.popitem(last=False)
            close = getattr(old, "close", None)
            if close is not None:
                close()
        return value

    def _ee(self, dir_id):
        import h5py

        return self._lru(self._h5, dir_id, lambda: h5py.File(Path(self.dirs[dir_id]["path"]) / "ee.h5", "r"))

    def _episode_start(self, dir_id, episode):
        return int(self._ee(dir_id)["episode_offsets"][episode])

    def _table(self, dir_id, episode):
        import pyarrow.parquet as pq

        rec = self.dirs[dir_id]
        path = Path(rec["path"]) / rec["data_path"].format(
            episode_chunk=episode // rec["chunks_size"], episode_index=episode)
        cols = sorted({c for c, _, _ in rec["gripper_state"]} | (
            set() if rec["gripper_action"] == "from_state" else {c for c, _, _ in rec["gripper_action"]}))
        return self._lru(self._tables, (dir_id, episode), lambda: pq.read_table(path, columns=cols))

    # ---- sample
    def numerics(self, idx):
        """Raw (unnormalized) window numerics; used by the stats builder and tests."""
        dir_id, episode, ep_start, start, text_id = self.locate(idx)
        rec = self.dirs[dir_id]
        fps = int(round(rec["fps"]))
        width = WINDOW_FRAMES[fps]
        ee = self._ee(dir_id)
        state = ee["state_canonical_ee_pose_quat"][start:start + width]
        action = None
        if rec["ee_action"] == "action_canonical":
            action = ee["action_canonical_ee_pose_quat"][start:start + width - 1]
            valid = ee["action_valid_mask"][start:start + width - 1]
            if not np.all(valid):
                raise ValueError("commanded pose marked invalid in window")
        table = self._table(dir_id, episode)
        rows = np.arange(start - ep_start, start - ep_start + width)
        grip_state = gripper_columns(table, rec["gripper_state"], rows)
        grip_action = None if rec["gripper_action"] == "from_state" else gripper_columns(
            table, rec["gripper_action"], rows[:-1])
        out = window_numerics(state, action, grip_state, grip_action, fps)
        return out, (dir_id, episode, ep_start, start, text_id, fps)

    def _video(self, dir_id, episode, ep_start, start, fps):
        from vr4wam.datasets.lerobot.lerobot.datasets.video_utils import decode_video_frames_torchvision

        rec = self.dirs[dir_id]
        step = VIDEO_STRIDE * fps // 30
        stamps = [(start - ep_start + j * step) / fps for j in range(VIDEO_FRAMES)]
        views = []
        for camera in CAMERAS:
            path = Path(rec["path"]) / rec["video_path"].format(
                episode_chunk=episode // rec["chunks_size"], video_key=rec["cameras"][camera], episode_index=episode)
            views.append(decode_video_frames_torchvision(path, stamps, tolerance_s=0.5 / fps,
                                                         backend=self.video_backend))
        return robotwin_canvas(views)

    def _load(self, idx):
        (target, target_grip, proprio, proprio_grip), (dir_id, episode, ep_start, start, text_id, fps) = \
            self.numerics(idx)
        rec = self.dirs[dir_id]
        action, proprio20 = assemble(target, target_grip, proprio, proprio_grip, self.stats[rec["config"]])
        sample = {
            "video": self._video(dir_id, episode, ep_start, start, fps),
            "action": action,
            "proprio": proprio20.unsqueeze(0).expand(ACTION_STEPS, PROPRIO_DIM).clone(),
            "prompt": DEFAULT_PROMPT.format(task=self.texts[text_id]),
            "image_is_pad": torch.zeros(VIDEO_FRAMES, dtype=torch.bool),
            "action_is_pad": torch.zeros(ACTION_STEPS, dtype=torch.bool),
            "proprio_is_pad": torch.zeros(ACTION_STEPS, dtype=torch.bool),
        }
        if self.text_store is not None:
            sample["context"], sample["context_mask"] = self.text_store.get(text_id)
        if self.windows is not None:
            sample["robot_index"] = self.robots.index(self.windows[idx][0])
        return sample

    def __getitem__(self, idx):
        if self.windows is not None:
            return self._load(idx)  # held-out windows are frozen: never substitute
        for attempt in range(self.max_retries + 1):
            j = idx if attempt == 0 else _fallback_index(idx, attempt, len(self))
            try:
                return self._load(j)
            except Exception as exc:  # noqa: BLE001 - corrupt windows are skipped and counted
                self.failures += 1
                if self.failures <= 20 or self.failures % 1000 == 0:
                    logger.warning("Pretraining window %d failed (%s: %s); failures=%d",
                                   j, type(exc).__name__, str(exc)[:200], self.failures)
        raise RuntimeError(f"window {idx} and {self.max_retries} fallbacks failed")
