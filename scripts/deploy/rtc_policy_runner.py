#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Asynchronous double-buffered Real-Time Chunking (RTC) deployment controller.

Eliminates stop-and-wait pauses between action chunks during 30 Hz real-robot execution
(dual-arm Franka FR3 relative canonical EEF16, dual-arm ARX5 relative/absolute Joint14,
and generic absolute action policies) without retraining any checkpoint:

- The 30 Hz control thread executes actions from the active chunk while a background worker
  prefills the 30-layer world Transformer and runs PiGDM-guided ``ActionDiT`` flow matching.
- Before launching background inference at step ``s``, the remaining unexecuted physical
  targets ``U_prev[s:H]`` are re-anchored into the new observation's coordinate frame and
  normalized with stepwise statistics alignment.
- Adaptive latency tracking estimates ``d = ceil(safety * T_infer * control_hz)`` so the
  committed prefix ``0..d-1`` matches the actions executed while the GPU is busy, and swaps
  seamlessly to index ``cursor - s`` upon completion.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Literal

for _dist_key in (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "GROUP_RANK",
    "ROLE_RANK",
    "PMI_SIZE",
    "OMPI_COMM_WORLD_SIZE",
    "MV2_COMM_WORLD_SIZE",
):
    os.environ.pop(_dist_key, None)

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _p in (ROOT, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vr4wam.research.rtc_inference import (  # noqa: E402
    ActionFrameAdapter,
    RTCConfig,
    build_frame_adapter_from_processor,
    compute_rtc_prefix_weights,
    infer_action_rtc,
)

ExecutionMode = Literal["async_rtc", "sync_rtc", "sync_vanilla"]


@dataclasses.dataclass
class _PendingChunkRequest:
    future: Future[tuple[np.ndarray, float]]
    snapshot_cursor: int
    delay_steps_used: int
    overlap_steps: int
    dispatched_at: float


@dataclasses.dataclass
class RTCRuntimeStats:
    """Telemetry collected across control steps for real-robot diagnostics."""

    total_steps: int = 0
    chunks_inferred: int = 0
    async_swaps: int = 0
    stall_count: int = 0
    max_stall_ms: float = 0.0
    step_latencies_ms: list[float] = dataclasses.field(default_factory=list)
    infer_latencies_ms: list[float] = dataclasses.field(default_factory=list)
    handoff_jumps_l2: list[float] = dataclasses.field(default_factory=list)
    within_chunk_deltas_l2: list[float] = dataclasses.field(default_factory=list)

    def summary(self, current_delay_steps: int) -> dict[str, Any]:
        steps_arr = np.asarray(self.step_latencies_ms, dtype=np.float64)
        steady_arr = steps_arr[1:] if steps_arr.size > 1 else steps_arr
        infer_arr = np.asarray(self.infer_latencies_ms, dtype=np.float64)
        jumps_arr = np.asarray(self.handoff_jumps_l2, dtype=np.float64)
        within_arr = np.asarray(self.within_chunk_deltas_l2, dtype=np.float64)
        return {
            "total_steps": int(self.total_steps),
            "chunks_inferred": int(self.chunks_inferred),
            "async_swaps": int(self.async_swaps),
            "stall_count": int(self.stall_count),
            "max_stall_ms": float(self.max_stall_ms),
            "estimated_delay_steps": int(current_delay_steps),
            "steady_step_mean_ms": float(steady_arr.mean()) if steady_arr.size else 0.0,
            "steady_step_p99_ms": float(np.percentile(steady_arr, 99)) if steady_arr.size else 0.0,
            "steady_step_max_ms": float(steady_arr.max()) if steady_arr.size else 0.0,
            "infer_mean_ms": float(infer_arr.mean()) if infer_arr.size else 0.0,
            "infer_max_ms": float(infer_arr.max()) if infer_arr.size else 0.0,
            "handoff_jump_mean_l2": float(jumps_arr.mean()) if jumps_arr.size else 0.0,
            "handoff_jump_max_l2": float(jumps_arr.max()) if jumps_arr.size else 0.0,
            "within_chunk_delta_mean_l2": float(within_arr.mean()) if within_arr.size else 0.0,
        }


InferCallback = Callable[
    [Any, torch.Tensor | None, torch.Tensor | None, int, int],
    torch.Tensor,
]


class AsyncRTCController:
    """Thread-safe double-buffered Real-Time Chunking controller for 30 Hz robot loops.

    Args:
        infer_fn: Callable ``(obs_payload, prefix_target, prefix_weights, delay_steps, chunk_index)``
            returning a normalized action tensor ``[horizon, model_action_dim]``.
        frame_adapter: ``ActionFrameAdapter`` handling ``decode_to_absolute`` and
            ``reanchor_prefix_to_normalized`` in the robot's coordinate convention.
        control_hz: Real-time control frequency in Hz (default 30.0).
        replan_every_steps: Step index ``s`` within the active chunk at which the next inference
            is triggered (default 12 for ``H = 32``, leaving 20 steps = 667 ms of headroom).
        initial_delay_steps: Initial latency estimate ``d`` in control steps before the first
            measured inference completes (default 6 = 200 ms at 30 Hz).
        min_delay_steps: Lower clamp on adaptive ``d``.
        max_delay_steps: Upper clamp on adaptive ``d`` (defaults to ``horizon - replan_every_steps - 1``).
        delay_safety_margin: Multiplicative safety cushion on measured inference latency (default 1.15).
        delay_ema_alpha: EMA smoothing factor for inference latency tracking (default 0.35).
        mode: ``"async_rtc"`` (non-blocking background RTC, default), ``"sync_rtc"`` (blocking
            synchronous RTC with ``d = 0``), or ``"sync_vanilla"`` (standard open-loop chunking).
        rtc_config: ``RTCConfig`` passed to the guided flow-matching step.
    """

    def __init__(
        self,
        infer_fn: InferCallback,
        frame_adapter: ActionFrameAdapter,
        *,
        control_hz: float = 30.0,
        replan_every_steps: int = 12,
        initial_delay_steps: int = 6,
        min_delay_steps: int = 1,
        max_delay_steps: int | None = None,
        delay_safety_margin: float = 1.15,
        delay_ema_alpha: float = 0.35,
        mode: ExecutionMode = "async_rtc",
        rtc_config: RTCConfig | None = None,
    ) -> None:
        if control_hz <= 0.0:
            raise ValueError(f"control_hz must be positive, got {control_hz}")
        horizon = int(frame_adapter.horizon)
        if not (1 <= replan_every_steps < horizon):
            raise ValueError(
                f"replan_every_steps must satisfy 1 <= s < horizon ({horizon}), got {replan_every_steps}"
            )
        if mode not in ("async_rtc", "sync_rtc", "sync_vanilla"):
            raise ValueError(f"Unsupported mode={mode!r}")

        default_max_delay = max(1, horizon - replan_every_steps - 1)
        resolved_max_delay = int(default_max_delay if max_delay_steps is None else max_delay_steps)
        if not (0 <= min_delay_steps <= resolved_max_delay <= horizon - replan_every_steps):
            raise ValueError(
                f"Invalid delay bounds [{min_delay_steps}, {resolved_max_delay}] for "
                f"horizon={horizon}, replan_every_steps={replan_every_steps}"
            )

        self._infer_fn = infer_fn
        self.frame_adapter = frame_adapter
        self.horizon = horizon
        self.control_hz = float(control_hz)
        self.replan_every_steps = int(replan_every_steps)
        self.min_delay_steps = int(min_delay_steps)
        self.max_delay_steps = resolved_max_delay
        self.delay_safety_margin = float(delay_safety_margin)
        self.delay_ema_alpha = float(delay_ema_alpha)
        self.mode: ExecutionMode = mode
        self.rtc_config = RTCConfig() if rtc_config is None else rtc_config

        self._initial_delay_steps = int(
            max(self.min_delay_steps, min(self.max_delay_steps, int(initial_delay_steps)))
        )
        self._estimated_delay_steps = self._initial_delay_steps
        self._ema_infer_sec: float | None = None

        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="rtc_infer")
            if self.mode == "async_rtc"
            else None
        )
        self._infer_lock = threading.Lock()
        self._active_chunk: np.ndarray | None = None
        self._cursor: int = 0
        self._pending: _PendingChunkRequest | None = None
        self._last_command: np.ndarray | None = None
        self._closed = False
        self.stats = RTCRuntimeStats()

    @property
    def estimated_delay_steps(self) -> int:
        return int(self._estimated_delay_steps)

    def _update_delay_estimate(self, infer_sec: float) -> None:
        self.stats.infer_latencies_ms.append(float(infer_sec * 1000.0))
        if self._ema_infer_sec is None:
            self._ema_infer_sec = float(infer_sec)
        else:
            alpha = self.delay_ema_alpha
            self._ema_infer_sec = alpha * float(infer_sec) + (1.0 - alpha) * self._ema_infer_sec
        conservative_sec = max(self._ema_infer_sec, float(infer_sec))
        raw_steps = int(math.ceil(conservative_sec * self.delay_safety_margin * self.control_hz))
        self._estimated_delay_steps = max(self.min_delay_steps, min(self.max_delay_steps, raw_steps))

    def _run_inference_and_decode(
        self,
        obs_payload: Any,
        anchor_state: np.ndarray | None,
        prefix_target: torch.Tensor | None,
        prefix_weights: torch.Tensor | None,
        delay_steps: int,
        chunk_index: int,
    ) -> tuple[np.ndarray, float]:
        with self._infer_lock:
            t0 = time.perf_counter()
            norm_action = self._infer_fn(
                obs_payload,
                prefix_target,
                prefix_weights,
                delay_steps,
                chunk_index,
            )
            if torch.cuda.is_available() and isinstance(norm_action, torch.Tensor) and norm_action.is_cuda:
                torch.cuda.synchronize(norm_action.device)
            infer_sec = time.perf_counter() - t0
            abs_chunk = self.frame_adapter.decode_to_absolute(norm_action, anchor_state)
            return np.asarray(abs_chunk, dtype=np.float64), infer_sec

    def _try_consume_completed_pending(self, *, block: bool = False) -> bool:
        if self._pending is None:
            return False
        req = self._pending
        if not block and not req.future.done():
            return False

        wait_t0 = time.perf_counter()
        new_chunk, infer_sec = req.future.result()
        wait_ms = (time.perf_counter() - wait_t0) * 1000.0
        self._pending = None

        self._update_delay_estimate(infer_sec)
        self.stats.chunks_inferred += 1
        self.stats.async_swaps += 1
        if block and wait_ms > 2.0:
            self.stats.stall_count += 1
            self.stats.max_stall_ms = max(self.stats.max_stall_ms, wait_ms)

        elapsed = max(0, self._cursor - req.snapshot_cursor)
        if elapsed >= self.horizon:
            self._active_chunk = new_chunk
            self._cursor = self.horizon - 1
        else:
            self._active_chunk = new_chunk
            self._cursor = elapsed
        return True

    def _dispatch_async_replan(self, obs_payload: Any, anchor_state: np.ndarray | None) -> None:
        assert self._active_chunk is not None and self._executor is not None
        remaining_abs = self._active_chunk[self._cursor : self.horizon].copy()
        prefix_target, overlap = self.frame_adapter.reanchor_prefix_to_normalized(remaining_abs, anchor_state)
        if overlap <= 0:
            return
        delay_used = min(self._estimated_delay_steps, overlap)
        prefix_weights = compute_rtc_prefix_weights(
            self.horizon,
            delay_steps=delay_used,
            overlap_steps=overlap,
            schedule=self.rtc_config.schedule,
        )
        anchor_copy = None if anchor_state is None else np.asarray(anchor_state, dtype=np.float64).copy()
        chunk_index = self.stats.chunks_inferred + 1
        future = self._executor.submit(
            self._run_inference_and_decode,
            obs_payload,
            anchor_copy,
            prefix_target,
            prefix_weights,
            delay_used,
            chunk_index,
        )
        self._pending = _PendingChunkRequest(
            future=future,
            snapshot_cursor=int(self._cursor),
            delay_steps_used=int(delay_used),
            overlap_steps=int(overlap),
            dispatched_at=time.perf_counter(),
        )

    def step(
        self,
        obs_payload: Any,
        anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Advance one control tick (e.g. 33.3 ms at 30 Hz) and return physical command ``[raw_action_dim]``."""
        if self._closed:
            raise RuntimeError("AsyncRTCController is closed.")
        tick_t0 = time.perf_counter()
        anchor_np = (
            None
            if anchor_state is None
            else np.asarray(
                anchor_state.detach().cpu().numpy() if isinstance(anchor_state, torch.Tensor) else anchor_state,
                dtype=np.float64,
            ).reshape(-1)
        )

        switched_chunk = False

        if self._active_chunk is None:
            new_chunk, infer_sec = self._run_inference_and_decode(
                obs_payload,
                anchor_np,
                None,
                None,
                0,
                self.stats.chunks_inferred,
            )
            self._update_delay_estimate(infer_sec)
            self.stats.chunks_inferred += 1
            self._active_chunk = new_chunk
            self._cursor = 0
            switched_chunk = True

        elif self.mode == "async_rtc":
            if self._try_consume_completed_pending(block=False):
                switched_chunk = True

            if self._cursor >= self.horizon:
                if self._pending is not None:
                    self._try_consume_completed_pending(block=True)
                    switched_chunk = True
                else:
                    wait_t0 = time.perf_counter()
                    new_chunk, infer_sec = self._run_inference_and_decode(
                        obs_payload, anchor_np, None, None, 0, self.stats.chunks_inferred
                    )
                    stall_ms = (time.perf_counter() - wait_t0) * 1000.0
                    self._update_delay_estimate(infer_sec)
                    self.stats.chunks_inferred += 1
                    self.stats.stall_count += 1
                    self.stats.max_stall_ms = max(self.stats.max_stall_ms, stall_ms)
                    self._active_chunk = new_chunk
                    self._cursor = 0
                    switched_chunk = True

            if (
                self._pending is None
                and self._cursor >= self.replan_every_steps
                and self._cursor < self.horizon
            ):
                self._dispatch_async_replan(obs_payload, anchor_np)

        else:
            if self._cursor >= self.replan_every_steps or self._cursor >= self.horizon:
                wait_t0 = time.perf_counter()
                if self.mode == "sync_rtc" and self._cursor < self.horizon:
                    rem_abs = self._active_chunk[self._cursor : self.horizon].copy()
                    prefix_target, overlap = self.frame_adapter.reanchor_prefix_to_normalized(rem_abs, anchor_np)
                    prefix_weights = compute_rtc_prefix_weights(
                        self.horizon,
                        delay_steps=0,
                        overlap_steps=overlap,
                        schedule=self.rtc_config.schedule,
                    )
                else:
                    prefix_target, prefix_weights = None, None
                new_chunk, infer_sec = self._run_inference_and_decode(
                    obs_payload,
                    anchor_np,
                    prefix_target,
                    prefix_weights,
                    0,
                    self.stats.chunks_inferred,
                )
                stall_ms = (time.perf_counter() - wait_t0) * 1000.0
                self._update_delay_estimate(infer_sec)
                self.stats.chunks_inferred += 1
                self.stats.stall_count += 1
                self.stats.max_stall_ms = max(self.stats.max_stall_ms, stall_ms)
                self._active_chunk = new_chunk
                self._cursor = 0
                switched_chunk = True

        assert self._active_chunk is not None
        command = self._active_chunk[self._cursor].copy()
        self._cursor += 1

        if self._last_command is not None:
            delta_l2 = float(np.linalg.norm(command - self._last_command))
            if switched_chunk:
                self.stats.handoff_jumps_l2.append(delta_l2)
            else:
                self.stats.within_chunk_deltas_l2.append(delta_l2)
        self._last_command = command

        step_ms = (time.perf_counter() - tick_t0) * 1000.0
        self.stats.total_steps += 1
        self.stats.step_latencies_ms.append(float(step_ms))
        return command

    def reset(self, *, reset_latency: bool = False, reset_stats: bool = False) -> None:
        """Drain any in-flight GPU inference and clear episode trajectory state."""
        if self._pending is not None:
            try:
                self._pending.future.result()
            except Exception:  # noqa: BLE001
                pass
            self._pending = None
        self._active_chunk = None
        self._cursor = 0
        self._last_command = None
        if reset_latency:
            self._estimated_delay_steps = self._initial_delay_steps
            self._ema_infer_sec = None
        if reset_stats:
            self.stats = RTCRuntimeStats()

    def diagnostics(self) -> dict[str, Any]:
        return self.stats.summary(self._estimated_delay_steps)

    def close(self) -> None:
        if self._closed:
            return
        self.reset()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._closed = True

    def __enter__(self) -> AsyncRTCController:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()


def _load_robotwin_canvas_builder() -> Callable[[dict[str, Any]], torch.Tensor]:
    import importlib.util

    candidate = ROOT / "benchmarks/robotwin/vr4wam_policy/deploy_policy.py"
    if not candidate.is_file():
        raise FileNotFoundError(f"Could not find deploy_policy.py at {candidate}")
    spec = importlib.util.spec_from_file_location("_rtc_deploy_policy", candidate)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._build_train_equivalent_robotwin_image_tensor


class RTCHydraPolicy:
    """Drop-in real-robot RTC policy wrapper for Franka EEF16, ARX5 Joint14, and 3-camera WAM checkpoints.

    Matches the preprocessing of ``FrankaPolicy`` (``scripts/benchmark/franka_offline_eval.py``) and
    ``Arx5Joint14Policy`` (``scripts/benchmark/arx5_offline_eval.py``) while upgrading execution from
    stop-and-wait chunking to continuous 30 Hz asynchronous Real-Time Chunking.
    """

    def __init__(
        self,
        cfg: Any,
        checkpoint: str | Path,
        stats: str | Path,
        *,
        device: str = "cuda",
        num_inference_steps: int = 10,
        control_hz: float = 30.0,
        replan_every_steps: int = 12,
        initial_delay_steps: int = 6,
        mode: ExecutionMode = "async_rtc",
        rtc_config: RTCConfig | None = None,
        seed: int = 1729,
    ) -> None:
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        from vr4wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from vr4wam.utils.model_input import observation_input_dtype

        self._canvas_builder = _load_robotwin_canvas_builder()
        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.load_text_encoder = True
        self.model = instantiate(model_cfg, model_dtype=torch.bfloat16, device=device)
        self.model.load_checkpoint(str(checkpoint))
        self.model = self.model.to(device).eval()
        self.input_dtype = observation_input_dtype(self.model)

        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))

        self.device = str(device)
        self.num_inference_steps = int(num_inference_steps)
        self.base_seed = int(seed)
        num_frames = int(cfg.data.train.num_frames)
        freq_ratio = int(cfg.data.train.action_video_freq_ratio)
        self.horizon = num_frames - 1
        self.num_video_frames = (num_frames - 1) // freq_ratio + 1
        self.rtc_config = RTCConfig() if rtc_config is None else rtc_config

        self.frame_adapter = build_frame_adapter_from_processor(
            self.processor,
            model=self.model,
            horizon=self.horizon,
        )
        self.controller = AsyncRTCController(
            self._infer_normalized,
            self.frame_adapter,
            control_hz=control_hz,
            replan_every_steps=replan_every_steps,
            initial_delay_steps=initial_delay_steps,
            mode=mode,
            rtc_config=self.rtc_config,
        )

    def build_image_tensor(self, head: np.ndarray, left: np.ndarray, right: np.ndarray) -> torch.Tensor:
        canvas = self._canvas_builder(
            {
                "head_camera": {"rgb": head},
                "left_camera": {"rgb": left},
                "right_camera": {"rgb": right},
            }
        )
        return canvas.to(device=self.device, dtype=self.input_dtype) * 2.0 - 1.0

    def build_proprio_tensor(self, raw_state: np.ndarray) -> torch.Tensor:
        state_key = str(self.processor.shape_meta["state"][0]["key"])
        batch = {"state": {state_key: torch.as_tensor(raw_state, dtype=torch.float32).unsqueeze(0)}}
        batch = self.processor.action_state_transform(batch)
        return self.processor.normalizer.forward(batch)["state"][state_key]

    def _infer_normalized(
        self,
        obs_payload: dict[str, Any],
        prefix_target: torch.Tensor | None,
        prefix_weights: torch.Tensor | None,
        delay_steps: int,
        chunk_index: int,
    ) -> torch.Tensor:
        image_tensor = self.build_image_tensor(
            obs_payload["head"],
            obs_payload["left"],
            obs_payload["right"],
        )
        proprio_tensor = self.build_proprio_tensor(obs_payload["state"])
        prediction = infer_action_rtc(
            self.model,
            prefix_target=prefix_target,
            prefix_weights=prefix_weights,
            delay_steps=delay_steps,
            active_dim=self.frame_adapter.active_dim,
            rtc_config=self.rtc_config,
            prompt=str(obs_payload["prompt"]),
            input_image=image_tensor,
            action_horizon=self.horizon,
            num_video_frames=self.num_video_frames,
            proprio=proprio_tensor,
            negative_prompt="",
            text_cfg_scale=1.0,
            num_inference_steps=self.num_inference_steps,
            sigma_shift=None,
            seed=self.base_seed + int(chunk_index),
            rand_device="cpu",
            tiled=False,
        )
        return prediction["action"]

    def step(
        self,
        head: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        state: np.ndarray,
        prompt: str,
    ) -> np.ndarray:
        """Real-time 30 Hz step returning one physical command ``[16]`` (Franka) or ``[14]`` (ARX5)."""
        raw_state = np.asarray(state, dtype=np.float64).reshape(-1)
        obs_payload = {
            "head": np.asarray(head, dtype=np.uint8),
            "left": np.asarray(left, dtype=np.uint8),
            "right": np.asarray(right, dtype=np.uint8),
            "state": raw_state,
            "prompt": prompt,
        }
        return self.controller.step(obs_payload, raw_state)

    def reset(self, *, reset_latency: bool = False, reset_stats: bool = False) -> None:
        self.controller.reset(reset_latency=reset_latency, reset_stats=reset_stats)

    def diagnostics(self) -> dict[str, Any]:
        return self.controller.diagnostics()

    def close(self) -> None:
        self.controller.close()


def _run_synthetic_realtime_benchmark(
    *,
    steps: int = 120,
    control_hz: float = 30.0,
    simulated_infer_ms: float = 160.0,
    replan_every_steps: int = 12,
    guidance_mode: Literal["pgdm", "replacement"] = "pgdm",
) -> dict[str, Any]:
    """Self-contained real-time simulation comparing sync_vanilla, sync_rtc, and async_rtc."""
    from vr4wam.datasets.lerobot.arx5_joint14 import ARX5_ARM_JOINT_INDICES
    from vr4wam.datasets.lerobot.transforms.relative_joint import RelativeJointKeepGripperTransform
    from vr4wam.datasets.lerobot.utils.normalizer import SingleFieldLinearNormalizer
    from vr4wam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
    from vr4wam.research.rtc_inference import RelativeJointAdapter

    horizon = 32
    active_dim = 14
    model_dim = 26
    dt = 1.0 / control_hz

    stats = {
        "mean": torch.zeros((horizon, active_dim), dtype=torch.float32),
        "std": torch.full((horizon, active_dim), 0.25, dtype=torch.float32),
    }
    normalizer = SingleFieldLinearNormalizer(stats=stats, mode="z-score")
    transform = RelativeJointKeepGripperTransform(ARX5_ARM_JOINT_INDICES)
    adapter = RelativeJointAdapter(
        transform,
        normalizer,
        active_dim=active_dim,
        horizon=horizon,
        model_action_dim=model_dim,
    )

    t_idx = torch.arange(horizon, dtype=torch.float32)
    cov = torch.exp(-((t_idx[:, None] - t_idx[None, :]) / 6.0) ** 2)

    class _ToyCorrelatedFlowModel:
        def __init__(self) -> None:
            self.infer_action_scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=3.0)
            self.action_interface = {
                "name": "arx5_reljoint14_26d_v1",
                "action_dim": model_dim,
                "active_dim": active_dim,
            }

        @torch.no_grad()
        def _predict_action_noise_with_cache(
            self,
            latents_action: torch.Tensor,
            timestep_action: torch.Tensor,
            prior_mean: torch.Tensor,
        ) -> torch.Tensor:
            sigma = (timestep_action.float() / 1000.0).reshape(-1, 1, 1)
            denom = (1.0 - sigma).square() + sigma.square()
            smoothed = torch.einsum("ts,bsd->btd", cov, latents_action - (1.0 - sigma) * prior_mean) / (
                cov.sum(dim=-1, keepdim=True)
            )
            x0_hat = prior_mean + ((1.0 - sigma) / denom) * smoothed
            return (latents_action - x0_hat) / sigma.clamp_min(1e-4)

        @torch.no_grad()
        def infer_action(
            self,
            *,
            t0_sec: float,
            state14: np.ndarray,
            phase_shift: float,
            num_inference_steps: int = 10,
            seed: int = 0,
        ) -> dict[str, torch.Tensor]:
            time.sleep(simulated_infer_ms / 1000.0)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            x = torch.randn((1, horizon, model_dim), generator=gen, dtype=torch.float32)

            future_times = t0_sec + (np.arange(horizon, dtype=np.float64) + 1.0) * dt
            target_abs = np.zeros((horizon, active_dim), dtype=np.float32)
            for j in range(active_dim):
                if j in (6, 13):
                    target_abs[:, j] = 0.04
                else:
                    target_abs[:, j] = 0.35 * np.sin(1.8 * future_times + phase_shift + 0.2 * j)
            prior_norm, _ = adapter.reanchor_prefix_to_normalized(target_abs, state14)

            ts, deltas = self.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            for step_t, delta in zip(ts, deltas):
                v = self._predict_action_noise_with_cache(x, step_t.unsqueeze(0), prior_norm)
                x = self.infer_action_scheduler.step(v, delta, x)
                x[..., active_dim:] = 0.0
            return {"action": x[0]}

    toy_model = _ToyCorrelatedFlowModel()
    rtc_cfg = RTCConfig(guidance_mode=guidance_mode)
    report: dict[str, Any] = {}

    for mode in ("sync_vanilla", "sync_rtc", "async_rtc"):
        def _infer_cb(
            payload: dict[str, Any],
            p_target: torch.Tensor | None,
            p_weights: torch.Tensor | None,
            d_steps: int,
            c_idx: int,
        ) -> torch.Tensor:
            res = infer_action_rtc(
                toy_model,
                prefix_target=p_target,
                prefix_weights=p_weights,
                delay_steps=d_steps,
                active_dim=active_dim,
                rtc_config=rtc_cfg,
                t0_sec=payload["t_sec"],
                state14=payload["state"],
                phase_shift=0.22 * ((-1) ** c_idx),
                num_inference_steps=10,
                seed=1729 + c_idx,
            )
            return res["action"]

        with AsyncRTCController(
            _infer_cb,
            adapter,
            control_hz=control_hz,
            replan_every_steps=replan_every_steps,
            initial_delay_steps=max(1, int(math.ceil(simulated_infer_ms / 1000.0 * 1.15 * control_hz))),
            mode=mode,
            rtc_config=rtc_cfg,
        ) as ctrl:
            q = np.zeros((active_dim,), dtype=np.float64)
            q[[6, 13]] = 0.04
            for k in range(steps):
                t_sec = k * dt
                tick_start = time.perf_counter()
                q = ctrl.step({"t_sec": t_sec, "state": q.copy()}, q.copy())
                remaining_sleep = dt - (time.perf_counter() - tick_start)
                if remaining_sleep > 0:
                    time.sleep(remaining_sleep)
            report[mode] = ctrl.diagnostics()

    return report


def _compose_hydra_cfg(config_dir: Path, overrides: list[str]) -> Any:
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base=None):
        return compose(config_name="train", overrides=overrides)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run a self-contained 30 Hz real-time simulation comparing sync_vanilla, sync_rtc, and async_rtc.",
    )
    parser.add_argument("--steps", type=int, default=90, help="Control ticks for --synthetic-demo")
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--simulated-infer-ms", type=float, default=160.0)
    parser.add_argument("--replan-every-steps", type=int, default=12)
    parser.add_argument("--initial-delay-steps", type=int, default=6)
    parser.add_argument("--mode", choices=("async_rtc", "sync_rtc", "sync_vanilla"), default="async_rtc")
    parser.add_argument("--guidance-mode", choices=("pgdm", "replacement"), default="pgdm")
    parser.add_argument("--schedule", choices=("exp", "linear", "cosine", "hard"), default="exp")
    parser.add_argument("--max-guidance-weight", type=float, default=5.0)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Fine-tuned checkpoint (.pt)")
    parser.add_argument("--stats", type=Path, default=None, help="Run dataset_stats.json")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Prepared Franka EEF16 or ARX5 Joint14 LeRobot dir")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to replay at real-time 30 Hz")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum episode frames to replay")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("overrides", nargs="*", help="Hydra config overrides (e.g. benchmark=franka_finetune space=wan_vae)")
    args = parser.parse_args()

    if args.synthetic_demo:
        report = _run_synthetic_realtime_benchmark(
            steps=args.steps,
            control_hz=args.control_hz,
            simulated_infer_ms=args.simulated_infer_ms,
            replan_every_steps=args.replan_every_steps,
            guidance_mode=args.guidance_mode,
        )
        text = json.dumps(report, indent=2)
        print(text)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n")
        return 0

    if args.checkpoint is None or args.stats is None or args.dataset_dir is None or not args.overrides:
        parser.error(
            "Pass either --synthetic-demo or (--checkpoint --stats --dataset-dir and Hydra overrides)."
        )

    import av
    import pyarrow.parquet as pq

    from vr4wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    cfg = _compose_hydra_cfg(ROOT / "configs", list(args.overrides))
    rtc_cfg = RTCConfig(
        guidance_mode=args.guidance_mode,
        schedule=args.schedule,
        max_guidance_weight=args.max_guidance_weight,
    )
    policy = RTCHydraPolicy(
        cfg,
        args.checkpoint,
        args.stats,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
        control_hz=args.control_hz,
        replan_every_steps=args.replan_every_steps,
        initial_delay_steps=args.initial_delay_steps,
        mode=args.mode,
        rtc_config=rtc_cfg,
    )

    info = json.loads((args.dataset_dir / "meta/info.json").read_text())
    ep_rows = {
        int(r["episode_index"]): r
        for line in (args.dataset_dir / "meta/episodes.jsonl").read_text().splitlines()
        if line
        for r in (json.loads(line),)
    }
    ep_meta = ep_rows[int(args.episode)]
    task_text = (ep_meta.get("tasks") or [""])[0]
    prompt = DEFAULT_PROMPT.format(task=task_text)
    chunk_idx = int(args.episode) // int(info["chunks_size"])
    table = pq.read_table(
        args.dataset_dir / info["data_path"].format(episode_chunk=chunk_idx, episode_index=int(args.episode))
    )
    states = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float64)
    total_frames = min(len(states), int(args.max_frames))

    frames_by_cam: dict[str, list[np.ndarray]] = {}
    for cam in ("head", "left", "right"):
        v_path = args.dataset_dir / info["video_path"].format(
            episode_chunk=chunk_idx,
            video_key=f"observation.images.{cam}",
            episode_index=int(args.episode),
        )
        decoded: list[np.ndarray] = []
        with av.open(str(v_path)) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx >= total_frames:
                    break
                decoded.append(frame.to_ndarray(format="rgb24"))
        frames_by_cam[cam] = decoded

    dt = 1.0 / float(args.control_hz)
    try:
        for idx in range(total_frames):
            t0 = time.perf_counter()
            policy.step(
                frames_by_cam["head"][idx],
                frames_by_cam["left"][idx],
                frames_by_cam["right"][idx],
                states[idx],
                prompt,
            )
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
        diag = policy.diagnostics()
    finally:
        policy.close()

    text = json.dumps({"mode": args.mode, "episode": int(args.episode), "diagnostics": diag}, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
