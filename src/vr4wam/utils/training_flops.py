# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Sample executed training graphs, then estimate cumulative dense-equivalent FLOPs.

Only matmul, convolution and attention arithmetic is counted (one MAC = 2 FLOPs).
This is not a hardware instruction counter or a wall-clock profiler.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

logger = logging.getLogger(__name__)
_VERSION = 1


class TrainingFlopCounter(TorchDispatchMode):
    """Use PyTorch's FLOP formulas without module hooks or extra model execution."""

    def __init__(self):
        super().__init__()
        from torch.utils.flop_counter import (
            flop_registry,
            sdpa_backward_flop,
            sdpa_flop,
        )

        self.formulas = dict(flop_registry)
        # PyTorch 2.7 includes CUDA SDPA but omits its equivalent CPU kernels.
        for name, formula in (
            ("_scaled_dot_product_flash_attention_for_cpu", sdpa_flop),
            (
                "_scaled_dot_product_flash_attention_for_cpu_backward",
                sdpa_backward_flop,
            ),
        ):
            op = getattr(torch.ops.aten, name, None)
            if op is not None:
                self.formulas[op] = formula
        self.phase = "forward"
        self.flops = Counter()
        self.operators = Counter()
        self.unsupported = Counter()
        self.errors = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # Model errors must still propagate. Only accounting errors are optional.
        output = func(*args, **kwargs)
        packet = func._overloadpacket
        name = str(packet)
        formula = self.formulas.get(packet)
        if formula is not None:
            try:
                count = int(formula(*args, **kwargs, out_val=output))
                self.flops[self.phase] += count
                self.operators[f"{self.phase}/{name}"] += count
            except Exception as exc:  # noqa: BLE001 - Optional telemetry must not abort a valid model op.
                self.errors[name] = f"{type(exc).__name__}: {exc}"
        elif func.namespace not in {
            "aten",
            "prim",
            "profiler",
            "c10d",
            "_c10d_functional",
            "_c10d_functional_autograd",
        } or name == "aten.linear" or any(
            part in name
            for part in (
                "attention",
                "convolution",
                "matmul",
                "addmm",
                "_mm",
                "_fused_moe",
            )
        ):
            self.unsupported[name] += 1
        return output


class TrainingFlops:
    """All ranks sample the same optimizer steps, including every microbatch.

    Sampled steps are globally summed once. Intervening steps reuse the latest
    global profile; this assumes a fixed-shape, stable training graph. Changing
    shapes/cache hit rates needs denser sampling, or profile_every=1.
    """

    def __init__(self, *, enabled=False, profile_steps=3, profile_every=1000):
        self.enabled = bool(enabled)
        self.profile_steps = max(1, int(profile_steps))
        self.profile_every = max(1, int(profile_every))
        self.start_step = 0
        self.step = 0
        self.total = 0.0
        self.measured = 0.0
        self.profiled_steps = 0
        self.estimated_steps = 0
        self.missing_steps = 0
        self.last_flops = None
        self.last_forward = None
        self.last_backward = None
        self.last_profile = {}
        self._session_steps = 0
        self._counter = None
        self._sampling = None
        self._counter_error = None

    @contextmanager
    def measure(self, completed_steps):
        if not self.enabled:
            yield
            return
        if self._sampling is None:
            self._sampling = (
                self._session_steps < self.profile_steps
                or (completed_steps + 1) % self.profile_every == 0
            )
            if self._sampling:
                try:
                    self._counter = TrainingFlopCounter()
                except Exception as exc:  # noqa: BLE001 - A missing counter backend must not stop training.
                    self._counter_error = f"{type(exc).__name__}: {exc}"
        if self._counter is not None:
            self._counter.phase = "forward"
        with self._counter if self._counter is not None else nullcontext():
            yield

    def backward(self):
        if self._counter is not None:
            self._counter.phase = "backward"

    def finish_step(self, step, *, reduce_sum, device):
        if not self.enabled:
            return
        self.step = int(step)
        if self._sampling:
            counter = self._counter
            valid = bool(
                counter is not None
                and not counter.errors
                and not counter.unsupported
                and sum(counter.flops.values()) > 0
            )
            values = torch.tensor(
                [
                    counter.flops["forward"] if counter else 0,
                    counter.flops["backward"] if counter else 0,
                    0 if valid else 1,
                ],
                dtype=torch.float64,
                device=device,
            )
            # Sum actual per-rank/per-microbatch work; never multiply by GA or
            # world size again. All ranks retain identical resumable totals.
            forward, backward, invalid_ranks = reduce_sum(
                values, reduction="sum"
            ).tolist()
            self.last_profile = {
                "step": self.step,
                "forward_flops_global": forward,
                "backward_flops_global": backward,
                "invalid_ranks": int(invalid_ranks),
                "operators_local": dict(counter.operators) if counter else {},
                "unsupported_local": dict(counter.unsupported) if counter else {},
                "errors_local": dict(counter.errors) if counter else {},
                "counter_error_local": self._counter_error,
            }
            if invalid_ranks:
                self.last_flops = self.last_forward = self.last_backward = None
                logger.warning(
                    "Training FLOPs unavailable at step %s: %s", step, self.last_profile
                )
            else:
                self.last_forward, self.last_backward = forward, backward
                self.last_flops = forward + backward
                self.profiled_steps += 1
                self.measured += self.last_flops
                logger.info(
                    "[compute] step=%d global training FLOPs=%.3e (forward=%.3e backward=%.3e)",
                    step,
                    self.last_flops,
                    forward,
                    backward,
                )
        elif self.last_flops is not None:
            self.estimated_steps += 1

        if self.last_flops is None:
            self.missing_steps += 1
        else:
            self.total += self.last_flops
        self._session_steps += 1
        self._counter = None
        self._sampling = None
        self._counter_error = None

    def metrics(self, action_loss=None):
        if not self.enabled:
            return {}
        payload = {
            "compute/profiled_steps": self.profiled_steps,
            "compute/estimated_steps": self.estimated_steps,
            "compute/unmeasured_steps": self.missing_steps,
            "compute/counting_start_step": self.start_step,
            "compute/available": int(self.last_flops is not None),
        }
        if self.last_flops is not None:
            payload.update(
                {
                    "compute/train_flops_per_step_estimate": self.last_flops,
                    "compute/forward_flops_per_step_estimate": self.last_forward,
                    "compute/backward_flops_per_step_estimate": self.last_backward,
                }
            )
        if self.missing_steps == 0 and self.last_flops is not None:
            payload["compute/segment_flops_estimate"] = self.total
            # An old resume has an unknown prefix: do not label a suffix as the
            # full training budget, or silently invent its historical FLOPs.
            if self.start_step == 0:
                payload["compute/cumulative_flops_estimate"] = self.total
                if action_loss is not None:
                    payload["compute/loss_action"] = float(action_loss)
        return payload

    def state_dict(self):
        return {
            "version": _VERSION,
            "step": self.step,
            "start_step": self.start_step,
            "total": self.total,
            "measured": self.measured,
            "profiled_steps": self.profiled_steps,
            "estimated_steps": self.estimated_steps,
            "missing_steps": self.missing_steps,
        }

    def restore(self, state, *, step):
        # Force a new profile after restart, even when the old totals survive.
        self.__init__(
            enabled=self.enabled,
            profile_steps=self.profile_steps,
            profile_every=self.profile_every,
        )
        self.start_step = self.step = int(step)
        if not self.enabled or not state:
            return
        try:
            if state["version"] != _VERSION or int(state["step"]) != step:
                raise ValueError("FLOPs checkpoint version/step mismatch")
            values = {
                key: int(state[key])
                for key in (
                    "start_step",
                    "profiled_steps",
                    "estimated_steps",
                    "missing_steps",
                )
            }
            if any(value < 0 for value in values.values()) or (
                values["start_step"]
                + values["profiled_steps"]
                + values["estimated_steps"]
                + values["missing_steps"]
                != step
            ):
                raise ValueError("FLOPs checkpoint has incomplete step coverage")
            total, measured = float(state["total"]), float(state["measured"])
            if not 0 <= measured <= total < float("inf"):
                raise ValueError("Invalid FLOPs total")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            logger.warning(
                "Cannot restore FLOPs history; counting from step %s: %s", step, exc
            )
            return
        for key, value in values.items():
            setattr(self, key, value)
        self.total, self.measured = total, measured

    def write_summary(self, output_dir):
        if not self.enabled:
            return
        payload = {
            "state": self.state_dict(),
            "torch_version": str(torch.__version__),
            "convention": "dense-equivalent matmul+conv+attention; MAC=2 FLOPs",
            "scope": "training_loss forward plus backward, including checkpoint recompute and online frozen encoders",
            "excludes": "elementwise/normalization/softmax, optimizer, communication, evaluation, IO, offline cache construction",
            "estimate": "latest globally summed sampled optimizer step; requires stable shapes/graph/cache usage",
            "profile_steps": self.profile_steps,
            "profile_every": self.profile_every,
            "last_profile": self.last_profile,
        }
        path = Path(output_dir) / "training_compute.json"
        try:
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n")
            temporary.replace(path)
        except OSError as exc:
            logger.warning("Could not write FLOPs summary: %s", exc)
