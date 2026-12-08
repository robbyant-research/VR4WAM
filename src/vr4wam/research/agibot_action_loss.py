# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Paired Monte Carlo evaluation of the original AgiBot action objective."""

from contextlib import contextmanager
import math
from unittest.mock import patch


@contextmanager
def action_randomness(model, seed):
    """Keep action draws identical despite teacher-dependent world RNG consumption."""
    import torch

    scheduler = model.train_action_scheduler
    original_noise = torch.randn_like
    original_time = scheduler.sample_training_t
    observed = {"noise_calls": 0, "time_calls": 0}

    @contextmanager
    def stream(value, device):
        device = torch.device(device)
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda" else []
        )
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(value)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(value)
            yield

    def noise_like(reference, *args, **kwargs):
        dimension = getattr(getattr(model, "action_expert", None), "action_dim", 26)
        if tuple(reference.shape) != (1, 32, dimension):
            return original_noise(reference, *args, **kwargs)
        observed["noise_calls"] += 1
        with stream(seed, reference.device):
            return original_noise(reference, *args, **kwargs)

    def sample_time(batch_size, device, dtype):
        observed["time_calls"] += 1
        with stream(seed + 1, device):
            timestep = original_time(batch_size, device, dtype)
        observed["timestep"] = float(timestep.item())
        observed["weight"] = float(scheduler.training_weight(timestep).item())
        return timestep

    with patch.object(torch, "randn_like", new=noise_like), patch.object(
        scheduler, "sample_training_t", new=sample_time
    ):
        yield observed
    if observed["noise_calls"] != 1 or observed["time_calls"] != 1:
        raise ValueError(f"Expected exactly one original action noise/time draw: {observed}")


def evaluate_window(model, sample, window, *, mc_samples, seed=1729):
    import torch
    from torch.utils.data import default_collate

    from vr4wam.research.agibot_validation import _seed_sample, fixed_seed

    if type(mc_samples) is not int or mc_samples < 1:
        raise ValueError("mc_samples must be a positive integer")
    dimension = getattr(getattr(model, "action_expert", None), "action_dim", 26)
    if tuple(sample["action"].shape) != (32, dimension) or bool(sample["action_is_pad"].any()):
        raise ValueError("FM diagnostics require a complete action window matching the model")
    if (getattr(model, "proprio_interface", None) is None
            and sample.get("action_dim_is_pad") is not None and bool(sample["action_dim_is_pad"].any())):
        raise ValueError("Unexpected padded action dimensions")
    batch = default_collate([sample])
    draws = []
    for draw in range(mc_samples):
        identity = (window.dataset, window.episode_index, window.frame_start, draw)
        _seed_sample(fixed_seed(seed, "fm_world", *identity))
        with torch.no_grad(), action_randomness(model, fixed_seed(seed, "fm_action", *identity)) as rng:
            # Use the model's time sampling, targets, masks, reduction and weights.
            total, metrics = model.training_loss(batch)
            loss = float(metrics["loss_action"])
            del total, metrics
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Invalid original action loss: {loss}")
        draws.append({"draw": draw, "loss_action": loss,
                      "timestep": rng["timestep"], "weight": rng["weight"]})
    return {"dataset": window.dataset, "episode_index": window.episode_index,
            "start_frame": window.frame_start, "draws": draws,
            "loss_action": sum(row["loss_action"] for row in draws) / mc_samples}
