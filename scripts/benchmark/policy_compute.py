#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Training and inference compute of world-action policies, with every visual encoder included.

FLOPs use the trainer's counter (``vr4wam.utils.training_flops.TrainingFlopCounter``): dense-equivalent
matmul / convolution / attention arithmetic, one MAC = 2 FLOPs, read from PyTorch's formulas. Stages are
separated by wrapping model methods on the instance; nested calls are charged to the innermost stage.

Subcommands (each takes a JSON list of entries and writes one JSON report; an entry that fails is recorded
with its error and the next one runs):

* ``train-step``: one forward and backward on real training windows (batch ``--batch``), every encoder run
  online (no cache attached), FLOPs split into each encoder's forward and the policy's forward/backward.
  Per update = per window x the run's global batch. AgiBot entries also count one inference call on the same
  window, and every entry records the dataset's window/episode/frame counts.
* ``robotwin-policy``: the RoboTwin eval policy (``benchmarks/robotwin/vr4wam_policy/deploy_policy.py``
  ``get_model`` with the paper's eval arguments) on a three-camera observation; one FLOP-counted call by stage,
  warm-up, timed end-to-end calls without instrumentation, then instrumented calls for per-stage latency.
* ``libero-policy``: the same for the LIBERO eval worker (``benchmarks/libero/eval_libero_single.py``).
* ``fusion-check``: load a RoboTwin composition checkpoint through the eval path and compare it with
  training: weights, action loss on training windows with cached versus online states, and how much each
  space's current state moves the action.

Stage names: ``text`` (T5 prompt), ``encoder/<space>`` (teacher plus PCA, or the Wan VAE), ``world`` (state
pre-processing, world prefill and KV cache), ``action`` (each action denoising step and scheduler update),
``other`` (input conversion, proprio, normalization, transfers).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import json
import platform
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
for _path in (REPO / "benchmarks/libero", REPO / "benchmarks", REPO, REPO / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

DEPLOY_POLICY = REPO / "benchmarks/robotwin/vr4wam_policy/deploy_policy.py"
INSTRUCTION = "Pick up the bottle and place it on the coaster."
# The RoboTwin evaluation settings of the paper (the defaults of configs/sim_robotwin.yaml).
ROBOTWIN_EVAL = {"action_horizon": 32, "replan_steps": 24, "num_inference_steps": 10,
                 "image_preprocess_mode": "train_equivalent", "seed": 42}
CAMERA_SHAPES = {"Large_D435": (480, 640), "D435": (240, 320)}


# ---------------------------------------------------------------------------------------------------------
# Stage instrumentation
# ---------------------------------------------------------------------------------------------------------
def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StageMeter:
    """Wrap model methods so time and FLOPs land in named stages; nested calls go to the innermost one."""

    def __init__(self, *, timing: bool = False, counter=None):
        self.timing = bool(timing)
        self.counter = counter
        self.seconds = defaultdict(float)
        self.calls = Counter()
        self._stack: list[dict] = []
        self._patched: list[tuple] = []

    def wrap(self, owner, attribute: str, stage: str) -> bool:
        if owner is None or not hasattr(owner, attribute):
            return False
        original = getattr(owner, attribute)
        if not callable(original):
            return False
        had_instance = attribute in getattr(owner, "__dict__", {})
        meter = self

        def wrapper(*args, **kwargs):
            frame = {"child": 0.0}
            parent = meter.counter.phase if meter.counter is not None else None
            if meter.counter is not None:
                meter.counter.phase = stage
            if meter.timing:
                _sync()
            start = time.perf_counter()
            meter._stack.append(frame)
            try:
                return original(*args, **kwargs)
            finally:
                meter._stack.pop()
                if meter.timing:
                    _sync()
                elapsed = time.perf_counter() - start
                meter.seconds[stage] += elapsed - frame["child"]
                if meter._stack:
                    meter._stack[-1]["child"] += elapsed
                meter.calls[stage] += 1
                if meter.counter is not None:
                    meter.counter.phase = parent

        object.__setattr__(owner, attribute, wrapper)
        self._patched.append((owner, attribute, had_instance, original))
        return True

    def restore(self) -> None:
        for owner, attribute, had_instance, original in reversed(self._patched):
            if had_instance:
                object.__setattr__(owner, attribute, original)
            else:
                object.__delattr__(owner, attribute)
        self._patched.clear()

    def reset(self) -> None:
        self.seconds.clear()
        self.calls.clear()


def space_names(model) -> list[str]:
    names = getattr(model, "space_names", None)
    return [str(name) for name in names] if names else []


def install_inference_stages(meter: StageMeter, model) -> list[str]:
    """Inference stages of the four model families (see the module docstring)."""
    installed = []

    def add(owner, attribute, stage):
        if meter.wrap(owner, attribute, stage):
            installed.append(f"{stage}:{type(owner).__name__}.{attribute}")

    add(model, "encode_prompt", "text")
    add(getattr(model, "vae", None), "encode", "encoder/wan_vae")
    profile = getattr(model, "state_profile_name", None)
    add(model, "_encode_current_dino", f"encoder/{profile or 'state'}")
    for name, space in zip(space_names(model), getattr(model, "_frozen_spaces", None) or []):
        if space is not None and name != "wan_vae":
            add(space, "current", f"encoder/{name}")
    for attribute in ("_rollout_action_condition_state", "_world_pre", "_dino_only_pre", "_forcing_look_ahead",
                      "_prefill_action_world"):
        add(model, attribute, "world")
    add(getattr(model, "video_expert", None), "pre_dit", "world")
    for attribute in ("prefill_video_cache", "prefill_video_cache_layered", "prefill_video_cache_with_expert"):
        add(getattr(model, "mot", None), attribute, "world")
    for attribute in ("_predict_action_noise_with_cache", "_step_action"):
        add(model, attribute, "action")
    return installed


def install_training_stages(meter: StageMeter, model) -> list[str]:
    """Training: only encoder forwards are separated; everything else is the policy."""
    installed = []

    def add(owner, attribute, stage):
        if meter.wrap(owner, attribute, stage):
            installed.append(f"{stage}:{type(owner).__name__}.{attribute}")

    add(getattr(model, "vae", None), "encode", "encoder/wan_vae")
    profile = getattr(model, "state_profile_name", None)
    add(model, "_state_target", f"encoder/{profile or 'state'}")
    for name, space in zip(space_names(model), getattr(model, "_frozen_spaces", None) or []):
        if space is not None and name != "wan_vae":
            add(space, "targets", f"encoder/{name}")
    return installed


def count_flops(function, stage_installer=None, model=None, default_stage="other"):
    """Run ``function`` once under the FLOP counter; returns (result, report)."""
    from vr4wam.utils.training_flops import TrainingFlopCounter

    counter = TrainingFlopCounter()
    counter.phase = default_stage
    meter = StageMeter(counter=counter)
    installed = stage_installer(meter, model) if stage_installer else []
    try:
        with counter:
            result = function(counter)
    finally:
        meter.restore()
    flops = {stage: int(value) for stage, value in counter.flops.items()}
    report = {
        "flops_by_stage": dict(sorted(flops.items())),
        "flops_total": int(sum(flops.values())),
        "unsupported_ops": dict(counter.unsupported),
        "formula_errors": dict(counter.errors),
        "stage_hooks": installed,
        "top_operators": dict(counter.operators.most_common(12)),
    }
    return result, report


def summarize_ms(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"median_ms": statistics.median(ordered), "mean_ms": statistics.fmean(ordered),
            "p90_ms": ordered[min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))],
            "min_ms": ordered[0], "max_ms": ordered[-1], "n": len(ordered)}


def measure_call(function, model, *, warmup: int, repeats: int, staged: int, device) -> dict:
    """FLOPs by stage (one call), plain end-to-end latency, then instrumented per-stage latency."""
    for _ in range(warmup):
        function()
    _sync()
    _, flops = count_flops(lambda counter: function(), install_inference_stages, model)
    torch.cuda.reset_peak_memory_stats(device)
    end_to_end = []
    for _ in range(repeats):
        _sync()
        start = time.perf_counter()
        function()
        _sync()
        end_to_end.append((time.perf_counter() - start) * 1e3)
    peak = torch.cuda.max_memory_allocated(device)
    meter = StageMeter(timing=True)
    install_inference_stages(meter, model)
    per_call = defaultdict(list)
    totals = []
    try:
        for _ in range(staged):
            meter.reset()
            _sync()
            start = time.perf_counter()
            function()
            _sync()
            total = (time.perf_counter() - start) * 1e3
            totals.append(total)
            staged_ms = {stage: seconds * 1e3 for stage, seconds in meter.seconds.items()}
            staged_ms["other"] = total - sum(staged_ms.values())
            for stage, value in staged_ms.items():
                per_call[stage].append(value)
    finally:
        meter.restore()
    return {
        "flops": flops,
        "latency_end_to_end": summarize_ms(end_to_end),
        "latency_instrumented_total": summarize_ms(totals),
        "latency_by_stage_median_ms": {stage: statistics.median(values) for stage, values in sorted(per_call.items())},
        "stage_calls_per_policy_call": {stage: count / max(staged, 1) for stage, count in sorted(meter.calls.items())},
        "peak_memory_gib": peak / 1024**3,
    }


def parameter_counts(model) -> dict:
    groups = {name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()}
    teachers = {}
    for name, space in zip(space_names(model), getattr(model, "_frozen_spaces", None) or []):
        teacher = getattr(space, "_teacher", None)
        if isinstance(teacher, torch.nn.Module):
            teachers[name] = sum(p.numel() for p in teacher.parameters())
    attached = getattr(model, "_attached_state_teacher", None)
    if callable(attached):
        try:
            teacher = attached()
        except Exception:  # noqa: BLE001 - optional bookkeeping
            teacher = None
        if isinstance(teacher, torch.nn.Module):
            teachers[str(getattr(model, "state_profile_name", "state"))] = sum(p.numel() for p in teacher.parameters())
    return {"by_child": {k: v for k, v in sorted(groups.items(), key=lambda kv: -kv[1]) if v},
            "teachers": teachers, "total_registered": sum(p.numel() for p in model.parameters())}


def environment() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "hostname": platform.node()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        try:
            import subprocess

            info["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, check=False).stdout.strip().splitlines()[0]
        except Exception:  # noqa: BLE001
            info["driver"] = None
    return info


def free(*objects) -> None:
    for item in objects:
        del item
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------
# RoboTwin eval policy
# ---------------------------------------------------------------------------------------------------------
def load_deploy_policy():
    spec = importlib.util.spec_from_file_location("vr4wam_robotwin_deploy_policy", DEPLOY_POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def robotwin_observation(camera_type: str = "Large_D435", seed: int = 0) -> dict:
    """A raw RoboTwin observation as the vendored simulator returns it (three RGB cameras, EEF and joints)."""
    height, width = CAMERA_SHAPES[camera_type]
    rng = np.random.default_rng(seed)

    def pose():
        quaternion = rng.normal(size=4)
        quaternion /= np.linalg.norm(quaternion)
        return [*rng.normal(scale=0.1, size=3).tolist(), *quaternion.tolist()]

    return {
        "observation": {camera: {"rgb": rng.integers(0, 256, (height, width, 3), dtype=np.uint8)}
                        for camera in ("head_camera", "left_camera", "right_camera")},
        "endpose": {"left_endpose": pose(), "left_gripper": 0.5, "right_endpose": pose(), "right_gripper": 0.5},
        "joint_action": {"vector": rng.normal(scale=0.1, size=14).astype(np.float32)},
    }


def robotwin_usr_args(entry: dict) -> dict:
    return {"sim_cfg_name": "sim_robotwin.yaml", "sim_overrides": json.dumps(list(entry["overrides"])),
            "ckpt_setting": entry["checkpoint"], "dataset_stats_path": entry["stats"], "device": "cuda",
            "mixed_precision": "bf16", "timing_enabled": False, **ROBOTWIN_EVAL}


def robotwin_policy(entry: dict, args) -> dict:
    deploy = load_deploy_policy()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    policy = deploy.get_model(robotwin_usr_args(entry))
    load_seconds = time.perf_counter() - begin
    load_peak = torch.cuda.max_memory_allocated(device)
    observation = robotwin_observation(entry.get("camera_type", "Large_D435"))

    def call():
        return policy._infer_action_chunk(observation, INSTRUCTION)

    result = measure_call(call, policy.model, warmup=args.warmup, repeats=args.repeats,
                          staged=args.staged, device=device)
    action = call()
    result.update({
        "benchmark": "robotwin", "model_class": type(policy.model).__name__,
        "weights": "trained checkpoint" if entry.get("checkpoint") else "construction",
        "eval_arguments": robotwin_usr_args(entry), "action_chunk_shape": list(np.asarray(action).shape),
        "load_seconds": load_seconds, "peak_memory_after_load_gib": load_peak / 1024**3,
        "parameters": parameter_counts(policy.model),
    })
    free(policy)
    return result


# ---------------------------------------------------------------------------------------------------------
# LIBERO eval worker
# ---------------------------------------------------------------------------------------------------------
def libero_policy(entry: dict, args) -> dict:
    from hydra.utils import instantiate

    import eval_libero_single as worker
    from benchmarks.libero.eval_contracts import processor_action_key, validate_model_dataset_stats_contract
    from benchmarks.libero.libero_utils import LIBERO_ENV_RESOLUTION
    from vr4wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from vr4wam.research.multiview import maybe_attach_multiview

    device = torch.device("cuda")
    cfg = compose_libero_eval(entry["eval_overrides"])
    torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=str(device))
    maybe_attach_multiview(model, cfg)
    if entry.get("checkpoint"):
        worker._load_model_checkpoint(model, str(entry["checkpoint"]))
    model = model.to(device).eval()
    load_seconds = time.perf_counter() - begin
    load_peak = torch.cuda.max_memory_allocated(device)
    stats = load_dataset_stats_from_json(str(entry["stats"]))
    processor = instantiate(cfg.data.train.processor).eval()
    validate_model_dataset_stats_contract(model, stats, action_key=processor_action_key(processor))
    processor.set_normalizer_from_stats(stats)
    action_horizon = int(cfg.EVALUATION.get("action_horizon") or int(cfg.data.train.num_frames) - 1)
    input_h, input_w = (int(v) for v in cfg.data.train.get("video_size", [224, 224]))
    observation = synthetic_libero_observation(np.random.default_rng(0), LIBERO_ENV_RESOLUTION)

    def call():
        return worker._predict_action_chunk(
            observation, INSTRUCTION, model, processor, cfg, action_horizon=action_horizon,
            input_w=input_w, input_h=input_h, model_device=str(device),
        )

    result = measure_call(call, model, warmup=args.warmup, repeats=args.repeats, staged=args.staged, device=device)
    num_steps = cfg.EVALUATION.get("num_inference_steps") or cfg.get("eval_num_inference_steps", 20)
    result.update({
        "benchmark": "libero", "model_class": type(model).__name__,
        "weights": "trained checkpoint" if entry.get("checkpoint") else
                   "construction (structure-identical; FLOPs and latency do not depend on values)",
        "eval_overrides": list(entry["eval_overrides"]), "num_inference_steps": int(num_steps),
        "action_horizon": action_horizon, "input_hw": [input_h, input_w],
        "load_seconds": load_seconds, "peak_memory_after_load_gib": load_peak / 1024**3,
        "parameters": parameter_counts(model),
    })
    free(model, processor)
    return result


def compose_libero_eval(overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base=None, config_dir=str(REPO / "configs")):
        return compose(config_name="sim_libero", overrides=list(overrides))


def synthetic_libero_observation(rng, resolution):
    """Raw LIBERO env observation: two uint8 cameras at the env resolution plus robot state."""
    quat = rng.normal(size=4)
    quat /= np.linalg.norm(quat)
    return {
        "agentview_image": rng.integers(0, 256, (resolution, resolution, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": rng.integers(0, 256, (resolution, resolution, 3), dtype=np.uint8),
        "robot0_eef_pos": rng.normal(scale=0.1, size=3).astype(np.float64),
        "robot0_eef_quat": quat.astype(np.float64),
        "robot0_gripper_qpos": np.array([0.02, -0.02], dtype=np.float64),
    }


# ---------------------------------------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------------------------------------
def compose_train(overrides):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=list(overrides))
    OmegaConf.set_struct(cfg, False)
    return cfg


def dataset_counts(dataset) -> dict:
    counts = {"windows": len(dataset)}
    source = getattr(dataset, "lerobot_dataset", None)
    manifest = getattr(source, "manifest", None)
    if isinstance(manifest, dict) and "totals" in manifest:
        counts["manifest_totals"] = manifest["totals"]
    multi = getattr(source, "multi_dataset", None)
    for attribute in ("num_frames", "num_episodes"):
        value = getattr(multi, attribute, None)
        if isinstance(value, int):
            counts[attribute] = value
    return counts


def _training_batch(dataset, indices):
    from torch.utils.data import default_collate

    return default_collate([dataset[index] for index in indices])


def _filter_kwargs(function, kwargs):
    parameters = inspect.signature(function).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in parameters}


def train_step(entry: dict, args) -> dict:
    from hydra.utils import instantiate

    from vr4wam.runtime import build_datasets
    from vr4wam.training_scope import apply_train_mode
    from vr4wam.utils import misc
    from vr4wam.utils.pytorch_utils import set_global_seed

    cfg = compose_train(entry["overrides"])
    work = Path(args.output).parent / f"work_{entry['label']}"
    work.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(str(work))
    begin = time.perf_counter()
    train, val = build_datasets(cfg.data)
    report = {"benchmark": entry["benchmark"], "dataset_seconds": time.perf_counter() - begin,
              "counts": {"train": dataset_counts(train)}}
    if val is not train:
        report["counts"]["validation"] = dataset_counts(val)
    set_global_seed(42)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    apply_train_mode(model, str(cfg.get("train_scope", "dit") or "dit"))
    prepare = getattr(model, "prepare_training_dataset", None)
    if callable(prepare):
        try:
            prepare(train, cfg.data.train)
        except Exception as exc:  # noqa: BLE001 - recorded; online targets do not need it
            report["prepare_training_dataset_error"] = f"{type(exc).__name__}: {exc}"
    spaces = [space for space in getattr(model, "_frozen_spaces", None) or [] if space is not None]
    report["space_target_modes"] = {str(getattr(space.profile, "name", "?")): getattr(space, "target_mode", None)
                                    for space in spaces}
    if any(getattr(space, "target_mode", "online") != "online" for space in spaces):
        # A space that reads its projected cache by row needs the dataset's actual index in each sample.
        train.enable_video_latent_cache_index()
    report["model_class"] = type(model).__name__
    report["space_names"] = space_names(model)
    report["state_profile"] = getattr(model, "state_profile_name", None)
    report["parameters"] = parameter_counts(model)
    starts = [len(train) // 7, len(train) // 2]
    measured = {}
    for batch_size in sorted({1, args.batch}):
        indices = [(starts[0] + 977 * i) % len(train) for i in range(batch_size)]
        batch = _training_batch(train, indices)
        model.zero_grad(set_to_none=True)

        def step(counter):
            torch.manual_seed(1729)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, metrics = model.training_loss(batch)
            counter.phase = "backward"
            loss.backward()
            return float(loss.detach()), {k: float(v) for k, v in metrics.items()}

        (loss, metrics), flops = count_flops(step, install_training_stages, model, default_stage="policy_forward")
        model.zero_grad(set_to_none=True)
        stages = flops["flops_by_stage"]
        encoders = {k: v for k, v in stages.items() if k.startswith("encoder/")}
        measured[str(batch_size)] = {
            "indices": indices, "loss": loss, "metrics": metrics, "flops": flops,
            "per_window": {
                "policy_forward": stages.get("policy_forward", 0) / batch_size,
                "policy_backward": stages.get("backward", 0) / batch_size,
                "policy_total": (stages.get("policy_forward", 0) + stages.get("backward", 0)) / batch_size,
                "encoders": {k: v / batch_size for k, v in encoders.items()},
            },
        }
    report["step"] = measured
    one = measured["1"]["per_window"]
    report["per_window"] = one
    if args.batch > 1:
        many = measured[str(args.batch)]["per_window"]
        report["batch_linearity_policy"] = many["policy_total"] / max(one["policy_total"], 1)
    report["global_batch"] = int(entry.get("global_batch", 128))
    report["per_update"] = {
        "policy": one["policy_total"] * report["global_batch"],
        "encoders_if_online": {k: v * report["global_batch"] for k, v in one["encoders"].items()},
    }
    if entry["benchmark"] == "agibot":
        report["inference"] = agibot_inference(model, train[starts[1]])
    free(model, train, val)
    return report


def agibot_inference(model, sample) -> dict:
    """One policy call on an AgiBot window, cached prompt context as AgiBot validation does."""
    model.eval()
    kwargs = {
        "prompt": None, "input_image": sample["video"][:, 0], "action_horizon": 32,
        "num_video_frames": int(sample["video"].shape[1]), "proprio": sample["proprio"][0],
        "context": sample["context"], "context_mask": sample["context_mask"], "num_inference_steps": 10,
        "seed": 42, "predictive_video_seed": 1729, "rand_device": "cpu",
    }
    if getattr(model, "proprio_interface", None) and "action_dim_is_pad" in sample:
        kwargs["active_action_mask"] = ~sample["action_dim_is_pad"].bool()
    kwargs = _filter_kwargs(model.infer_action, kwargs)

    def call(counter=None):
        with torch.no_grad():
            return model.infer_action(**kwargs)

    for _ in range(2):
        call()
    _, flops = count_flops(call, install_inference_stages, model)
    flops["note"] = "prompt context precomputed (no T5), as in AgiBot validation; ten action steps"
    return flops


# ---------------------------------------------------------------------------------------------------------
# Fusion eval/training consistency check (RoboTwin C2R composition checkpoints)
# ---------------------------------------------------------------------------------------------------------
def fusion_check(entry: dict, args) -> dict:
    from hydra.utils import instantiate

    from vr4wam.research.representation.composition_projected_cache import attach_composition_projected_cache
    from vr4wam.utils import misc

    deploy = load_deploy_policy()
    policy = deploy.get_model(robotwin_usr_args(entry))
    model = policy.model
    report = {"model_class": type(model).__name__, "space_names": space_names(model)}

    # 1. Weights: the eval-loaded MoT and proprio encoder equal the checkpoint tensors.
    payload = torch.load(entry["checkpoint"], map_location="cpu")
    mismatched, missing = [], []
    for group, module in (("mot", model.mot), ("proprio_encoder", getattr(model, "proprio_encoder", None))):
        if module is None or group not in payload:
            continue
        state = module.state_dict()
        for key, value in payload[group].items():
            if key not in state:
                missing.append(f"{group}.{key}")
            elif not torch.equal(state[key].detach().cpu(), value):
                mismatched.append(f"{group}.{key}")
    report["weights"] = {"tensors_checked": sum(len(payload[g]) for g in ("mot", "proprio_encoder") if g in payload),
                         "missing_in_model": missing[:20], "unequal": mismatched[:20],
                         "equal": not missing and not mismatched, "checkpoint_step": payload.get("step")}
    del payload
    gc.collect()

    # 2. Action loss on training windows: cached states (training) versus online states (teachers as at eval).
    cfg = compose_train([*entry["overrides"], *entry.get("cache_overrides", [])])
    work = Path(args.output).parent / f"work_{entry['label']}"
    work.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(str(work))
    dataset = instantiate(cfg.data.train)
    wrapped = attach_composition_projected_cache(model, dataset, cfg)
    prepare = getattr(model, "prepare_training_dataset", None)
    if callable(prepare):
        try:
            prepare(wrapped, cfg.data.train)
        except Exception as exc:  # noqa: BLE001 - recorded; the loss comparison may still run
            report["prepare_training_dataset_error"] = f"{type(exc).__name__}: {exc}"
    count = int(entry.get("windows", 32))
    step = max(1, len(dataset) // count)
    rows = []
    for n in range(count):
        index = n * step
        pair = {}
        for name, source in (("cached", wrapped), ("online", dataset)):
            batch = _training_batch(source, [index])
            torch.manual_seed(1729 + n)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, metrics = model.training_loss(batch)
            pair[name] = {k: float(v) for k, v in metrics.items() if "loss" in k}
        rows.append({"index": index, **pair})
    def mean(name, key):
        values = [row[name].get(key) for row in rows if row[name].get(key) is not None]
        return statistics.fmean(values) if values else None
    keys = sorted(set(rows[0]["cached"]) & set(rows[0]["online"]))
    report["training_loss_windows"] = {
        "windows": count, "mean": {key: {"cached": mean("cached", key), "online": mean("online", key)} for key in keys},
        "rows": rows,
    }

    # 3. Inference sensitivity: perturb one space's current state at a time.
    observation = robotwin_observation(entry.get("camera_type", "Large_D435"))
    reference = policy._infer_action_chunk(observation, INSTRUCTION)
    sensitivity = {}
    for name, space in zip(space_names(model), getattr(model, "_frozen_spaces", None) or []):
        if space is None or name == "wan_vae":
            continue
        original = space.current
        for label, transform in (("zero", lambda s: torch.zeros_like(s)),
                                 ("noise_0.5std", lambda s: s + 0.5 * s.float().std() * torch.randn_like(s.float()).to(s.dtype))):
            def changed(*a, _o=original, _t=transform, **k):
                return _t(_o(*a, **k))
            object.__setattr__(space, "current", changed)
            try:
                torch.manual_seed(7)
                moved = policy._infer_action_chunk(observation, INSTRUCTION)
            finally:
                object.__delattr__(space, "current")
            delta = np.asarray(moved, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
            sensitivity[f"{name}/{label}"] = {
                "action_relative_l2": float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12)),
                "action_max_abs": float(np.abs(delta).max()),
            }
    report["inference_sensitivity"] = sensitivity
    free(policy, dataset, wrapped)
    return report


# ---------------------------------------------------------------------------------------------------------
COMMANDS = {"train-step": train_step, "robotwin-policy": robotwin_policy, "libero-policy": libero_policy,
            "fusion-check": fusion_check}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=tuple(COMMANDS))
    parser.add_argument("--spec", type=Path, required=True, help="JSON list of entries with unique labels")
    parser.add_argument("--only", nargs="*", help="Run only these labels")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--staged", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2, help="train-step: a second batch size for linearity")
    args = parser.parse_args(argv)
    entries = json.loads(args.spec.read_text())
    labels = [entry["label"] for entry in entries]
    if len(set(labels)) != len(labels):
        raise ValueError("Spec labels must be unique.")
    if args.only:
        entries = [entry for entry in entries if entry["label"] in set(args.only)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"command": args.command, "environment": environment(), "argv": sys.argv[1:],
              "settings": {"warmup": args.warmup, "repeats": args.repeats, "staged": args.staged,
                           "batch": args.batch, "dtype": "bfloat16", "batch_size_inference": 1},
              "results": {}}
    for entry in entries:
        label = entry["label"]
        started = time.perf_counter()
        try:
            result = COMMANDS[args.command](entry, args)
            result["status"] = "passed"
        except Exception as exc:  # noqa: BLE001 - record and continue with the next entry
            result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                      "traceback": traceback.format_exc()[-4000:]}
            free()
        result["entry"] = entry
        result["wall_seconds"] = time.perf_counter() - started
        report["results"][label] = result
        args.output.write_text(json.dumps(report, indent=1, default=str) + "\n")
        print(json.dumps({"label": label, "status": result["status"], "wall_seconds": result["wall_seconds"],
                          **({"error": result["error"]} if result["status"] == "failed" else {})}), flush=True)
    report["status"] = "passed" if all(r["status"] == "passed" for r in report["results"].values()) else "partial"
    args.output.write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
