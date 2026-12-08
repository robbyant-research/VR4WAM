# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Vectorized (env-parallel) LIBERO evaluation worker (env_num=N path).

This is the ``EVALUATION.env_num > 1`` companion to the serial ``eval_libero_single.py``.
It runs **N LIBERO env instances for ONE task** inside a single worker via
``SubprocVectorEnv`` and steps all of them in lockstep ("synchronized vectorized
rollout"): all N envs reset together, all wait ``num_steps_wait``, then they replan on a
single shared ``replan_steps`` cadence; only early-finishers drop out (are masked) while
the rest keep going. Per-env success counting is designed to be SERIAL-EQUIVALENT to N
independent serial ``run_single_episode`` calls — each sub-env is re-seeded to the same
``cfg.seed`` as serial (see ``run_vectorized_task``), inference is per-env looped with the
same fixed seed, and the lockstep cadence makes each env's shared global ``t`` match
serial's per-episode ``t``. Two known differences from byte-for-byte serial remain and are
covered by a parity check against the serial path: (1) with ``use_action_ensembler=true`` the per-env
ensembler is created once per group rather than once per episode (still equivalent under
lockstep, but verify); (2) serial runs all trials on ONE long-lived env so its MuJoCo RNG
advances across trials, whereas sub-envs are independent — set_init_state restores the full
sim state, so aggregate SR should match, but individual trials are not guaranteed bit-equal.

INFERENCE IS LOOPED PER ENV, NOT GPU-BATCHED — and here is exactly why.
--------------------------------------------------------------------------
The baseline ``VR4WAM.infer_action`` (``src/vr4wam/models/wan22/vr4wam.py``) is
hard-coded batch-1:

  * ``input_image`` is rejected unless ``input_image.shape[0] == 1``
    (vr4wam.py:930) and ``_encode_input_image_latents_tensor`` asserts the same
    (vr4wam.py:257);
  * ``proprio`` is accepted only as ``[D]`` / ``[1, D]`` (vr4wam.py:944);
  * the action latents are allocated ``torch.randn((1, action_horizon, action_dim))``
    (vr4wam.py:953) and the return indexes ``latents_action[0]`` -> ``[T, D]``
    (vr4wam.py:1047).

The *internals* (``video_expert.pre_dit`` / ``action_dit.pre_dit`` /
``mot.prefill_video_cache`` / scheduler ``.step`` / VAE ``.encode``) are all batch-generic,
so true ``[N, ...]`` batching *would* be correct — but unlocking it requires editing the
baseline ``wan22/`` model code (generalize the two ``shape[0] == 1`` asserts to ``>= 1``,
allocate ``latents_action`` with ``B = N``, broadcast context, return ``latents_action[:]``).
To keep the baseline ``wan22/`` code unchanged, we therefore **fall back to
env-parallel-with-looped-inference**: stack nothing into the model, instead call the
EXISTING batch-1 ``infer_action`` once per active env inside a Python ``for`` loop
(``_predict_action_chunk_batched`` below). The win is the env side — N MuJoCo sims step /
render concurrently and reset/setup is amortized across N trials — while inference stays a
per-env loop that is bit-equivalent to the serial path (same fixed seed, same inputs ->
same ``[T, D]`` chunk).

If the baseline ever gains a batched ``infer_action``, flip ``EVALUATION.vectorized_batch_infer``
to true and replace the body of ``_predict_action_chunk_batched`` with a single stacked
``infer_action`` call — no other routing changes are needed. The flag is read and asserted
false here so the constraint is explicit and self-documenting.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig
from tqdm import tqdm

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Reuse ALL normalization-contract-critical helpers from the serial worker verbatim — do
# NOT reimplement obs->input / denorm / gripper post-processing here (divergence silently
# shifts dynamics). The serial file is the source of truth and stays UNTOUCHED.
#
# NOTE: we deliberately do NOT import the serial skip-render helpers
# (_set_camera_observables_active / _fresh_obs_if_skipping). They reach into a SINGLE
# robosuite env's Python internals (env.env / env._observables / env._get_observations /
# env.modify_observable), which on a SubprocVectorEnv live inside separate worker PROCESSES
# and are unreachable from the parent: BaseVectorEnv.__getattribute__ only proxies
# GYM_RESERVED_KEYS (metadata/reward_range/spec/action_space/observation_space) and the
# worker RPC exposes only step/reset/seed/getattr/setattr/check_success/get_sim_state/
# set_init_state — there is NO generic method-call command. So skip-render is *impossible*
# to dispatch per sub-env; we force it OFF on this path (see run_vectorized_task).
import inspect  # noqa: E402

from benchmarks.libero.eval_libero_single import (  # noqa: E402
    NumpyEncoder,
    _denormalize_action,
    _get_max_steps,
    _get_num_video_frames,
    _load_model_checkpoint,
    _log_fusion_condition_mode,
    _log_predictive_readout_mode,
    _mixed_precision_to_model_dtype,
    _obs_to_model_input,
    _fusion_condition_kwargs,
    _predictive_readout_kwargs,
    _resolve_dataset_stats_path,
    _resolve_eval_device,
)
from benchmarks.libero.eval_runtime import load_task_init_states  # noqa: E402
from benchmarks.libero.libero_utils import (  # noqa: E402
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    save_rollout_video,
)
from vr4wam.datasets.lerobot.processors.vr4wam_processor import VR4WAMProcessor  # noqa: E402
from vr4wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT  # noqa: E402
from vr4wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from vr4wam.utils.model_input import observation_input_dtype  # noqa: E402
from vr4wam.utils.pytorch_utils import set_global_seed  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from action_ensembler import ActionEnsembler  # noqa: E402

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ---------------------------------------------------------------------------
# SubprocVectorEnv thin helpers
#
# LIBERO's SubprocVectorEnv (tianshou-derived) vector methods accept an optional `id`
# list to address a SUBSET of sub-envs. We always pass actions/states for ALL N sub-envs
# every step (sending a dummy no-op to already-done envs) and mask their results, rather
# than shrinking the id list — shrinking risks desyncing the vector env, and per-env
# camera-observable toggling already has to be issued per sub-env anyway. These wrappers
# normalize the "vector vs single" return shape so callers always get a length-N list.
# ---------------------------------------------------------------------------


def _vec_reset(env, env_num: int):
    """Reset all N sub-envs; returns a length-N list of obs dicts."""
    out = env.reset()
    return _as_env_list(out, env_num)


def _vec_set_init_state(env, init_states: np.ndarray, env_num: int):
    """Set per-env initial states; init_states is a stacked [N, ...] array.

    Returns a length-N list of obs dicts.
    """
    out = env.set_init_state(init_states)
    return _as_env_list(out, env_num)


def _vec_step(env, actions: np.ndarray, env_num: int):
    """Step all N sub-envs with a stacked [N, action_dim] action array.

    Returns (obs_list, reward_list, done_list, info_list), each length N.
    """
    obs, reward, done, info = env.step(actions)
    obs_list = _as_env_list(obs, env_num)
    reward_list = _as_env_list(reward, env_num)
    done_list = _as_env_list(done, env_num)
    info_list = _as_env_list(info, env_num)
    return obs_list, reward_list, done_list, info_list


def _as_env_list(value, env_num: int) -> list:
    """Normalize a vector-env return into a length-N python list.

    SubprocVectorEnv returns numpy object-arrays / lists of per-env values. A single
    OffScreenRenderEnv (the env_num==1 case, not used here) would return a bare value;
    we never hit that path because this module is gated on env_num>1.
    """
    if isinstance(value, np.ndarray):
        # object-array of dicts, or a [N, ...] numeric array
        return [value[i] for i in range(env_num)]
    if isinstance(value, (list, tuple)):
        out = list(value)
        if len(out) != env_num:
            raise ValueError(
                f"Vector-env return has length {len(out)}, expected env_num={env_num}."
            )
        return out
    raise TypeError(f"Unexpected vector-env return type: {type(value)}")


# ---------------------------------------------------------------------------
# Batched (looped) action prediction over the ACTIVE envs.
# ---------------------------------------------------------------------------


def _predict_action_chunk_batched(
    active_obs: list[dict],
    task_description: str,
    model: torch.nn.Module,
    processor: VR4WAMProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> list[np.ndarray]:
    """Predict one denormalized action chunk per ACTIVE env.

    INTENDED to be a single stacked ``infer_action([N_active, ...])`` call. Because the
    baseline ``infer_action`` is batch-1-only (see module docstring), this
    instead STACKS the per-env model inputs (so the code is already organized for true
    batching) but then loops the existing batch-1 ``infer_action`` once per active env.
    Each per-env call matches the serial ``_predict_action_chunk`` model call: same prompt,
    same fixed seed (``cfg.seed`` — do NOT per-env reseed, that would diverge from proven
    serial numbers), same num_inference_steps, same denorm + gripper post-processing, same
    ``num_video_frames`` signature probe (so joint/idm variants work, not just uncond). The
    model's only randomness is a local ``torch.Generator(seed)`` (vr4wam.py:952), so a per-env
    looped call with the fixed ``cfg.seed`` is bit-identical to the serial model call.

    Returns a list (len == len(active_obs)) of np.ndarray action chunks, each [T, D],
    denormalized + gripper-corrected, ready to push into per-env pending queues.
    """
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)
    prompt = DEFAULT_PROMPT.format(task=task_description)

    vectorized_batch_infer = bool(cfg.EVALUATION.get("vectorized_batch_infer", False))
    if vectorized_batch_infer:
        # Forward-looking guard: true GPU batching needs baseline edits under
        # src/vr4wam/models/wan22/ (generalize shape[0]==1 asserts, B=N latents, return
        # latents_action[:]). Until that is done, refuse to silently mislead.
        raise NotImplementedError(
            "EVALUATION.vectorized_batch_infer=true requires a batched infer_action entry "
            "point in the baseline model (src/vr4wam/models/wan22/), which does not exist "
            "yet. Keep it false (per-env looped "
            "inference)."
        )

    # Stack per-env inputs first (organized for true batching), then loop the batch-1 model.
    stacked_images: list[torch.Tensor] = []
    stacked_proprio: list[torch.Tensor] = []
    per_env_imgs: list[dict] = []
    for obs in active_obs:
        image, proprio, imgs = _obs_to_model_input(
            obs,
            cfg=cfg,
            processor=processor,
            width=input_w,
            height=input_h,
            device=model_device,
            dtype=observation_input_dtype(model),
        )
        stacked_images.append(image)  # each [1, 3, H, W]
        stacked_proprio.append(proprio)  # each [1, D]
        per_env_imgs.append(imgs)

    common_kwargs = {
        "prompt": prompt,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        # Fixed seed per call — IDENTICAL to serial (_predict_action_chunk passes the same
        # cfg.seed every call). Reusing it across envs reproduces serial exactly. Do NOT
        # "fix" this with per-env seeding; that diverges from the proven serial baseline.
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }
    # The joint/idm variants require num_video_frames as a non-default positional arg
    # (vr4wam_joint.infer_action / vr4wam_idm.infer_action); the base uncond variant does
    # not. Probe the signature exactly like serial _predict_action_chunk (eval_libero_single
    # :410-411) so all three variants work — without it, joint/idm raise TypeError.
    if "num_video_frames" in inspect.signature(model.infer_action).parameters:
        common_kwargs["num_video_frames"] = _get_num_video_frames(cfg)
    common_kwargs.update(_predictive_readout_kwargs(model, cfg))
    common_kwargs.update(_fusion_condition_kwargs(model, cfg))

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for local_idx, (image, proprio) in enumerate(zip(stacked_images, stacked_proprio)):
            pred = model.infer_action(input_image=image, proprio=proprio, **common_kwargs)
            action = pred["action"]  # [T, D]
            action = _denormalize_action(action, processor)[0]  # [T, D]
            # Gripper post-processing — MUST match serial exactly. The dataloader maps the
            # gripper to (0=close, 1=open); flip back to (-1=open, +1=close) before exec.
            action[..., -1] = action[..., -1] * 2 - 1
            action = invert_gripper_action(action)
            if bool(cfg.EVALUATION.get("binarize_gripper", False)):
                action[..., -1] = np.sign(action[..., -1])
            chunks.append(action)

    return chunks


# ---------------------------------------------------------------------------
# Synchronized vectorized rollout for ONE group of <= env_num trials.
# ---------------------------------------------------------------------------


def _run_synchronized_group(
    env,
    env_num: int,
    group_init_states: list[np.ndarray],
    task_description: str,
    model: torch.nn.Module,
    processor: VR4WAMProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    max_steps: int,
    replan_steps: int,
    num_steps_wait: int,
    skip_renders: bool,
    use_action_ensembler: bool,
) -> tuple[list[bool], list[list]]:
    """Roll out a synchronized group of `n_group` (<= env_num) envs in lockstep.

    Returns (successes, replay_images_per_env):
      * successes[i] = the env's final `done` (LIBERO done==True iff task success; running
        out of the shared step budget leaves done==False -> failure).
      * replay_images_per_env[i] = the rollout frames for env i (for save_rollout_video).

    Synchronization invariant: all envs reset together, all wait num_steps_wait, all replan
    on the same replan_steps boundary -> the per-env pending queues drain together, so a
    single shared global `t` + a single shared replan boundary drive every still-active env.
    Only early-finishers drop out (masked). This makes per-env success counting bit-equal to
    n_group independent serial run_single_episode calls.
    """
    n_group = len(group_init_states)
    if n_group == 0 or n_group > env_num:
        raise ValueError(f"group size {n_group} must be in [1, env_num={env_num}].")

    # skip_renders is forced False on the vectorized path (see run_vectorized_task / the
    # import note): robosuite camera observables live inside SubprocVectorEnv worker PROCESSES
    # and cannot be toggled from the parent, so cameras stay ON for every sub-env at every
    # step. That makes every obs a fresh real frame — boundary obs are content-identical to
    # serial-with-skip, so per-env success stays bit-equal to serial. This assert makes the
    # invariant explicit; run_vectorized_task is the only caller and always passes False.
    if skip_renders:
        raise AssertionError(
            "skip_renders must be False on the vectorized path (SubprocVectorEnv cannot "
            "dispatch camera-observable toggling into its worker processes)."
        )

    dummy_action = np.asarray(get_libero_dummy_action(), dtype=np.float32)

    def _full_dummy_actions() -> np.ndarray:
        # SubprocVectorEnv steps ALL env_num sub-envs every call; pad the action array to
        # env_num rows. Rows >= n_group (unused trials in a short final group) and rows for
        # already-done envs get the no-op dummy action and their results are masked.
        return np.tile(dummy_action, (env_num, 1)).astype(np.float32)

    # --- reset + set initial state for all sub-envs -----------------------------------
    _vec_reset(env, env_num)

    # Pad the init-state stack to env_num rows (extra rows reuse state[0]; those sub-envs are
    # masked out as "done from the start" below).
    padded_states = list(group_init_states)
    while len(padded_states) < env_num:
        padded_states.append(group_init_states[0])
    init_state_array = np.stack(padded_states, axis=0)
    obs_list = _vec_set_init_state(env, init_state_array, env_num)

    # Per-env state ---------------------------------------------------------------------
    done = [False] * env_num
    success = [False] * env_num
    # Mark padding sub-envs (index >= n_group) as already-finished so they never count, never
    # get inference, and only ever receive the dummy no-op action.
    for i in range(n_group, env_num):
        done[i] = True
    pending_actions: list[list[list[float]]] = [[] for _ in range(env_num)]
    replay_images: list[list] = [[] for _ in range(env_num)]
    ensemblers: list[Optional[ActionEnsembler]] = [None] * env_num
    if use_action_ensembler:
        for i in range(n_group):
            ens = ActionEnsembler()
            ens.reset()
            ensemblers[i] = ens

    def _active_indices() -> list[int]:
        return [i for i in range(n_group) if not done[i]]

    t = 0
    total_iters = max_steps + num_steps_wait
    # pbar tracks the shared global step `t` directly (advance by the per-iteration delta) so
    # the bar fills exactly to total_iters — the inner window advances `t` by up to
    # replan_steps per outer iteration, so a per-outer-iteration update would under-fill it.
    pbar = tqdm(total=total_iters, desc=f"VecGroup n={n_group}")
    while t < total_iters and len(_active_indices()) > 0:
        # ---- warmup phase: step dummy actions on ALL sub-envs in lockstep --------------
        if t < num_steps_wait:
            # Cameras stay on (skip_renders is False), so the dummy step already renders a
            # real frame for every sub-env; the obs from t==num_steps_wait-1 feeds the first
            # replan directly. No camera toggling / forced re-render needed.
            obs_list, _, _, _ = _vec_step(env, _full_dummy_actions(), env_num)
            t += 1
            pbar.update(1)
            continue

        # ---- replan boundary: queues are empty for every active env (lockstep) ----------
        active = _active_indices()
        # Sanity: in lockstep all active envs hit the boundary together.
        if any(len(pending_actions[i]) != 0 for i in active):
            raise AssertionError(
                "Replan-cadence desync: not all active envs drained their queues together. "
                "This breaks the shared-boundary assumption (check replan_steps vs chunk len)."
            )

        # Gather obs for active envs. Cameras are always on, so obs_list holds the real frame
        # from the previous step (warmup's last dummy step, or the last action of the prior
        # window) for every active env — ready to feed inference.
        active_obs = [obs_list[i] for i in active]
        action_chunks = _predict_action_chunk_batched(
            active_obs=active_obs,
            task_description=task_description,
            model=model,
            processor=processor,
            cfg=cfg,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
        )

        # Push replan_steps actions into each active env's queue + bookkeeping.
        for local_idx, i in enumerate(active):
            chunk = action_chunks[local_idx]  # [T, D]
            if use_action_ensembler:
                ensemblers[i].add_actions(chunk, t)
                pending_actions[i] = [
                    ensemblers[i].get_action(ts).tolist() for ts in range(t, t + replan_steps)
                ]
            else:
                pending_actions[i] = chunk[:replan_steps].tolist()
            # Assert the chunk yields exactly replan_steps actions, or the shared-boundary
            # (single global t) assumption desyncs across envs.
            if len(pending_actions[i]) != replan_steps:
                raise AssertionError(
                    f"Env {i}: action chunk yielded {len(pending_actions[i])} actions, "
                    f"expected replan_steps={replan_steps}. Lockstep requires equal chunk "
                    f"lengths across all active envs."
                )
        # ---- execute replan_steps actions in lockstep ----------------------------------
        # Cameras are always on (skip_renders False), so every step's PRE-step obs is a real
        # frame. We append the pre-step obs for each active env before stepping it — this is
        # exactly serial's full-render frame sequence (eval_libero_single.py:560 at the replan
        # boundary, then :563-565 for every subsequent in-window step), so the saved video
        # matches serial-with-skip_render=false. .copy() guards against obs-buffer aliasing.
        for step_in_window in range(replan_steps):
            # Build the full action array: active envs pop their next action; everyone else
            # (done or padding) gets the dummy no-op.
            step_actions = _full_dummy_actions()
            stepping = _active_indices()
            for i in stepping:
                # Append the PRE-step frame (the obs that led to this action), matching serial.
                pre_imgs = get_libero_image(obs_list[i])
                replay_images[i].append({k: v.copy() for k, v in pre_imgs.items()})
                step_actions[i] = np.asarray(pending_actions[i].pop(0), dtype=np.float32)

            obs_list, _, done_list, _ = _vec_step(env, step_actions, env_num)

            # Mark newly-done envs (success) and STOP stepping them. Freeze success at first
            # done. done==True from LIBERO == task success.
            for i in stepping:
                if bool(done_list[i]):
                    done[i] = True
                    success[i] = True
                    pending_actions[i] = []  # drop any remaining queued actions

            t += 1
            pbar.update(1)
            if t >= total_iters or len(_active_indices()) == 0:
                break

    pbar.close()

    # Any env that never returned done within the shared budget is a FAILURE (success stays
    # False). success[i] is already the env's final done for env-signalled terminations.
    return success[:n_group], replay_images[:n_group]


def run_vectorized_task(
    task,
    initial_states: list[np.ndarray],
    model: torch.nn.Module,
    processor: VR4WAMProcessor,
    cfg: DictConfig,
    video_dir: Path,
    *,
    env_num: int,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> dict:
    """Evaluate ONE task with N synchronized env instances.

    Chunks num_trials trials into groups of env_num, rolls each group out in lockstep, and
    aggregates per-env successes. Produces the SAME results dict schema as the serial
    run_single_task so summarize_results.py + the manager's result-file detection are
    unchanged.
    """
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        # visualize_future_video forces skip_render off, uses infer_joint, and needs per-replan
        # GT-frame capture — out of scope for the fast vectorized path. Fall back to serial.
        raise ValueError(
            "EVALUATION.visualize_future_video=true is not supported with env_num>1. "
            "Use env_num=1 (serial eval_libero_single.py) for future-video visualization."
        )

    env, task_description = get_libero_env(
        task, LIBERO_ENV_RESOLUTION, cfg.get("seed"), env_num=env_num
    )

    # SEED PARITY WITH SERIAL. get_libero_env calls env.seed(cfg.seed); for a SubprocVectorEnv
    # BaseVectorEnv.seed(int) broadcasts seed_list=[seed+i for i in range(env_num)] (venv.py
    # :848-849), so sub-env i would get cfg.seed+i — diverging from serial, where every trial
    # runs on a single env seeded once with exactly cfg.seed. Re-seed every sub-env to the SAME
    # base seed by passing a list (venv.py:850-851 assigns a list verbatim). This restores
    # serial's single-seed semantics across all sub-envs. (LIBERO's own comment warns the seed
    # affects object positions even with a fixed init_state, so this matters.)
    if cfg.get("seed") is not None:
        env.seed([int(cfg.seed)] * env_num)

    max_steps = _get_max_steps(cfg.EVALUATION.task_suite_name)
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 5))
    use_action_ensembler = bool(cfg.EVALUATION.get("use_action_ensembler", False))
    # skip_render_within_replan is UNSUPPORTED on the vectorized path and forced False: the
    # robosuite camera observables it toggles live inside SubprocVectorEnv worker processes and
    # cannot be reached from the parent (BaseVectorEnv.__getattribute__ proxies only
    # GYM_RESERVED_KEYS; the worker RPC has no generic method-call command). Cameras therefore
    # stay ON for every sub-env, so every obs is a real frame — boundary obs are
    # content-identical to serial-with-skip and per-env success stays serial-equivalent. The
    # cost is a full per-step render (no ~90% render reduction); use env_num=1 if that matters.
    if bool(cfg.EVALUATION.get("skip_render_within_replan", True)):
        logging.warning(
            "EVALUATION.skip_render_within_replan=true is not supported with env_num>1 "
            "(SubprocVectorEnv cannot toggle per-worker camera observables); forcing it OFF "
            "for the vectorized path. Cameras stay on; success counting is unaffected."
        )
    skip_renders = False

    num_trials = int(cfg.EVALUATION.num_trials)
    results = {
        "successes": 0,
        "failure_episodes": [],
        "success_episodes": [],
        "task_description": task_description,
    }

    try:
        for group_start in range(0, num_trials, env_num):
            group_trial_indices = list(range(group_start, min(group_start + env_num, num_trials)))
            group_init_states = [initial_states[idx] for idx in group_trial_indices]

            group_success, group_replay_images = _run_synchronized_group(
                env=env,
                env_num=env_num,
                group_init_states=group_init_states,
                task_description=task_description,
                model=model,
                processor=processor,
                cfg=cfg,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
                max_steps=max_steps,
                replan_steps=replan_steps,
                num_steps_wait=num_steps_wait,
                skip_renders=skip_renders,
                use_action_ensembler=use_action_ensembler,
            )

            for local_idx, trial_idx in enumerate(group_trial_indices):
                success = bool(group_success[local_idx])
                if success:
                    results["successes"] += 1
                    results["success_episodes"].append(trial_idx)
                else:
                    results["failure_episodes"].append(trial_idx)

                save_rollout_video(
                    video_dir,
                    group_replay_images[local_idx],
                    f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                    success=success,
                    task_description=task_description,
                )
    finally:
        # SubprocVectorEnv spawns worker processes — always close them so the worker exits.
        close = getattr(env, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                logging.warning("Failed to close vector env cleanly: %s", exc)

    # Keep deterministic, serial-comparable ordering of the episode index lists.
    results["success_episodes"].sort()
    results["failure_episodes"].sort()
    return results


def eval_vectorized_process(cfg: DictConfig) -> dict:
    """env_num>1 entrypoint, delegated to from eval_libero_single.eval_single_process.

    Mirrors eval_single_process: same model/processor load, same output JSON schema and
    filename (gpu{gpu_id}_task{task_id}_results.json), so the manager + summarize_results.py
    are unchanged. Only the rollout is vectorized (run_vectorized_task instead of
    run_single_task).
    """
    start_time = time.time()
    partial_state = PartialState()
    partial_state.config = cfg

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num <= 1:
        raise ValueError(
            f"eval_vectorized_process requires env_num>1, got {env_num}. "
            "env_num==1 must use the serial path in eval_libero_single.py."
        )

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    # The multi-view encoder is used AT INFERENCE (unlike REPA, which is dropped) —
    # attach before load so the per-view path + any view embedding exist. No-op unless configured.
    from vr4wam.research.multiview import maybe_attach_multiview
    maybe_attach_multiview(model, cfg)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()
    predictive_readout_mode = _log_predictive_readout_mode(model, cfg)
    fusion_condition_mode = _log_fusion_condition_mode(model, cfg)

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: VR4WAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    logging.info("Using dataset stats: %s", dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    if action_horizon_cfg is None:
        action_horizon = int(cfg.data.train.num_frames) - 1
    else:
        action_horizon = int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    # The lockstep design requires every active env to consume exactly replan_steps actions per
    # window, so each predicted chunk must be >= replan_steps long. Serial tolerates a short
    # chunk (it just replans early); the synchronized path cannot (unequal chunk lengths desync
    # the shared global t). Validate up front with a clear message instead of failing mid-loop.
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    if action_horizon < replan_steps:
        raise ValueError(
            f"env_num>1 (vectorized) requires action_horizon ({action_horizon}) >= replan_steps "
            f"({replan_steps}): the lockstep rollout executes exactly replan_steps actions per "
            f"window across all active envs, so chunks must be at least replan_steps long. Lower "
            f"EVALUATION.replan_steps, raise action_horizon, or use env_num=1 (serial) which "
            f"tolerates short chunks."
        )

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    input_h = int(video_size[0])
    input_w = int(video_size[1])

    local_log_dir = Path(cfg.EVALUATION.output_dir)
    local_log_dir.mkdir(parents=True, exist_ok=True)
    video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.EVALUATION.task_suite_name]()
    task = task_suite.get_task(cfg.EVALUATION.task_id)
    initial_states = load_task_init_states(task_suite, cfg.EVALUATION.task_id)

    while len(initial_states) < int(cfg.EVALUATION.num_trials):
        initial_states.extend(initial_states[: (int(cfg.EVALUATION.num_trials) - len(initial_states))])

    results = {
        "task_suite": cfg.EVALUATION.task_suite_name,
        "task_id": cfg.EVALUATION.task_id,
        "task_description": None,
        "successes": 0,
        "total_episodes": int(cfg.EVALUATION.num_trials),
        "gpu_id": int(cfg.gpu_id),
        "success_episodes": [],
        "failure_episodes": [],
        "predictive_readout_mode": predictive_readout_mode,
        "fusion_condition_mode": fusion_condition_mode,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0,
    }

    logging.info("Running LIBERO evaluation with env_num=%d (vectorized, looped inference)", env_num)
    task_results = run_vectorized_task(
        task=task,
        initial_states=initial_states,
        model=model,
        processor=processor,
        cfg=cfg,
        video_dir=video_dir,
        env_num=env_num,
        action_horizon=action_horizon,
        input_w=input_w,
        input_h=input_h,
        model_device=model_device,
    )
    results.update(task_results)

    results["duration"] = time.time() - start_time
    output_dir = Path(cfg.EVALUATION.output_dir) / cfg.EVALUATION.task_suite_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"gpu{cfg.gpu_id}_task{cfg.EVALUATION.task_id}_results.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder)

    print(
        f"Task {cfg.EVALUATION.task_id} completed: "
        f"{results['successes']}/{cfg.EVALUATION.num_trials} successes (env_num={env_num})"
    )
    print(f"Time taken: {results['duration']:.2f} seconds")
    return results
