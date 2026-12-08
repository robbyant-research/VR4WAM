# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import os

import hydra
from omegaconf import DictConfig

from vr4wam.runtime import run_training
from vr4wam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


def _ensure_model_base_path():
    """Pin DIFFSYNTH_MODEL_BASE_PATH for the Wan2.2 loader.

    Multi-node accelerate/deepspeed launchers do NOT forward arbitrary env vars
    (only an allowlist like PATH) and may start workers from a different CWD, so a
    `DIFFSYNTH_MODEL_BASE_PATH` exported in the launch shell can be missing here and
    the loader's relative `./checkpoints/` fallback resolves to nothing → the Wan
    DiT loads from an empty file list ("Cannot detect model type ... File: []").
    Resolve it to an absolute `<launch_dir>/checkpoints` (falling back to candidates).
    """
    try:
        orig = hydra.utils.get_original_cwd()
    except Exception:
        orig = os.getcwd()
    cur = os.environ.get("DIFFSYNTH_MODEL_BASE_PATH")
    probe = "Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
    print(
        f"[ENVDIAG] cwd={os.getcwd()} orig_cwd={orig} DMBP={cur} "
        f"rel_ckpt={os.path.exists(os.path.join('checkpoints', probe))} "
        f"orig_ckpt={os.path.exists(os.path.join(orig, 'checkpoints', probe))}",
        flush=True,
    )
    if cur and os.path.exists(os.path.join(cur, probe)):
        return
    for cand in (os.path.join(orig, "checkpoints"), "checkpoints", os.path.abspath("checkpoints")):
        if os.path.exists(os.path.join(cand, probe)):
            os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = cand
            print(f"[ENVDIAG] pinned DIFFSYNTH_MODEL_BASE_PATH={cand}", flush=True)
            return


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    _ensure_model_base_path()
    run_training(cfg)


if __name__ == "__main__":
    main()
