# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import json
import os
import re
import time
from contextlib import nullcontext
from math import ceil, cos, pi
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.optim.lr_scheduler import (
    ConstantLR,
    CosineAnnealingLR,
    LambdaLR,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import DataLoader

from .training_scope import (
    apply_train_mode,
    normalize_train_scope,
    split_optimizer_groups,
    train_scope_is_active,
    trainable_parameters_for_scope,
)
from .utils.fs import ensure_dir
from .utils.logging_config import get_logger
from .utils.lr_anneal import from_config as lr_anneal_from_config
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import TRAIN_SAMPLERS
from .utils.training_flops import TrainingFlops
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        # Default randperm sampler; "stream_permutation" for datasets too large to permute in memory.
        self.train_sampler_kind = str(OmegaConf.select(cfg, "train_sampler", default="resumable_epoch"))
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)

        self.resume = cfg.resume
        self.finetune_checkpoint = OmegaConf.select(cfg, "finetune_checkpoint", default=None)
        if self.finetune_checkpoint and self.resume:
            raise ValueError("finetune_checkpoint and resume are mutually exclusive.")
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)
        self.train_scope = normalize_train_scope(
            OmegaConf.select(cfg, "train_scope", default="dit")
        )

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )

        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            self.accelerator.state.deepspeed_plugin.deepspeed_config.get(
                "zero_optimization", {}
            ).get("stage", "unknown"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        # Exact frozen-VAE memoization. This is a strict no-op unless the
        # top-level config explicitly selects video_latent_cache.mode=read.
        from .utils.video_latent_cache import maybe_attach_video_latent_cache

        self.train_dataset = maybe_attach_video_latent_cache(
            self.model,
            self.train_dataset,
            cfg,
            accelerator=self.accelerator,
            val_dataset=self.val_dataset,
        )
        from vr4wam.research.injection.teachers.vggt_native_target_cache import (
            maybe_attach_native_vggt_target_cache,
        )

        self.train_dataset = maybe_attach_native_vggt_target_cache(
            self.model,
            self.train_dataset,
            cfg=cfg,
        )
        from vr4wam.research.injection.teachers.dinov3_native_target_cache import (
            maybe_attach_native_dinov3_target_cache,
        )

        self.train_dataset = maybe_attach_native_dinov3_target_cache(
            self.model,
            self.train_dataset,
            cfg=cfg,
        )
        single_space_cache_cfg = OmegaConf.select(
            cfg, "single_space_state_cache", default=None
        )
        single_space_cache_mode = (
            "off"
            if single_space_cache_cfg is None
            else str(single_space_cache_cfg.get("mode", "off")).strip().lower()
        )
        if single_space_cache_mode not in {"", "off", "none", "false"}:
            if single_space_cache_mode != "read":
                raise ValueError("single_space_state_cache.mode must be off or read.")
            from vr4wam.research.representation.single_space_state_cache import (
                maybe_attach_single_space_state_cache,
            )

            self.train_dataset = maybe_attach_single_space_state_cache(
                self.model,
                self.train_dataset,
                cfg,
            )
        sampled_cache_cfg = OmegaConf.select(cfg, "sampled_state_cache", default=None)
        sampled_cache_mode = (
            "off"
            if sampled_cache_cfg is None
            else str(sampled_cache_cfg.get("mode", "off")).strip().lower()
        )
        if sampled_cache_mode not in {"", "off", "none", "false"}:
            if sampled_cache_mode != "read":
                raise ValueError("sampled_state_cache.mode must be off or read.")
            from vr4wam.research.representation.sampled_state_cache import (
                attach_sampled_state_cache,
            )

            # Training windows only; validation panels keep encoding online.
            self.train_dataset = attach_sampled_state_cache(
                self.model,
                self.train_dataset,
                cfg,
                seed=self.seed,
                global_batch=(
                    self.batch_size
                    * self.accelerator.num_processes
                    * self.gradient_accumulation_steps
                ),
                max_steps=int(OmegaConf.select(cfg, "max_steps", default=0) or 0)
                or self._require_step_budget(),
            )
        composition_cache_cfg = OmegaConf.select(cfg, "composition_state_cache", default=None)
        composition_cache_mode = (
            "off"
            if composition_cache_cfg is None
            else str(composition_cache_cfg.get("mode", "off")).strip().lower()
        )
        if composition_cache_mode not in {"", "off", "none", "false"}:
            if composition_cache_mode != "read":
                raise ValueError("composition_state_cache.mode must be off or read.")
            from vr4wam.research.representation.composition_projected_cache import (
                attach_composition_projected_cache,
            )

            # Full per-window caches (RoboTwin C2R); inference keeps encoding online.
            self.train_dataset = attach_composition_projected_cache(
                self.model, self.train_dataset, cfg
            )
        prepare_dataset = getattr(self.model, "prepare_training_dataset", None)
        if callable(prepare_dataset):
            prepare_dataset(self.train_dataset, cfg.data.train)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps DiT (+ optional proprio encoder) as trainable when ZeRO builds optimizer state.
        apply_train_mode(self.model, self.train_scope)

        # Warm-start (weight-only init, e.g. fine-tuning from a pretrained checkpoint): when `resume` points at a
        # .pt FILE, load it into the bare module HERE — BEFORE accelerator.prepare(). DeepSpeed ZeRO
        # snapshots the module weights into its fp32 master partitions AT prepare-time, so loading after
        # prepare leaves stale (init) masters and the first optimizer.step() silently reverts the loaded
        # weights back to init. Pre-prepare load ⇒ the masters are built FROM the warm-start weights.
        # A directory `resume` (full optimizer/scheduler/step state) stays on the post-prepare path in
        # _resume_or_load_checkpoint (accelerator.load_state needs the prepared engine).
        self._warm_started_from = None
        if self.finetune_checkpoint:
            from .hub import resolve_checkpoint

            # A released model named hf://<organisation>/<repository>/<model> is downloaded into the Hugging Face cache.
            path = Path(str(resolve_checkpoint(self.finetune_checkpoint)))
            if not path.is_file():
                raise FileNotFoundError(f"Finetune checkpoint not found: {path}")
            self.model.load_checkpoint(str(path), optimizer=None, reset_proprio=True)
            self._warm_started_from = str(path)
            logger.info("[finetune] loaded %s before optimizer/ZeRO setup; starting at step 0.", path)
        if self.resume:
            _resume_path = Path(str(self.resume))
            if _resume_path.is_file():
                logger.info(
                    "[warm-start] loading weight-only checkpoint pre-prepare: %s",
                    self.resume,
                )
                self.model.load_checkpoint(str(_resume_path), optimizer=None)
                self._warm_started_from = str(_resume_path)
                logger.info(
                    "[warm-start] weights loaded; optimizer/scheduler/global_step stay FRESH "
                    "(for a full training-state resume pass the state DIRECTORY instead)."
                )
            elif not _resume_path.is_dir():
                raise FileNotFoundError(f"Resume checkpoint not found: {self.resume}")

        trainable_params = trainable_parameters_for_scope(self.model, self.train_scope)
        logger.info(
            "Training scope=%s trainable_params=%d trainable_elements=%d",
            self.train_scope,
            len(trainable_params),
            sum(parameter.numel() for parameter in trainable_params),
        )
        optimizer_parameters = trainable_params
        parameter_group_hook = getattr(
            self.model, "optimizer_parameter_groups", None
        )
        if callable(parameter_group_hook):
            optimizer_parameters = parameter_group_hook(
                trainable_params, base_lr=self.learning_rate
            )
        self.optimizer = torch.optim.AdamW(
            split_optimizer_groups(optimizer_parameters),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )

        self.train_loader = self._build_loader(
            self.train_dataset, worker_init_fn=worker_init_fn
        )
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        scheduler_total_steps_cfg = OmegaConf.select(
            cfg, "lr_scheduler_total_steps", default=None
        )
        scheduler_total_steps = (
            int(scheduler_total_steps_cfg)
            if scheduler_total_steps_cfg is not None
            else total_train_steps
        )
        if scheduler_total_steps <= 0:
            raise ValueError(
                "lr_scheduler_total_steps must be positive when configured."
            )
        warmup_steps = int(scheduler_total_steps * 0.05)
        logger.info(
            "LR schedule: run_steps=%d schedule_steps=%d warmup_steps=%d",
            total_train_steps,
            scheduler_total_steps,
            warmup_steps,
        )
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=scheduler_total_steps,
            warmup_steps=warmup_steps,
        )
        # Optional final anneal (+lr_anneal.{start_step,end_step,min_ratio}); absent = unchanged behaviour.
        anneal_cfg = OmegaConf.select(cfg, "lr_anneal", default=None)
        self.lr_anneal = lr_anneal_from_config(
            OmegaConf.to_container(anneal_cfg, resolve=True) if anneal_cfg is not None else None
        )
        if self.lr_anneal is not None:
            logger.info(
                "LR anneal: factor 1 -> %.4g linearly over completed steps %d -> %d",
                self.lr_anneal.min_ratio, self.lr_anneal.start_step, self.lr_anneal.end_step,
            )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        state_dir_cfg = OmegaConf.select(
            cfg, "checkpoint.state.shared_dir", default=None
        )
        self.state_dir = (
            os.path.abspath(os.path.expanduser(str(state_dir_cfg)))
            if state_dir_cfg
            else os.path.join(self.checkpoint_root, "state")
        )
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.save_optimizer_state = bool(
            OmegaConf.select(cfg, "checkpoint.save_optimizer_state", default=True)
        )
        self.skip_periodic_terminal = bool(
            OmegaConf.select(cfg, "checkpoint.skip_periodic_terminal", default=False)
        )

        self.state_save_every = int(
            OmegaConf.select(cfg, "checkpoint.state.save_every", default=0)
        )

        self.model, self.optimizer, self.train_loader, self.scheduler = (
            self.accelerator.prepare(
                self.model, self.optimizer, self.train_loader, self.scheduler
            )
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.training_flops = TrainingFlops(
            enabled=OmegaConf.select(cfg, "training_flops.enabled", default=False),
            profile_steps=OmegaConf.select(cfg, "training_flops.profile_steps", default=3),
            profile_every=OmegaConf.select(cfg, "training_flops.profile_every", default=1000),
        )
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()

        val_size = (
            len(self.val_dataset)
            if self.val_dataset is not None
            else len(self.train_dataset)
        )
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None
            if self.cfg.wandb.group in (None, "null", "")
            else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=os.environ.get("WANDB_DIR") or self.output_dir,
        )
        if self.training_flops.enabled:
            self.wandb_run.define_metric("compute/cumulative_flops_estimate")
            self.wandb_run.define_metric(
                "compute/loss_action", step_metric="compute/cumulative_flops_estimate"
            )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        if self.train_sampler_kind not in TRAIN_SAMPLERS:
            raise ValueError(f"Unknown train_sampler {self.train_sampler_kind!r}; expected {sorted(TRAIN_SAMPLERS)}")
        self.train_sampler = TRAIN_SAMPLERS[self.train_sampler_kind](
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    @staticmethod
    def _require_step_budget() -> int:
        raise ValueError("A sampled state cache requires an explicit max_steps budget.")

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(
                f"`{dataset_name}` must implement __len__ for rank consistency checks."
            )

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor(
                [local_length], device=self.accelerator.device, dtype=torch.int64
            )
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(
                f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:"
            )
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError(
                "`train_dataset` must implement __len__ when `max_steps` is None."
            )

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(
            ceil(len(self.train_dataset) / global_batch_size), 1
        )
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(
        self, scheduler_type, total_train_steps: int, warmup_steps: int = 0
    ):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            if len(self.optimizer.param_groups) == 1:
                main_scheduler = CosineAnnealingLR(
                    self.optimizer,
                    T_max=remaining_steps,
                    eta_min=self.learning_rate * 0.01,
                )
            else:
                # Keep model-specific LR ratios intact while matching the
                # historical cosine schedule's 1% floor.
                def cosine_factor(step: int) -> float:
                    progress = min(max(int(step), 0), remaining_steps) / float(
                        remaining_steps
                    )
                    return 0.01 + 0.99 * 0.5 * (1.0 + cos(pi * progress))

                main_scheduler = LambdaLR(
                    self.optimizer,
                    lr_lambda=[cosine_factor] * len(self.optimizer.param_groups),
                )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(
                self.optimizer, factor=1.0, total_iters=remaining_steps
            )
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        # Weight-only (.pt FILE) warm-start already happened pre-prepare in __init__ — loading it here
        # (post-prepare) would leave DeepSpeed's fp32 masters stale and step-1 would revert the weights.
        if self._warm_started_from is not None:
            logger.info(
                "[warm-start] weights were loaded pre-prepare (%s); no state to restore.",
                self._warm_started_from,
            )
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        raise FileNotFoundError(f"Resume checkpoint not found: {resume}")

    def _set_train_mode(self):
        logger.info("Applying train_scope=%s.", self.train_scope)
        model = self.accelerator.unwrap_model(self.model)
        apply_train_mode(model, self.train_scope)

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)
        video_full = sample.get(
            "video_full", None
        )  # D4RT 33-frame variant (video_key='video_full'); None otherwise
        past_video = sample.get(
            "past_video", None
        )  # per-clip past window (emit_past_video); None otherwise
        teacher_video_native = sample.get("teacher_video_native", None)
        teacher_video_native_is_pad = sample.get("teacher_video_native_is_pad", None)
        video_latent_cache_index = sample.get("video_latent_cache_index", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(
                f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}"
            )
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(
                f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}"
            )

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(
                f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}"
            )

        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(
                    f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}"
                )
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(
                    f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}"
                )
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(
                    f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}"
                )
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(
                    f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}"
                )

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError(
                    "`context` and `context_mask` must both exist in eval sample."
                )
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )

        out = {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "action_horizon": action_horizon,
        }
        if video_latent_cache_index is not None:
            video_latent_cache_index = torch.as_tensor(
                video_latent_cache_index, dtype=torch.long
            )
            if video_latent_cache_index.ndim == 0:
                video_latent_cache_index = video_latent_cache_index.unsqueeze(0)
            if video_latent_cache_index.ndim != 1 or int(
                video_latent_cache_index.shape[0]
            ) != int(video.shape[0]):
                raise ValueError(
                    "`sample['video_latent_cache_index']` must become [B] during "
                    "validation batching, got "
                    f"{tuple(video_latent_cache_index.shape)} for B={video.shape[0]}."
                )
            out["video_latent_cache_index"] = video_latent_cache_index
        # Carry the full un-subsampled window through for the D4RT 33-frame teacher variant
        # (video_key='video_full'); only when the dataset emitted it (emit_full_video=true), so other
        # teachers' eval path is byte-unchanged. Batch like `video` ([3,T,H,W] -> [1,3,T,H,W]).
        if isinstance(video_full, torch.Tensor):
            if video_full.ndim == 4:
                video_full = video_full.unsqueeze(0)
            out["video_full"] = video_full
        # Carry the causal past window through for per-clip past-window teachers;
        # only present when the dataset emitted it (emit_past_video=true) — every other
        # configuration's eval sample is byte-unchanged. Batch like `video` ([3,K,H,W] -> [1,3,K,H,W]).
        if isinstance(past_video, torch.Tensor):
            if past_video.ndim == 4:
                past_video = past_video.unsqueeze(0)
            out["past_video"] = past_video
        # Preserve the opt-in native per-camera teacher source for validation
        # loss. DataLoader training already batches this as [B,N,3,F,H,W];
        # direct validation samples arrive without B.
        if isinstance(teacher_video_native, torch.Tensor):
            if teacher_video_native.ndim == 5:
                teacher_video_native = teacher_video_native.unsqueeze(0)
            if (
                teacher_video_native.ndim != 6
                or int(teacher_video_native.shape[2]) != 3
            ):
                raise ValueError(
                    "`sample['teacher_video_native']` must be "
                    "[N,3,F,H,W] or [B,N,3,F,H,W], got "
                    f"{tuple(teacher_video_native.shape)}."
                )
            if int(teacher_video_native.shape[0]) != int(video.shape[0]):
                raise ValueError(
                    "Native teacher/video batch mismatch: "
                    f"{teacher_video_native.shape[0]} != {video.shape[0]}."
                )
            out["teacher_video_native"] = teacher_video_native
        elif teacher_video_native is not None:
            raise TypeError(
                "`sample['teacher_video_native']` must be a torch.Tensor, got "
                f"{type(teacher_video_native)}."
            )
        if isinstance(teacher_video_native_is_pad, torch.Tensor):
            if teacher_video_native_is_pad.ndim == 1:
                teacher_video_native_is_pad = teacher_video_native_is_pad.unsqueeze(0)
            expected = (
                (
                    int(video.shape[0]),
                    int(teacher_video_native.shape[3]),
                )
                if isinstance(teacher_video_native, torch.Tensor)
                else None
            )
            if (
                expected is None
                or teacher_video_native_is_pad.ndim != 2
                or tuple(teacher_video_native_is_pad.shape) != expected
            ):
                raise ValueError(
                    "`sample['teacher_video_native_is_pad']` must match the native "
                    f"teacher [B,F] dimensions {expected}, got "
                    f"{tuple(teacher_video_native_is_pad.shape)}."
                )
            out["teacher_video_native_is_pad"] = teacher_video_native_is_pad.bool()
        elif teacher_video_native_is_pad is not None:
            raise TypeError(
                "`sample['teacher_video_native_is_pad']` must be a torch.Tensor, got "
                f"{type(teacher_video_native_is_pad)}."
            )
        return out

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_training = train_scope_is_active(model, self.train_scope)
        model.eval()

        # eval_index = (self.global_step + self.accelerator.process_index) % len(self.val_dataset)
        rng = torch.Generator(device="cpu").manual_seed(
            self.global_step + self.accelerator.process_index
        )
        eval_index = torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()
        sample = self._to_batched_eval_sample(self.val_dataset[eval_index])

        # 1. training loss
        with self.accelerator.autocast():
            val_loss, _ = model.training_loss(sample)
            val_loss = val_loss.float().item()

        # Some research variants model a non-pixel future state and deliberately
        # expose only the deployed action route. Their validation loss is still
        # meaningful, but forcing the generic RGB rollout here would either fail
        # or fabricate a decoder that is absent from the model definition.
        if not bool(getattr(model, "supports_rgb_rollout_preview", True)):
            gathered_val = self.accelerator.gather_for_metrics(
                torch.tensor(
                    [[float(val_loss)]],
                    device=self.accelerator.device,
                    dtype=torch.float32,
                )
            )
            if was_training:
                self._set_train_mode()
            if self.accelerator.is_main_process:
                reason = getattr(
                    model,
                    "rollout_preview_unavailable_reason",
                    "model does not expose an RGB rollout",
                )
                logger.info(
                    "[eval] step=%d val_loss=%.4f (RGB rollout preview skipped: %s)",
                    self.global_step,
                    float(gathered_val.mean().item()),
                    reason,
                )
            return None

        prompt = sample["prompt"][0]
        video0 = sample["video"][0]  # Tensor [3, T, H, W] in (-1, 1)
        action = (
            sample["action"][0]
            if "action" in sample and sample["action"] is not None
            else None
        )
        proprio = (
            sample["proprio"][0, 0]
            if "proprio" in sample and sample["proprio"] is not None
            else None
        )  # from [1, T, d] to [d]
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        # 2. inference and video saving
        infer_kwargs = {
            "input_image": input_image,
            "num_frames": num_frames,
            "action": action,
            "action_horizon": sample["action_horizon"],
            "proprio": proprio,
            "text_cfg_scale": 1.0,
            "action_cfg_scale": 1.0,
            "num_inference_steps": self.eval_num_inference_steps,
            "seed": 42,
            "tiled": False,
        }
        if sample["context"] is not None:
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = sample["context"][0]
            infer_kwargs["context_mask"] = sample["context_mask"][0]
        else:
            infer_kwargs["prompt"] = prompt

        pred = model.infer(
            **infer_kwargs,
        )

        pred_video = pred["video"]
        pred_action = pred.get("action", None)

        # 3. inference metrics against GT video
        pred_video_tensor = pil_frames_to_video_tensor(pred_video)
        gt_video_tensor = (
            (video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5
        ).contiguous()

        assert pred_video_tensor.shape == gt_video_tensor.shape, (
            "Eval infer prediction/GT shape mismatch: "
            f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_rollout_vs_gt = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)
        ssim_rollout_vs_gt = video_ssim(pred=pred_video_tensor, target=gt_video_tensor)

        action_l1 = None
        action_l2 = None
        if action is not None and pred_action is not None:
            if sample["proprio"] is None:
                raise ValueError(
                    "Eval sample must contain `proprio` for action denormalization."
                )
            proprio = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)

            processor = self.val_dataset.lerobot_dataset.processor

            denorm_actions = {}
            action_meta = processor.shape_meta["action"]
            state_meta = processor.shape_meta["state"]
            for action_name, raw_action in (("pred", pred_action), ("gt", action)):
                if not isinstance(raw_action, torch.Tensor):
                    raise TypeError(
                        f"{action_name} action must be a torch.Tensor, got {type(raw_action)}"
                    )
                if raw_action.ndim == 2:
                    action_btd = raw_action.unsqueeze(0)
                elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                    action_btd = raw_action
                else:
                    raise ValueError(
                        f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                    )
                action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                batch = {
                    "action": action_btd,
                    "state": proprio,
                }
                batch = processor.action_state_merger.backward(batch)
                batch = processor.normalizer.backward(batch)
                merged_batch = {
                    "action": {
                        meta["key"]: batch["action"][meta["key"]].squeeze(0)
                        for meta in action_meta
                    },
                    "state": {
                        meta["key"]: batch["state"][meta["key"]].squeeze(0)
                        for meta in state_meta
                    },
                }
                merged_batch = processor.action_state_merger.forward(merged_batch)
                denorm_action = merged_batch["action"].unsqueeze(0)
                if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                    raise ValueError(
                        f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                    )
                denorm_actions[action_name] = denorm_action

            pred_action_denorm = denorm_actions["pred"]
            gt_action_denorm = denorm_actions["gt"]

            if pred_action_denorm.shape != gt_action_denorm.shape:
                raise ValueError(
                    "Predicted action/GT action shape mismatch after denormalization: "
                    f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                )
            action_diff = pred_action_denorm - gt_action_denorm
            action_l1 = action_diff.abs().mean().item()
            action_l2 = action_diff.pow(2).mean().item()

        # 4. VAE reconstruction metrics against GT video
        gt_video_batch = video0.unsqueeze(0).to(
            device=model.device, dtype=model.torch_dtype
        )
        vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
        vae_recon_video = model._decode_latents(vae_latents, tiled=False)
        vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

        assert vae_video_tensor.shape == gt_video_tensor.shape, (
            "Eval VAE reconstruction/GT shape mismatch: "
            f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
        ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

        psnr_rollout_vs_decode = video_psnr(
            pred=pred_video_tensor, target=vae_video_tensor
        )
        ssim_rollout_vs_decode = video_ssim(
            pred=pred_video_tensor, target=vae_video_tensor
        )

        stitched_video_tensor = torch.cat(
            [pred_video_tensor, vae_video_tensor, gt_video_tensor],
            dim=2,
        ).contiguous()
        stitched_frames = []
        for t in range(stitched_video_tensor.shape[1]):
            frame = (
                stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy()
                * 255.0
            ).astype(np.uint8)
            stitched_frames.append(Image.fromarray(frame))

        video_path = os.path.join(
            self.eval_dir,
            f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.mp4",
        )
        save_mp4(stitched_frames, video_path, fps=8)

        local_metrics = torch.tensor(
            [
                float(val_loss),
                float(psnr_rollout_vs_gt),
                float(ssim_rollout_vs_gt),
                float(psnr_rollout_vs_decode),
                float(ssim_rollout_vs_decode),
                float(psnr_decode_vs_gt),
                float(ssim_decode_vs_gt),
                float(action_l2) if action_l2 is not None else -1.0,
                float(action_l1) if action_l1 is not None else -1.0,
            ],
            device=self.accelerator.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)
        action_l2_mean = (
            gathered_metrics[:, 7].mean().item() if action_l2 is not None else None
        )
        action_l1_mean = (
            gathered_metrics[:, 8].mean().item() if action_l1 is not None else None
        )

        if was_training:
            self._set_train_mode()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": video_path,
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
            # Resume must reload onto the SAME sharded topology (ZeRO-1 optimizer shards + per-rank
            # RNG states are world-size-specific) — load_training_state refuses a mismatch.
            "world_size": int(self.accelerator.num_processes),
        }
        compute = getattr(self, "training_flops", None)
        if compute is not None and compute.enabled:
            payload["training_flops"] = compute.state_dict()
        model = getattr(self, "model", None)
        unwrap_model = getattr(self.accelerator, "unwrap_model", None)
        if model is not None and callable(unwrap_model):
            model = unwrap_model(model)
        if getattr(model, "action_interface", None) is not None:
            payload["action_interface"] = model.action_interface
            payload["finetune_source"] = getattr(model, "finetune_source", None)
        identity_hook = getattr(model, "training_state_identity", None)
        if callable(identity_hook):
            payload["model_training_identity"] = identity_hook(
                self.cfg.data.train, self.train_dataset
            )
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def save_checkpoint(self, include_weights: bool = True):
        """Save the weights (``weights/step_*.pt``) and, when due, the full training state.

        include_weights=False = a state-only save (the state grid between weight-grid points)."""
        step_tag = f"step_{self.global_step:06d}"
        compute = getattr(self, "training_flops", None)
        if compute is not None and self.accelerator.is_main_process:
            compute.write_summary(self.output_dir)

        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if include_weights and self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        # Full train state: written on EVERY save when save_optimizer_state is set, otherwise on the
        # explicitly configured coarser grid (state.save_every).
        want_periodic_state = (
            self.state_save_every > 0 and self.global_step % self.state_save_every == 0
        )
        want_state = self.save_optimizer_state or want_periodic_state
        state_path = None
        if want_state:
            state_path = os.path.join(self.state_dir, step_tag)
            ensure_dir(state_path)
            self.accelerator.save_state(output_dir=state_path)
            if self.accelerator.is_main_process:
                self._save_trainer_state(state_path)
        self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "state_path": state_path}

    def _universal_resume(self, state_dir: str, saved_world) -> bool:
        """A full state converted to DeepSpeed's universal format may resume on another GPU count.

        Opt-in (``checkpoint.resume_universal``) and only for a directory written by
        ``scripts/training/convert_zero_universal.py`` whose global batch equals this run's, so the
        sampler offset (``batch_in_epoch x batch x ranks``) still points at the same sample."""
        cfg = getattr(self, "cfg", None)  # trainer stubs in tests carry no (or a plain-namespace) config
        if not isinstance(cfg, DictConfig) or not OmegaConf.select(cfg, "checkpoint.resume_universal", default=False):
            return False
        marker = Path(state_dir) / "universal_conversion.json"
        if not marker.is_file() or not (Path(state_dir) / "pytorch_model/zero/optimizer_state.pt").is_file():
            raise RuntimeError(f"checkpoint.resume_universal needs a converted state; {state_dir} is not one.")
        info = json.loads(marker.read_text())
        if saved_world is not None and int(info["from_world_size"]) != int(saved_world):
            raise RuntimeError("universal_conversion.json and trainer_state.json disagree on the source world size.")
        source_batch = int(info["from_world_size"]) * int(info["from_per_gpu_batch"])
        if source_batch != self.batch_size * int(self.accelerator.num_processes) and OmegaConf.select(
            self.cfg, "checkpoint.resume_universal_any_batch", default=False
        ):
            # Load checks only (one-node runs that save nothing): weights and optimizer state load, the
            # data offset does not carry over.
            logger.warning("[state] universal resume at a different global batch: the data offset is not kept.")
        elif source_batch != self.batch_size * int(self.accelerator.num_processes):
            raise RuntimeError(
                f"Converted state was trained at global batch {source_batch}; this run has "
                f"{self.batch_size} x {self.accelerator.num_processes}. The data offset would shift."
            )
        return True

    def _verify_universal_weights(self, state_dir: str) -> None:
        """Every weight after a universal load must equal the saved bf16 module (fail fast otherwise)."""
        if not self.accelerator.is_main_process:
            self.accelerator.wait_for_everyone()
            return
        saved = torch.load(
            Path(state_dir) / "pytorch_model/mp_rank_00_model_states.pt",
            map_location="cpu",
            weights_only=False,
        )["module"]
        current = self.accelerator.unwrap_model(self.model).state_dict()
        mismatched = [
            name for name, tensor in saved.items()
            if name not in current
            or not torch.equal(current[name].detach().cpu(), tensor.to(current[name].dtype))
        ]
        missing = sorted(set(current) - set(saved))
        if mismatched or missing:
            raise RuntimeError(
                f"Universal resume changed weights: {len(mismatched)} differ (e.g. {mismatched[:3]}), "
                f"{len(missing)} not in the saved module (e.g. {missing[:3]})."
            )
        logger.info("[state] universal resume: all %d saved tensors equal after loading.", len(saved))
        self.accelerator.wait_for_everyone()

    def load_training_state(self, state_dir: str):
        state_file = Path(state_dir) / "trainer_state.json"
        payload = None
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            # Guard BEFORE accelerator.load_state: on a mismatched topology deepspeed would die on a
            # missing/mismatched shard with an opaque error long before any post-load check runs.
            saved_world = payload.get("world_size")
            if saved_world is not None and int(saved_world) != int(
                self.accelerator.num_processes
            ) and not self._universal_resume(state_dir, int(saved_world)):
                raise RuntimeError(
                    f"Resume state {state_dir} was saved with world_size={saved_world} but this run has "
                    f"{self.accelerator.num_processes} processes — ZeRO optimizer shards and per-rank RNG "
                    "states do not retopologize. Resume on the SAME GPU count."
                )

        model = getattr(self, "model", None)
        unwrap_model = getattr(self.accelerator, "unwrap_model", None)
        unwrapped_model = (
            unwrap_model(model) if model is not None and callable(unwrap_model) else model
        )
        if (payload or {}).get("action_interface") != getattr(unwrapped_model, "action_interface", None):
            raise ValueError("Training-state action interface mismatch.")
        identity_hook = getattr(unwrapped_model, "training_state_identity", None)
        model_contract = (
            identity_hook(self.cfg.data.train, self.train_dataset)
            if callable(identity_hook) else None
        )
        if (payload or {}).get("model_training_identity") != model_contract:
            raise ValueError(
                "Model training-state contract mismatch; refusing to restore "
                "different architecture, artifacts, data or losses."
            )
        universal = self._universal_resume(state_dir, (payload or {}).get("world_size"))
        if universal:
            # DeepSpeed reads the flag only while loading: optimizer shards come from the per-parameter
            # universal files, re-partitioned for this world size; later saves stay per-rank.
            self.model._config.load_universal_checkpoint = True
        try:
            self.accelerator.load_state(input_dir=state_dir)
        finally:
            if universal:
                self.model._config.load_universal_checkpoint = False
        if universal:
            self._verify_universal_weights(state_dir)
        if (payload or {}).get("finetune_source") is not None:
            unwrapped_model.finetune_source = payload["finetune_source"]
        if payload is not None:
            self.global_step = int(payload["global_step"])
            compute = getattr(self, "training_flops", None)
            if compute is not None:
                compute.restore(payload.get("training_flops"), step=self.global_step)

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                # Fidelity: the training loop never advances the sampler's epoch — EVERY epoch replays
                # perm(seed) (train() only clears the batch offset on StopIteration; sampler.set_epoch is
                # never called). A faithful resume therefore keeps that same permutation and only skips
                # the already-consumed batches. Do NOT set_epoch_offset here: it would put the resumed
                # run on perm(seed+epoch), silently forking the data order vs the uninterrupted run —
                # exactly the divergence a resume-equivalence check would catch.
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch
                    * self.batch_size
                    * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        compute = getattr(self, "training_flops", None)
        if compute is not None:
            compute.restore(None, step=self.global_step)
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info(
            "Loaded accelerate training state from %s at step=%d",
            state_dir,
            self.global_step,
        )
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_train_mode()

        if self.max_steps is None:
            raise ValueError(
                "`max_steps` must be set before entering the while-step training loop."
            )

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        lr_anneal = getattr(self, "lr_anneal", None)  # trainers built without __init__ (tests) have none
        if lr_anneal is not None:
            # A fork from a constant-LR state or a resume mid-anneal starts on the curve.
            factor = lr_anneal.apply(self.optimizer.param_groups, self.global_step)
            logger.info("LR anneal at step %d: factor %.6f, lr %.3e", self.global_step, factor,
                        float(self.optimizer.param_groups[0]["lr"]))
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()
        compute = getattr(self, "training_flops", None)
        # Time this rank spends waiting for batches between two train logs (data-bound check).
        data_wait, data_wait_start = 0.0, time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                fetch_start = time.perf_counter()
                sample = next(data_iter)
                data_wait += time.perf_counter() - fetch_start
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                train_model = (
                    self.model
                    if hasattr(self.model, "training_loss")
                    else self.accelerator.unwrap_model(self.model)
                )

                compute_context = (
                    compute.measure(self.global_step)
                    if compute is not None else nullcontext()
                )
                with compute_context:
                    with self.accelerator.autocast():
                        loss, loss_dict = train_model.training_loss(sample)
                    if compute is not None:
                        compute.backward()
                    self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    if lr_anneal is not None:
                        lr_anneal.apply(self.optimizer.param_groups, self.global_step)
                    if compute is not None and compute.enabled:
                        compute.finish_step(
                            self.global_step,
                            reduce_sum=self.accelerator.reduce,
                            device=self.accelerator.device,
                        )
                    log_step = (
                        self.log_every > 0
                        and self.global_step % self.log_every == 0
                    )
                    # All ranks collect only the metrics that will be logged.
                    # Keep the existing scalar reductions and logged values.
                    if log_step:
                        global_loss = float(
                            self.accelerator.gather(loss.detach().float().reshape(1))
                            .mean()
                            .item()
                        )
                        global_loss_metrics = {}
                        for key, value in loss_dict.items():
                            metric_tensor = torch.tensor(
                                float(value), device=loss.device, dtype=torch.float32
                            ).reshape(1)
                            global_loss_metrics[key] = float(
                                self.accelerator.gather(metric_tensor).mean().item()
                            )
                        grad_norm_tensor = torch.tensor(
                            grad_norm, device=loss.device, dtype=torch.float32
                        )
                        global_grad_norm = float(
                            self.accelerator.gather(grad_norm_tensor).mean().item()
                        )

                    if log_step and self.accelerator.is_main_process:
                        current_lr = float(self.optimizer.param_groups[0]["lr"])
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join(
                                [
                                    f"{k}={v:.4f}"
                                    for k, v in sorted(global_loss_metrics.items())
                                ]
                            )
                            description += detail_str + " "
                        data_wait_fraction = data_wait / max(time.perf_counter() - data_wait_start, 1e-9)
                        data_wait, data_wait_start = 0.0, time.perf_counter()
                        cuda = getattr(torch, "cuda", None)  # tests stub the torch module
                        peak_mem_gib = (
                            cuda.max_memory_allocated() / 2**30 if cuda is not None and cuda.is_available() else 0.0
                        )
                        description += (
                            "lr=%.2e speed=%.2f step/s, %.2f samples/s data_wait=%.0f%% peak_mem=%.1fGiB eta=%s"
                            % (
                                current_lr,
                                steps_per_sec,
                                steps_per_sec
                                * self.batch_size
                                * self.accelerator.num_processes,
                                100 * data_wait_fraction,
                                peak_mem_gib,
                                eta_str,
                            )
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec
                            * self.batch_size
                            * self.accelerator.num_processes,
                            "performance/data_wait_fraction": data_wait_fraction,
                            "performance/peak_mem_gib": peak_mem_gib,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        if compute is not None:
                            wandb_payload.update(
                                compute.metrics(global_loss_metrics.get("loss_action"))
                            )
                            compute.write_summary(self.output_dir)
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = (
                                "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f"
                                % (
                                    self.global_step,
                                    metrics["val_loss"],
                                    metrics["psnr_rd"],
                                    metrics["ssim_rd"],
                                )
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(
                                    metrics["action_l2"]
                                )
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(
                                    metrics["action_l1"]
                                )
                            self._wandb_log(eval_payload)

                    # Either grid triggers a save: the weights cadence (save_every) or the resume-point
                    # cadence (state.save_every) — the state grid must not silently depend on being a
                    # multiple of the weights grid (save_checkpoint re-derives which parts to write).
                    want_weights_save = (
                        self.save_every > 0 and self.global_step % self.save_every == 0
                    )
                    want_state_save = (
                        self.state_save_every > 0
                        and self.global_step % self.state_save_every == 0
                    )
                    terminal_save_only = (
                        self.skip_periodic_terminal
                        and self.global_step >= self.max_steps
                    )
                    if not terminal_save_only and (want_weights_save or want_state_save):
                        ckpt_info = self.save_checkpoint(include_weights=want_weights_save)
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                                extra={"markup": False},
                            )
                        return

        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
                extra={"markup": False},
            )
