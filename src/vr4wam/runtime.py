# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import logging
import os
import hashlib
import json
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from PIL import Image
import numpy as np
from einops import repeat
from omegaconf import OmegaConf

from .trainer import Wan22Trainer
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed, set_initialization_seed
from .utils.video_io import save_mp4
from .utils import misc

logger = get_logger(__name__)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    if not isinstance(mixed_precision, str):
        raise ValueError(f"`mixed_precision` must be str, got {type(mixed_precision)}")
    key = mixed_precision.strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def create_vr4wam(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    variant: str = "base",
    variant_config=None,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    variant = str(variant).lower()
    if variant == "base":
        from .models.wan22.vr4wam import VR4WAM as model_cls
    elif variant == "predictive_prefill":
        from .models.wan22.vr4wam_predictive_prefill import VR4WAMPredictivePrefill as model_cls
    elif variant == "future_state":
        from .models.wan22.vr4wam_future_state import VR4WAMFutureState as model_cls
    elif variant == "composition":
        from .models.wan22.vr4wam_composition import VR4WAMComposition as model_cls
    elif variant == "small_world_composition":
        from .research.representation.small_world_composition import VR4WAMSmallWorldComposition as model_cls
    else:
        raise ValueError(
            f"Unknown VR4WAM variant '{variant}'; expected 'base', "
            "'predictive_prefill', 'future_state', 'composition' or 'small_world_composition'."
        )

    if isinstance(variant_config, DictConfig):
        variant_config = OmegaConf.to_container(variant_config, resolve=True)
    if variant_config is None:
        variant_config = {}
    if not isinstance(variant_config, dict):
        raise ValueError(f"`variant_config` must resolve to a dict, got {type(variant_config)}")
    if variant == "base" and variant_config:
        raise ValueError("The base VR4WAM variant does not accept `variant_config`.")

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for VR4WAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return model_cls.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        **variant_config,
    )


def build_datasets(data_cfg: DictConfig):
    train_ds = instantiate(data_cfg.train)
    if data_cfg.get("val") is None:
        val_ds = train_ds
    else:
        train_stats_path = data_cfg.train.get("pretrained_norm_stats")
        default_stats_path = os.path.join(misc.get_work_dir(), "dataset_stats.json")
        val_stats_path = data_cfg.val.get("pretrained_norm_stats")
        pretrained_norm_stats = val_stats_path or train_stats_path or default_stats_path
        logger.info("Building val dataset with pretrained_norm_stats: %s", pretrained_norm_stats)
        val_ds = instantiate(data_cfg.val, pretrained_norm_stats=pretrained_norm_stats)
    return train_ds, val_ds


def _resolve_train_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    device_count = torch.cuda.device_count()
    if device_count <= 1:
        return "cuda:0"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank < 0 or local_rank >= device_count:
        return "cuda:0"
    return f"cuda:{local_rank}"


def _resolve_training_seeds(cfg: DictConfig) -> tuple[int, int, int]:
    train_seed = int(cfg.seed)
    model_init_seed = int(
        OmegaConf.select(cfg, "model_init_seed", default=train_seed)
    )
    injection_init_seed = int(
        OmegaConf.select(cfg, "injection_init_seed", default=model_init_seed)
    )
    return model_init_seed, injection_init_seed, train_seed


def _sampled_parameter_fingerprint(named_parameters) -> dict | None:
    """Return a cheap initialization fingerprint without copying whole large modules."""
    entries = sorted(list(named_parameters), key=lambda item: item[0])
    if not entries:
        return None

    digest = hashlib.sha256()
    total_elements = 0
    for name, parameter in entries:
        tensor = parameter.detach()
        numel = int(tensor.numel())
        total_elements += numel
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        if numel == 0:
            continue
        sample_count = min(16, numel)
        if sample_count == 1:
            positions = [0]
        else:
            positions = [
                index * (numel - 1) // (sample_count - 1)
                for index in range(sample_count)
            ]
        flat = tensor.reshape(-1)
        indices = torch.tensor(positions, device=flat.device, dtype=torch.long)
        sample = flat.index_select(0, indices).to(dtype=torch.float32, device="cpu")
        digest.update(sample.numpy().tobytes())

    return {
        "sha256": digest.hexdigest(),
        "tensor_count": len(entries),
        "element_count": total_elements,
        "sample_values_per_tensor": 16,
    }


def _initialization_fingerprints(model) -> dict:
    base_parameters = []
    action_expert = getattr(model, "action_expert", None)
    for name in ("action_encoder", "head"):
        module = getattr(action_expert, name, None)
        if module is not None:
            base_parameters.extend(
                (f"action_expert.{name}.{key}", value)
                for key, value in module.named_parameters()
            )
    proprio_encoder = getattr(model, "proprio_encoder", None)
    if proprio_encoder is not None:
        base_parameters.extend(
            (f"proprio_encoder.{key}", value)
            for key, value in proprio_encoder.named_parameters()
        )

    injection_parameters = []
    injection = getattr(model, "injection", None)
    if injection is not None:
        coupling = injection.coupling
        injection_parameters.extend(
            (f"coupling.{key}", value)
            for key, value in coupling.named_parameters()
        )
        if getattr(coupling, "is_expert_coupling", False):
            injection_parameters.extend(
                (f"expert.{key}", value)
                for key, value in coupling.expert.named_parameters()
            )

    return {
        "base_random_canary": _sampled_parameter_fingerprint(base_parameters),
        "injection_canary": _sampled_parameter_fingerprint(injection_parameters),
    }


def _is_main_training_process() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank()) == 0
    rank = os.environ.get(
        "RANK", os.environ.get("SLURM_PROCID", os.environ.get("LOCAL_RANK", "0"))
    )
    return int(rank) == 0


def _record_initialization_protocol(
    cfg: DictConfig,
    model,
    *,
    model_init_seed: int,
    injection_init_seed: int,
    train_seed: int,
) -> None:
    if not _is_main_training_process():
        return
    payload = {
        "version": 1,
        "model_init_seed": model_init_seed,
        "injection_init_seed": injection_init_seed,
        "train_seed": train_seed,
        "resume": None if cfg.resume is None else str(cfg.resume),
        "fingerprint_timing": "after model/extensions construction, before weight-only resume load",
        **_initialization_fingerprints(model),
    }
    if getattr(model, "backbone_initialization", None) is not None:
        payload["backbone_initialization"] = model.backbone_initialization
    path = Path(cfg.output_dir) / "initialization_protocol.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    logger.info("[seed-protocol] %s", json.dumps(payload, sort_keys=True))


def run_training(cfg: DictConfig):
    if OmegaConf.select(cfg, "init.name") == "finetune" and not OmegaConf.select(cfg, "finetune_checkpoint"):
        # init=finetune (the *_finetune benchmarks) skips the Wan2.2 weights: without a checkpoint the run would
        # silently train from random weights.
        raise ValueError(
            "This benchmark fine-tunes a pretrained model: pass finetune_checkpoint=<weights file>, or a released "
            "model such as finetune_checkpoint=hf://Robbyant-Research/VR4WAM/pretrain/wan_vae."
        )
    finetune_ckpt = OmegaConf.select(cfg, "finetune_checkpoint")
    if finetune_ckpt:
        from .hub import use_hub_interfaces

        use_hub_interfaces(cfg, finetune_ckpt)

    setup_logging(
        log_level=logging.INFO,
        is_main_process=torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True,
    )
    misc.register_work_dir(cfg.output_dir)
    config_payload = OmegaConf.to_container(cfg, resolve=True)
    with open(Path(cfg.output_dir) / "config.yaml", "w") as f:
        OmegaConf.save(config_payload, f)

    model_device = _resolve_train_device()
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)
    model_init_seed, injection_init_seed, train_seed = _resolve_training_seeds(cfg)
    logger.info(
        "[seed-protocol] model_init_seed=%d injection_init_seed=%d train_seed=%d",
        model_init_seed,
        injection_init_seed,
        train_seed,
    )

    # Base-model construction includes intentionally random ActionDiT input/output
    # heads and the proprio encoder. Seed it before instantiate, identically on all
    # ranks, so changing the training seed does not silently change the base model.
    set_initialization_seed(model_init_seed, namespace="MODEL_INIT")
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)

    # Research extensions own a separate deterministic stream. Their construction
    # can consume arbitrary RNG without changing either the base init or training RNG.
    set_initialization_seed(injection_init_seed, namespace="INJECTION_INIT")
    from .research.multiview import maybe_attach_multiview
    maybe_attach_multiview(model, cfg)

    _record_initialization_protocol(
        cfg,
        model,
        model_init_seed=model_init_seed,
        injection_init_seed=injection_init_seed,
        train_seed=train_seed,
    )

    # Dataset construction and every subsequent stochastic training operation use
    # the rank-offset training stream. Wan22Trainer resets this stream once more
    # after Accelerator initialization, which is intentional and idempotent.
    set_global_seed(train_seed)
    train_ds, val_ds = build_datasets(cfg.data)

    trainer_class = Wan22Trainer
    if cfg.get("trainer_class") is not None:
        from hydra.utils import get_class

        trainer_class = get_class(str(cfg.trainer_class))
    trainer = trainer_class(
        cfg=cfg,
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
    )
    trainer.train()

def run_inference(cfg: DictConfig):
    finetune_ckpt = OmegaConf.select(cfg, "finetune_checkpoint")
    if finetune_ckpt:
        from .hub import use_hub_interfaces

        use_hub_interfaces(cfg, finetune_ckpt)

    setup_logging(log_level=logging.INFO)
    inference_cfg = cfg.inference
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    checkpoint_path = inference_cfg.get("checkpoint_path")
    if checkpoint_path:
        from .hub import resolve_checkpoint, use_hub_interfaces

        use_hub_interfaces(cfg, checkpoint_path)
        checkpoint_path = resolve_checkpoint(checkpoint_path)

    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(inference_cfg.device))
    if checkpoint_path:
        ckpt = Path(checkpoint_path)
        if ckpt.exists():
            logger.info("Loading finetuned checkpoint: %s", checkpoint_path)
            model.load_checkpoint(checkpoint_path)
        else:
            logger.warning("Checkpoint not found, skipping load: %s", checkpoint_path)
    model.eval()

    def center_crop_resize(img: Image, width: int, height: int) -> Image.Image:
        src_w, src_h = img.size
        scale = max(width / src_w, height / src_h)
        resized = img.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
        rw, rh = resized.size
        left = max((rw - width) // 2, 0)
        top = max((rh - height) // 2, 0)
        return resized.crop((left, top, left + width, top + height))

    input_image = Image.open(str(inference_cfg.input_image_path)).convert("RGB")
    input_image = center_crop_resize(input_image, width=inference_cfg.width, height=inference_cfg.height)
    arr = np.array(input_image, dtype=np.float32)
    x = torch.from_numpy(arr)
    x = x.to(device=model.device, dtype=model.torch_dtype)
    x = x * (2.0 / 255.0) - 1.0
    x = repeat(x, "H W C -> B C H W", B=1)
    output_mp4 = str(inference_cfg.output_mp4)

    infer_kwargs = {
        "prompt": str(inference_cfg.prompt),
        "negative_prompt": str(inference_cfg.negative_prompt),
        "text_cfg_scale": float(inference_cfg.text_cfg_scale),
        "action_cfg_scale": float(inference_cfg.action_cfg_scale),
        "input_image": x,
        "num_frames": int(inference_cfg.num_frames),
        "num_inference_steps": int(inference_cfg.num_inference_steps),
        "sigma_shift": None if inference_cfg.get("sigma_shift") is None else float(inference_cfg.sigma_shift),
        "seed": int(inference_cfg.seed),
        "rand_device": str(inference_cfg.rand_device),
        "tiled": bool(inference_cfg.tiled),
    }

    infer_out = model.infer(**infer_kwargs)
    video = infer_out["video"]
    save_mp4(video, output_mp4, fps=15)
    logger.info("Saved inference video to %s", output_mp4)
    return output_mp4
