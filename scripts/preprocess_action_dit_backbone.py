# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import argparse
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from vr4wam.models.wan22.action_dit import ActionDiT
from vr4wam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components

_BLOCKS_KEY_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")


def _map_backbone_key_to_video(key: str, video_layer_map: list[int] | None) -> str:
    """Map an action-side backbone key to its video-expert source key.

    With a partial-depth action expert (`mot_layer_indices`), action block j is
    initialized from video block video_layer_map[j] so the interpolated init stays depth-aligned
    with the joint-attention pairing. Non-`blocks.*` keys (time/text embeddings) and the default
    dense case (map=None) pass through unchanged — the released 1:1 behavior.
    """
    if video_layer_map is None:
        return key
    m = _BLOCKS_KEY_RE.match(key)
    if not m:
        return key
    return f"blocks.{video_layer_map[int(m.group(1))]}.{m.group(2)}"


def _resolve_video_layer_map(
    cli_map: str | None, action_cfg: dict[str, Any], video_num_layers: int
) -> list[int] | None:
    """Resolve the action→video layer map from the model yaml (or the CLI override).

    Source of truth = the yaml's `action_dit_config.mot_layer_indices` (the same field the model
    itself consumes). `--video-layer-map` may restate it on the CLI but must then match exactly.
    Returns None for the released dense config (no map anywhere).
    """
    cfg_map = action_cfg.get("mot_layer_indices")
    cfg_list = None if cfg_map is None else [int(x) for x in cfg_map]
    cli_list = None
    if cli_map:
        cli_list = [int(x) for x in str(cli_map).split(",") if str(x).strip() != ""]
    if cli_list is not None and cfg_list is not None and cli_list != cfg_list:
        raise ValueError(
            f"--video-layer-map {cli_list} != model config `mot_layer_indices` {cfg_list}; "
            "the yaml is the source of truth — drop the flag or make them identical."
        )
    layer_map = cli_list if cli_list is not None else cfg_list
    if layer_map is None:
        return None
    if any(b <= a for a, b in zip(layer_map, layer_map[1:])):
        raise ValueError(f"video layer map must be strictly increasing, got {layer_map}")
    if layer_map[0] < 0 or layer_map[-1] >= video_num_layers:
        raise ValueError(
            f"video layer map must lie in [0, {video_num_layers - 1}], got {layer_map}"
        )
    return layer_map


def _parse_dtype(name: str) -> torch.dtype:
    value = str(name).strip().lower()
    if value == "float32":
        return torch.float32
    if value == "float16":
        return torch.float16
    if value == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}. Expected one of: float32, float16, bfloat16.")


def _parse_bool(name: str) -> bool:
    value = str(name).strip().lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Cannot parse bool value: {name}")


def _is_unresolved_interpolation(value: Any) -> bool:
    return isinstance(value, str) and "${" in value and "}" in value


def _resolve_from_video_cfg(value: Any, video_cfg: dict[str, Any]) -> Any:
    if not _is_unresolved_interpolation(value):
        return value
    text = str(value).strip()
    if not (text.startswith("${") and text.endswith("}")):
        return value
    expr = text[2:-1]
    if not expr.startswith("video_dit_config."):
        return value
    key = expr.split(".", 1)[1]
    if key not in video_cfg:
        return value
    resolved = video_cfg[key]
    return value if _is_unresolved_interpolation(resolved) else resolved


def _interpolate_last_dim(tensor: torch.Tensor, new_size: int) -> torch.Tensor:
    if tensor.shape[-1] == new_size:
        return tensor
    flat = tensor.reshape(-1, 1, tensor.shape[-1]).to(torch.float32)
    flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
    return flat.reshape(*tensor.shape[:-1], new_size)


def _resize_tensor_to_shape(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    if tuple(src.shape) == tuple(target_shape):
        return src

    out = src.to(torch.float32)
    while out.ndim < len(target_shape):
        out = out.unsqueeze(0)
    while out.ndim > len(target_shape):
        if out.shape[0] != 1:
            raise ValueError(
                f"Cannot reduce tensor rank for resize: src shape={tuple(src.shape)}, target={target_shape}"
            )
        out = out.squeeze(0)

    for dim, new_size in enumerate(target_shape):
        current_size = out.shape[dim]
        if current_size == new_size:
            continue
        # Permute the target dimension to the end for interpolation
        perm = [i for i in range(out.ndim) if i != dim] + [dim]
        # Construct inverse permutation to restore original order
        inv_perm = [0] * out.ndim
        for i, p in enumerate(perm):
            inv_perm[p] = i
        # Permute, interpolate, and restore original order
        out_perm = out.permute(*perm).contiguous()
        prefix_shape = out_perm.shape[:-1]
        out_perm = _interpolate_last_dim(out_perm, new_size)
        out_perm = out_perm.reshape(*prefix_shape, new_size)
        out = out_perm.permute(*inv_perm).contiguous()

    if tuple(out.shape) != tuple(target_shape):
        raise ValueError(
            f"Resize produced wrong shape for tensor. src={tuple(src.shape)}, target={target_shape}, got={tuple(out.shape)}"
        )
    return out.to(dtype=src.dtype)


def _load_model_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = OmegaConf.load(str(path))
    if "video_dit_config" not in cfg or "action_dit_config" not in cfg:
        raise ValueError(
            f"`{path}` must contain both `video_dit_config` and `action_dit_config` at top level."
        )

    video_cfg = OmegaConf.to_container(cfg.video_dit_config, resolve=False)
    action_cfg = OmegaConf.to_container(cfg.action_dit_config, resolve=False)
    if not isinstance(video_cfg, dict) or not isinstance(action_cfg, dict):
        raise ValueError("`video_dit_config` and `action_dit_config` must resolve to dicts.")

    if _is_unresolved_interpolation(video_cfg.get("action_dim")):
        print("[WARN] `video_dit_config.action_dim` is unresolved; defaulting to 7 for preprocessing.")
        video_cfg["action_dim"] = 7

    if _is_unresolved_interpolation(action_cfg.get("action_dim")):
        print("[WARN] `action_dit_config.action_dim` is unresolved; defaulting to 7 for preprocessing.")
        action_cfg["action_dim"] = 7

    for key in ["num_heads", "attn_head_dim", "num_layers", "text_dim", "freq_dim"]:
        action_cfg[key] = _resolve_from_video_cfg(action_cfg.get(key), video_cfg)

    return video_cfg, action_cfg, cfg


def _require_int_config(cfg: dict[str, Any], key: str) -> int:
    value = cfg.get(key)
    if _is_unresolved_interpolation(value):
        raise ValueError(f"`{key}` is unresolved interpolation: {value}")
    return int(value)


def _require_float_config(cfg: dict[str, Any], key: str) -> float:
    value = cfg.get(key)
    if _is_unresolved_interpolation(value):
        raise ValueError(f"`{key}` is unresolved interpolation: {value}")
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess ActionDiT backbone weights from WanVideoDiT and save as .pt payload."
    )
    parser.add_argument("--model-config", required=True, help="Path to model yaml, e.g. configs/model/vr4wam.yaml")
    parser.add_argument("--output", required=True, help="Output .pt path for preprocessed ActionDiT backbone.")
    parser.add_argument("--device", default="cpu", help="Device for loading model and preprocessing.")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument(
        "--apply-alpha-scaling",
        default="true",
        help="Whether to apply alpha=sqrt(dv/da) when the last dimension is resized (true/false). Default: true.",
    )
    parser.add_argument(
        "--video-layer-map",
        default=None,
        help="Optional comma list mapping action block j -> video layer (partial-depth action expert, "
        "e.g. '1,3,5,...,29' for 15 blocks on the odd layers). Normally OMIT it — the map is read from the model "
        "yaml's `action_dit_config.mot_layer_indices`; when both are given they must match.",
    )
    parser.add_argument(
        "--redirect-common-files",
        default="auto",
        choices=["auto", "true", "false"],
        help="Override the yaml's `redirect_common_files` for component loading. An environment that "
        "holds the ORIGINAL Wan-AI files (Wan2.2_VAE.pth etc.) and NO DiffSynth-Studio converted-safetensors "
        "dir MUST pass `false` (the trainer forces the same via the "
        "`model.redirect_common_files=false` CLI override; otherwise the redirected VAE path fails "
        "with `wan_video_vae File: []`). `auto` (default) = use the yaml value.",
    )
    args = parser.parse_args()

    model_config_path = Path(args.model_config)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    apply_alpha_scaling = _parse_bool(args.apply_alpha_scaling)

    video_cfg, action_cfg, cfg = _load_model_config(model_config_path)
    torch_dtype = _parse_dtype(args.dtype)
    if args.redirect_common_files == "auto":
        redirect_common_files = _parse_bool(cfg.get("redirect_common_files", False))
    else:
        redirect_common_files = _parse_bool(args.redirect_common_files)

    int_fields = ["hidden_dim", "action_dim", "ffn_dim", "num_layers", "num_heads", "attn_head_dim", "text_dim", "freq_dim"]
    for key in int_fields:
        action_cfg[key] = _require_int_config(action_cfg, key)
    action_cfg["eps"] = _require_float_config(action_cfg, "eps")

    print(f"[INFO] Loaded model config from {model_config_path}. "
          f"Preprocessing ActionDiT backbone with dtype={torch_dtype} on device={args.device}, "
          f"apply_alpha_scaling={apply_alpha_scaling}.")
    components = load_wan22_ti2v_5b_components(
        device=args.device,
        torch_dtype=torch_dtype,
        model_id=cfg.get("model_id", "Wan-AI/Wan2.2-TI2V-5B"),
        tokenizer_model_id=cfg.get("tokenizer_model_id", "Wan-AI/Wan2.1-T2V-1.3B"),
        redirect_common_files=redirect_common_files,
        dit_config=video_cfg,
        load_text_encoder=False,
    )
    video_expert = components.dit

    action_expert = ActionDiT(**action_cfg).to(device=args.device, dtype=torch_dtype)
    if int(action_cfg["num_heads"]) != int(video_expert.num_heads):
        raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
    if int(action_cfg["attn_head_dim"]) != int(video_expert.attn_head_dim):
        raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
    video_layer_map = _resolve_video_layer_map(args.video_layer_map, action_cfg, len(video_expert.blocks))
    if video_layer_map is None:
        if int(action_cfg["num_layers"]) != int(len(video_expert.blocks)):
            raise ValueError(
                "ActionDiT `num_layers` must match video expert (or declare `mot_layer_indices` "
                "in the model yaml for a partial-depth action expert)."
            )
    elif len(video_layer_map) != int(action_cfg["num_layers"]):
        raise ValueError(
            f"video layer map length {len(video_layer_map)} != ActionDiT num_layers {action_cfg['num_layers']}."
        )
    else:
        print(f"[INFO] Partial-depth action expert: block j <- video layer {video_layer_map}.")

    action_state = action_expert.state_dict()
    video_state = video_expert.state_dict()
    backbone_keys = ActionDiT.backbone_key_set(action_state.keys())

    backbone_state_dict: dict[str, torch.Tensor] = {}
    copied = 0
    interpolated = 0
    for key in sorted(backbone_keys):
        src_key = _map_backbone_key_to_video(key, video_layer_map)
        if src_key not in video_state:
            raise ValueError(f"Key `{src_key}` (source for `{key}`) not found in video expert state dict.")
        src = video_state[src_key]
        target = action_state[key]
        if tuple(src.shape) == tuple(target.shape):
            value = src
            copied += 1
        else:
            value = _resize_tensor_to_shape(src, tuple(target.shape))
            if apply_alpha_scaling and src.ndim >= 2 and src.shape[-1] != target.shape[-1]:
                alpha = (float(src.shape[-1]) / float(target.shape[-1])) ** 0.5
                value = value.to(torch.float32) * alpha
            interpolated += 1
        backbone_state_dict[key] = value.detach().to(dtype=target.dtype, device="cpu").contiguous()

    payload = {
        "policy": {
            "skip_prefixes": list(ActionDiT.ACTION_BACKBONE_SKIP_PREFIXES),
            "alpha_scaling": bool(apply_alpha_scaling),
            "interpolation": "sequential_1d_linear_align_corners_true",
            # Partial-depth action expert: block j initialized from video block video_layer_map[j] (None = dense 1:1).
            "video_layer_map": (list(video_layer_map) if video_layer_map is not None else None),
        },
        "backbone_state_dict": backbone_state_dict,
        "meta": {
            "hidden_dim": int(action_cfg["hidden_dim"]),
            "ffn_dim": int(action_cfg["ffn_dim"]),
            "num_layers": int(action_cfg["num_layers"]),
            "num_heads": int(action_cfg["num_heads"]),
            "attn_head_dim": int(action_cfg["attn_head_dim"]),
            "text_dim": int(action_cfg["text_dim"]),
            "freq_dim": int(action_cfg["freq_dim"]),
            "eps": float(action_cfg["eps"]),
        },
    }
    torch.save(payload, str(output_path))

    skipped = len(action_state) - len(backbone_keys)
    print(
        "[INFO] Saved ActionDiT backbone payload to "
        f"{output_path} (copied={copied}, interpolated={interpolated}, skipped={skipped})."
    )


if __name__ == "__main__":
    main()
