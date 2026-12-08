# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from vr4wam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


def _injection_allows_omitted_policy_video(injection, sample: dict) -> bool:
    """Require every loss branch to have independent RGB or exact targets."""
    branches = getattr(injection, "branches", None)
    if branches is None:
        active_branches = (injection,)
    else:
        values = getattr(branches, "values", None)
        if values is None:
            return False
        active_branches = tuple(values())
        if not active_branches:
            return False

    for branch in active_branches:
        teacher = getattr(branch, "teacher", None)
        coupling = getattr(branch, "coupling", None)
        teacher_video_key = str(getattr(teacher, "video_key", "video"))
        has_independent_teacher_rgb = teacher_video_key != "video" and isinstance(
            sample.get(teacher_video_key), torch.Tensor
        )
        prefetched_target_key = str(getattr(teacher, "prefetched_target_key", ""))
        has_prefetched_teacher_target = bool(prefetched_target_key) and isinstance(
            sample.get(prefetched_target_key), torch.Tensor
        )
        is_loss_coupling = not bool(
            getattr(coupling, "is_input_coupling", False)
            or getattr(coupling, "is_expert_coupling", False)
        )
        if not (
            is_loss_coupling
            and (has_independent_teacher_rgb or has_prefetched_teacher_target)
        ):
            return False
    return True


class VR4WAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    model_variant = "base"

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError(
                    "`text_dim` is required when `text_encoder` is not loaded."
                )
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(
                torch_dtype
            )
        else:
            self.proprio_encoder = None
        # REPA/VFM injection seam: optional aux module attached post-construction by runtime; None => baseline (bit-identical).
        self.injection = None
        # Multi-view encoder seam: optional per-view VAE encode + latent fusion + view tag,
        # attached post-construction by runtime; None => the baseline (bit-identical).
        self.multiview = None
        # Pure-infrastructure seam: an exact frozen-VAE cache is attached by the
        # trainer only when explicitly configured. None keeps the released VAE path.
        self.video_latent_cache = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)

        self.to(self.device)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
    ):
        if video_dit_config is None:
            raise ValueError(
                "`video_dit_config` is required for VR4WAM.from_wan22_pretrained()."
            )
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for VR4WAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError(
                "ActionDiT `num_heads` must match video expert for MoT mixed attention."
            )
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError(
                "ActionDiT `attn_head_dim` must match video expert for MoT mixed attention."
            )
        # Partial-depth action-expert seam: an action expert with `mot_layer_indices` (e.g. 15 blocks joined
        # at a subset of the 30 video layers) is exempt from the dense equal-depth contract; its map
        # must instead fit inside the video depth (MoT.__init__ re-validates the full map).
        action_layer_indices = getattr(action_expert, "mot_layer_indices", None)
        if action_layer_indices is None:
            if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
                raise ValueError("ActionDiT `num_layers` must match video expert.")
        elif int(max(action_layer_indices)) >= int(len(video_expert.blocks)):
            raise ValueError(
                "ActionDiT `mot_layer_indices` must be < video expert depth "
                f"({len(video_expert.blocks)}), got max {max(action_layer_indices)}."
            )

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN"
                if skip_dit_load_from_pretrain
                else action_dit_pretrained_path
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(
                f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}"
            )
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)  # [B, 1, D]
        proprio_mask = torch.ones(
            (context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device
        )
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(
        self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    ):
        def _enc(v):
            return self.vae.encode(
                v,
                device=self.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )

        # Multi-view seam (inert when multiview is None): encode each camera
        # view independently, then merge latents back to the concat shape.
        if getattr(self, "multiview", None) is not None:
            return self.multiview.encode_and_merge(video_tensor, _enc)
        return _enc(video_tensor)

    @torch.no_grad()
    def _encode_input_image_latents_tensor(
        self,
        input_image: torch.Tensor,
        tiled=False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if (
            input_image.ndim != 4
            or input_image.shape[0] != 1
            or input_image.shape[1] != 3
        ):
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )

        def _enc(img):
            image = img.to(device=self.device)[0].unsqueeze(1)
            z = self.vae.encode(
                [image],
                device=self.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            if isinstance(z, list):
                z = z[0].unsqueeze(0)
            return z

        # Multi-view seam (inert when multiview is None): encode each camera
        # view of the input image independently, then merge latents.
        if getattr(self, "multiview", None) is not None:
            return self.multiview.encode_and_merge(input_image, _enc)
        return _enc(input_image)

    def _decode_latents(
        self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    ):
        def _dec(z):
            return self.vae.decode(
                z,
                device=self.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )

        # Multi-view seam (inert when off / concat): decode each view's latent independently and concat —
        # symmetric to the per-view ENCODE. Without it a per-view-encoded latent decoded jointly breaks the VAE
        # round-trip (seam artifacts -> low eval ssim_dg). Video-only: the action path never decodes.
        mv = getattr(self, "multiview", None)
        video_tensor = (
            mv.decode_and_merge(latents, _dec) if mv is not None else _dec(latents)
        )
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample.get("video")
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "VR4WAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        image_is_pad = sample.get("image_is_pad", None)
        cache_indices = sample.get("video_latent_cache_index")
        prefetched_latents = sample.get("video_latent_cache_latents")

        if video is None:
            if prefetched_latents is None or cache_indices is None:
                raise RuntimeError(
                    "A sample without raw video requires worker-prefetched exact "
                    "latents and their cache indices."
                )
            if not isinstance(prefetched_latents, torch.Tensor):
                raise TypeError(
                    "A sample without raw video requires worker-prefetched latents "
                    "as a torch.Tensor."
                )
            if self.video_latent_cache is None:
                raise RuntimeError(
                    "A sample without raw video requires an attached video-latent cache."
                )
            injection = getattr(self, "injection", None)
            if injection is not None and not _injection_allows_omitted_policy_video(
                injection, sample
            ):
                raise RuntimeError(
                    "A sample without raw video is incompatible with VFM "
                    "injection: raw-video omission requires every active branch "
                    "to be loss-only and use independent RGB or an exact "
                    "prefetched teacher target."
                )
            if image_is_pad is None or image_is_pad.ndim != 2:
                raise ValueError(
                    "A sample without raw video requires `image_is_pad` as [B, T]."
                )
            batch_size, num_frames = image_is_pad.shape
        else:
            if video.ndim != 5:
                raise ValueError(
                    f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}"
                )
            if video.shape[1] != 3:
                raise ValueError(
                    f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}"
                )
            batch_size, _, num_frames, height, width = video.shape
            if height % 16 != 0 or width % 16 != 0:
                raise ValueError(
                    f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
                )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(
                f"Video T must be > 1 for action-conditioned training, got T={num_frames}"
            )

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for VR4WAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(
                f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}"
            )
        if action.shape[0] != batch_size:
            raise ValueError(
                f"`sample['action']` batch size {action.shape[0]} != {batch_size}."
            )
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if (
                action_is_pad.shape[0] != batch_size
                or action_is_pad.shape[1] != action_horizon
            ):
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if (
                image_is_pad.shape[0] != batch_size
                or image_is_pad.shape[1] != num_frames
            ):
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )

        if cache_indices is not None:
            cache_index_tensor = torch.as_tensor(cache_indices)
            if (
                cache_index_tensor.ndim != 1
                or cache_index_tensor.shape[0] != batch_size
            ):
                raise ValueError(
                    "Video-latent cache indices must be [B], got "
                    f"{tuple(cache_index_tensor.shape)} for batch size {batch_size}."
                )
        if prefetched_latents is not None:
            if cache_indices is None:
                raise RuntimeError(
                    "Prefetched video latents require their cache indices."
                )
            if self.video_latent_cache is None:
                raise RuntimeError(
                    "Sample carries prefetched video latents but no cache is attached."
                )
            if tiled:
                raise ValueError(
                    "Frozen VAE latent cache was built for the non-tiled encoder path."
                )
            if not isinstance(prefetched_latents, torch.Tensor):
                raise TypeError("Prefetched video latents must be a torch.Tensor.")
            if prefetched_latents.dtype != self.torch_dtype:
                raise ValueError(
                    "Prefetched video latents changed dtype: "
                    f"{prefetched_latents.dtype} != {self.torch_dtype}."
                )
            input_latents = prefetched_latents.to(
                device=self.device,
                dtype=self.torch_dtype,
                non_blocking=True,
            )
            if input_latents.ndim != 5 or input_latents.shape[0] != batch_size:
                raise ValueError(
                    "Prefetched video latents must be [B,C,T,H,W] with the current "
                    f"batch size {batch_size}, got {tuple(input_latents.shape)}."
                )
            expected_shape = tuple(self.video_latent_cache.latent_shape)
            if tuple(input_latents.shape[1:]) != expected_shape:
                raise ValueError(
                    "Prefetched video latent shape mismatch: "
                    f"{tuple(input_latents.shape[1:])} != {expected_shape}."
                )
        elif cache_indices is None:
            input_video = video.to(
                device=self.device, dtype=self.torch_dtype, non_blocking=True
            )
            input_latents = self._encode_video_latents(input_video, tiled=tiled)
        else:
            if self.video_latent_cache is None:
                raise RuntimeError(
                    "sample carries video_latent_cache_index but no cache is attached."
                )
            if tiled:
                raise ValueError(
                    "Frozen VAE latent cache was built for the non-tiled encoder path."
                )
            input_latents = self.video_latent_cache.get_batch(
                cache_indices,
                device=self.device,
                dtype=self.torch_dtype,
                non_blocking=True,
            )
            if input_latents.ndim != 5 or input_latents.shape[0] != batch_size:
                raise ValueError(
                    "Cached video latents must be [B,C,T,H,W] with the current batch "
                    f"size {batch_size}, got {tuple(input_latents.shape)}."
                )
            expected_shape = tuple(self.video_latent_cache.latent_shape)
            if tuple(input_latents.shape[1:]) != expected_shape:
                raise ValueError(
                    "Cached video latent shape mismatch: "
                    f"{tuple(input_latents.shape[1:])} != {expected_shape}."
                )

        if cache_indices is not None:
            temporal_factor = int(self.vae.temporal_downsample_factor)
            if temporal_factor <= 0:
                raise ValueError(
                    "vae.temporal_downsample_factor must be positive, got "
                    f"{temporal_factor}."
                )
            if (num_frames - 1) % temporal_factor != 0:
                raise ValueError(
                    "Cached-video temporal metadata is incompatible with the VAE: "
                    f"num_frames={num_frames}, factor={temporal_factor}."
                )
            expected_latent_steps = 1 + (num_frames - 1) // temporal_factor
            if input_latents.shape[2] != expected_latent_steps:
                raise ValueError(
                    "Cached-video temporal metadata does not match cached latents: "
                    f"latent steps={input_latents.shape[2]}, expected "
                    f"{expected_latent_steps} from {num_frames} frames."
                )

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        context_mask = context_mask.to(
            device=self.device, dtype=torch.bool, non_blocking=True
        )
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError(
                    "`sample['proprio']` is required when `proprio_dim` is enabled."
                )
            if proprio.ndim != 3:
                raise ValueError(
                    f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}"
                )
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :]  # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        vfm_seq_len: int = 0,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros(
            (total_seq_len, total_seq_len), dtype=torch.bool, device=device
        )

        # video -> video
        mask[:video_seq_len, :video_seq_len] = (
            self.video_expert.build_video_to_video_mask(
                video_seq_len=video_seq_len,
                video_tokens_per_frame=video_tokens_per_frame,
                device=device,
            )
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> first-frame video only
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mask[video_seq_len:, :first_frame_tokens] = True
        if vfm_seq_len <= 0:
            return mask

        z_start = total_seq_len
        full_seq_len = total_seq_len + int(vfm_seq_len)
        full = torch.zeros(
            (full_seq_len, full_seq_len), dtype=torch.bool, device=device
        )
        full[:total_seq_len, :total_seq_len] = mask
        # z -> z
        full[z_start:, z_start:] = True
        # video -> z (all video tokens read the current observation's z_Φ)
        full[:video_seq_len, z_start:] = True
        # action -> z (direct read — the un-mediated path fusion does not have)
        full[video_seq_len:z_start, z_start:] = True
        # z -> video first-frame tokens only (clean in training AND at prefill)
        full[z_start:, :first_frame_tokens] = True
        # z -> action stays False (see above).
        return full

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(
            pred_video.float(), target_video.float(), reduction="none"
        ).mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(
                f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}."
            )
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(
            image_is_pad.shape[0], -1, temporal_factor
        ).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(
            device=video_loss_token.device, dtype=video_loss_token.dtype
        )
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_video
        )
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_video
        )

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(
            action, noise_action, timestep_action
        )
        target_action = self.train_action_scheduler.training_target(
            action, noise_action, timestep_action
        )

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            multiview=self.multiview,
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        taps_out = {} if self.injection is not None else None
        tap_layers = self.injection.tap_layers if self.injection is not None else None
        # Fusion seam (inert when injection is None or the coupling is loss-type):
        # input couplings condition the video expert on the CURRENT frame's z_Φ.
        fusion_payload = (
            self.injection.build_fusion_payload(sample, video_pre["meta"])
            if self.injection is not None
            else None
        )
        # MoT-expert seam (inert when None = baseline/REPA/fusion): the frozen
        # teacher's CURRENT-frame z_Φ enters as a registered third expert's stream
        # in the joint attention (registered by `build_injection` at attach time).
        expert_tokens = (
            self.injection.build_expert_tokens(sample, video_pre["meta"])
            if self.injection is not None
            else None
        )
        (
            embeds_all,
            freqs_all,
            context_all,
            t_mod_all,
            vfm_seq_len,
        ) = self._assemble_mot_inputs(video_pre, action_pre, expert_tokens)
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
            vfm_seq_len=vfm_seq_len,
        )
        tokens_out = self.mot(
            embeds_all=embeds_all,
            attention_mask=attention_mask,
            freqs_all=freqs_all,
            context_all=context_all,
            t_mod_all=t_mod_all,
            tap_layers=tap_layers,
            taps_out=taps_out,
            fusion_payload=fusion_payload,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_token = F.mse_loss(
            pred_action.float(), target_action.float(), reduction="none"
        ).mean(dim=2)  # [B, T]
        if action_is_pad is not None:
            valid = (~action_is_pad).to(
                device=action_loss_token.device, dtype=action_loss_token.dtype
            )
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = (
            self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        )
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        if self.injection is not None:
            inj_loss, inj_metrics = self.injection(taps_out, video_pre["meta"], sample)
            loss_total = loss_total + inj_loss
            loss_dict.update(inj_metrics)
        return loss_total, loss_dict

    def _injection_payload_sample(
        self, input_image: torch.Tensor, past_video: Optional[torch.Tensor] = None
    ) -> dict:
        """Pseudo-sample for the inference-side injection payload builders.

        ``past_video`` (per-clip teachers only): the causal history window
        ``[1, 3, K, H, W]`` (oldest → NOW) from the eval worker's rolling
        replan-boundary buffer; ``None`` for per-frame teachers — the builders
        then use the observation frame, exactly as before.
        """
        sample = {"video": input_image.unsqueeze(2)}
        if past_video is not None:
            if past_video.ndim == 4:
                past_video = past_video.unsqueeze(0)
            if past_video.ndim != 5 or past_video.shape[1] != 3:
                raise ValueError(
                    f"`past_video` must be [1,3,K,H,W] or [3,K,H,W], got {tuple(past_video.shape)}"
                )
            sample["past_video"] = past_video.to(
                device=self.device, dtype=self.torch_dtype
            )
        return sample

    def _fusion_payload_for_image(
        self, input_image: torch.Tensor, past_video: Optional[torch.Tensor] = None
    ):
        """Inference-side fusion payload from the CURRENT observation (None when off).

        Fusion seam (inert when no injection / a loss-type coupling is attached):
        mirrors the training seam in ``training_loss`` — the conditioning frame at
        inference IS the observation image (per-clip teachers additionally take
        ``past_video``, the rolling causal window). The token grid is
        derived exactly as ``pre_dit`` derives it (VAE latent spatial size over
        the DiT patch size), so z_Φ lands on the same ``(h, w)`` grid as the
        video tokens. Computed ONCE per environment step / generation call,
        outside the denoising loop.
        """
        if self.injection is None:
            return None
        latent_h = int(input_image.shape[-2]) // int(self.vae.upsampling_factor)
        latent_w = int(input_image.shape[-1]) // int(self.vae.upsampling_factor)
        patch = self.video_expert.patch_size  # (pt, ph, pw) = (1, 2, 2)
        return self.injection.build_fusion_payload(
            self._injection_payload_sample(input_image, past_video),
            {
                "grid_size": (1, latent_h // int(patch[1]), latent_w // int(patch[2])),
                "batch_size": int(input_image.shape[0]),
            },
        )

    def _expert_tokens_for_image(
        self, input_image: torch.Tensor, past_video: Optional[torch.Tensor] = None
    ):
        """Inference-side MoT-expert stream from the CURRENT observation (None when off).

        MoT-expert seam — the twin of ``_fusion_payload_for_image``:
        same grid derivation, same build-once-per-environment-step semantics (and
        the same optional ``past_video`` causal window for per-clip teachers); the
        product is the third expert's stream inputs (tokens + t=0 modulation)
        instead of fusion K/V. The z RoPE freqs are sliced from the video
        expert's frame-0 freqs at the call sites.
        """
        if self.injection is None:
            return None
        latent_h = int(input_image.shape[-2]) // int(self.vae.upsampling_factor)
        latent_w = int(input_image.shape[-1]) // int(self.vae.upsampling_factor)
        patch = self.video_expert.patch_size  # (pt, ph, pw) = (1, 2, 2)
        return self.injection.build_expert_tokens(
            self._injection_payload_sample(input_image, past_video),
            {
                "grid_size": (1, latent_h // int(patch[1]), latent_w // int(patch[2])),
                "batch_size": int(input_image.shape[0]),
            },
        )

    def _assemble_mot_inputs(
        self,
        video_pre: dict,
        action_pre: dict,
        expert_tokens: Optional[dict],
    ) -> tuple[dict, dict, dict, dict, int]:
        """Assemble the per-expert MoT input dicts (MoT-expert seam helper).

        With ``expert_tokens=None`` (baseline/REPA/fusion) this returns exactly the
        baseline two-expert dicts — same keys, same tensor objects. With a
        stream present it adds the conditioning expert's entries: tokens from
        the frozen teacher, freqs = the video frame-0 RoPE slice (same (h, w)
        grid → z token (h, w) shares the exact phase of video frame-0 token
        (h, w)), the t=0 modulation, and ``context=None`` (no text pathway).

        Returns:
            ``(embeds_all, freqs_all, context_all, t_mod_all, vfm_seq_len)``
            where ``vfm_seq_len`` is 0 when no stream is present.
        """
        embeds_all = {
            "video": video_pre["tokens"],
            "action": action_pre["tokens"],
        }
        freqs_all = {
            "video": video_pre["freqs"],
            "action": action_pre["freqs"],
        }
        context_all = {
            "video": {
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            "action": {
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
        }
        t_mod_all = {
            "video": video_pre["t_mod"],
            "action": action_pre["t_mod"],
        }
        if expert_tokens is None:
            return embeds_all, freqs_all, context_all, t_mod_all, 0

        if getattr(self, "multiview", None) is not None:
            raise ValueError(
                "MoT-expert coupling is not supported together with the multiview "
                "seam (the z stream rides the video frame-0 RoPE slice, which "
                "per-view reset freqs have not been validated for)."
            )
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        if int(expert_tokens["tokens"].shape[1]) != tokens_per_frame:
            raise ValueError(
                "MoT-expert stream token count "
                f"{int(expert_tokens['tokens'].shape[1])} != video tokens_per_frame "
                f"{tokens_per_frame}; the z grid must match the latent frame grid."
            )
        expert_name = str(expert_tokens["name"])
        if expert_name in embeds_all:
            raise ValueError(
                f"MoT-expert stream name {expert_name!r} collides with a base expert."
            )
        embeds_all[expert_name] = expert_tokens["tokens"]
        freqs_all[expert_name] = video_pre["freqs"][:tokens_per_frame]
        t_mod_all[expert_name] = expert_tokens["t_mod"]
        context_all[expert_name] = None
        return embeds_all, freqs_all, context_all, t_mod_all, tokens_per_frame

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
        fusion_payload=None,
        expert_tokens: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            multiview=self.multiview,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        (
            embeds_all,
            freqs_all,
            context_all,
            t_mod_all,
            vfm_seq_len,
        ) = self._assemble_mot_inputs(video_pre, action_pre, expert_tokens)
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            vfm_seq_len=vfm_seq_len,
        )

        tokens_out = self.mot(
            embeds_all=embeds_all,
            attention_mask=attention_mask,
            freqs_all=freqs_all,
            context_all=context_all,
            t_mod_all=t_mod_all,
            fusion_payload=fusion_payload,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        fusion_payload=None,
        expert_tokens: Optional[dict] = None,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(
            timestep_action, dtype=first_frame_latents.dtype, device=self.device
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            multiview=self.multiview,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        (
            embeds_all,
            freqs_all,
            context_all,
            t_mod_all,
            vfm_seq_len,
        ) = self._assemble_mot_inputs(video_pre, action_pre, expert_tokens)
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            vfm_seq_len=vfm_seq_len,
        )
        tokens_out = self.mot(
            embeds_all=embeds_all,
            attention_mask=attention_mask,
            freqs_all=freqs_all,
            context_all=context_all,
            t_mod_all=t_mod_all,
            fusion_payload=fusion_payload,
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        expert_seq_len: int = 0,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            expert_seq_len=expert_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[
            torch.Tensor
        ] = None,  # NOTE: this is gt action for conditioning videos, not for action expert
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
    ) -> dict[str, Any]:
        self.eval()
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError(
                    "`test_action_with_infer_action=True` requires non-null `seed`."
                )
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
            )["action"]

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if (
            input_image.ndim != 4
            or input_image.shape[0] != 1
            or input_image.shape[1] != 3
        ):
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(
            height, width, num_video_frames
        )
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if (
                action.ndim != 3
                or action.shape[0] != 1
                or action.shape[1] != action_horizon
            ):
                # NOTE: This enforces action condition to have the same shape as action horizon to predict, which may be unnecessary
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError(
                    "`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled."
                )
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(
                    f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}"
                )
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(
                    f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
                )
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(seed)
        )
        action_generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(seed)
        )
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(
            input_image=input_image, tiled=tiled
        )
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(
            getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)
        )
        # Fusion seam: input couplings are KEPT at inference — z_Φ of the current
        # observation, computed ONCE, reused by every denoising step (None when off).
        fusion_payload = self._fusion_payload_for_image(input_image)
        # MoT-expert seam: same build-once semantics for the third
        # expert's stream (None when off / a non-expert coupling).
        expert_tokens = self._expert_tokens_for_image(input_image)

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError(
                "`prompt` and `context/context_mask` are mutually exclusive."
            )
        if not use_prompt and not use_context:
            raise ValueError(
                "Either `prompt` or both `context/context_mask` must be provided."
            )

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError(
                    "`context` and `context_mask` must be both provided together."
                )
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(
                device=self.device, dtype=self.torch_dtype, non_blocking=True
            )
            context_mask = context_mask.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = (
            self.infer_video_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_video.dtype,
                shift_override=sigma_shift,
            )
        )
        infer_timesteps_action, infer_deltas_action = (
            self.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_action.dtype,
                shift_override=sigma_shift,
            )
        )
        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(
                dtype=latents_video.dtype, device=self.device
            )
            timestep_action = step_t_action.unsqueeze(0).to(
                dtype=latents_action.dtype, device=self.device
            )

            pred_video_posi, pred_action_posi = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
                fusion_payload=fusion_payload,
                expert_tokens=expert_tokens,
            )
            pred_video = pred_video_posi
            pred_action = pred_action_posi

            latents_video = self.infer_video_scheduler.step(
                pred_video, step_delta_video, latents_video
            )
            latents_action = self.infer_action_scheduler.step(
                pred_action, step_delta_action, latents_action
            )
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": action_out,
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        past_video: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        self.eval()
        if (
            str(getattr(self.video_expert, "video_attention_mask_mode", ""))
            != "first_frame_causal"
        ):
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if (
            input_image.ndim != 4
            or input_image.shape[0] != 1
            or input_image.shape[1] != 3
        ):
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError(
                    "`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled."
                )
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(
                    f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}"
                )
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(
                    f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
                )
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(seed)
        )
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(
            input_image=input_image, tiled=tiled
        )
        fuse_flag = bool(
            getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)
        )
        # Fusion seam: input couplings are KEPT at inference — the teacher encodes the
        # CURRENT observation once per environment step (per-clip teachers: the
        # `past_video` causal window); the prefilled video K/V then carry the
        # fused representation through all 20 action-denoising steps.
        fusion_payload = self._fusion_payload_for_image(
            input_image, past_video=past_video
        )
        # MoT-expert seam: the third expert's stream, built ONCE per
        # environment step; the [video | expert] joint prefill below caches BOTH
        # streams' K/V for the action-denoising steps (None when off).
        expert_tokens = self._expert_tokens_for_image(
            input_image, past_video=past_video
        )

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError(
                "`prompt` and `context/context_mask` are mutually exclusive."
            )
        if not use_prompt and not use_context:
            raise ValueError(
                "Either `prompt` or both `context/context_mask` must be provided."
            )

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError(
                    "`context` and `context_mask` must be both provided together."
                )
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(
                device=self.device, dtype=self.torch_dtype, non_blocking=True
            )
            context_mask = context_mask.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
            multiview=self.multiview,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        action_seq_len = int(latents_action.shape[1])
        vfm_seq_len = 0
        if expert_tokens is not None:
            tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
            if int(expert_tokens["tokens"].shape[1]) != tokens_per_frame:
                raise ValueError(
                    "MoT-expert stream token count "
                    f"{int(expert_tokens['tokens'].shape[1])} != video tokens_per_frame "
                    f"{tokens_per_frame}; the z grid must match the latent frame grid."
                )
            vfm_seq_len = tokens_per_frame
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            vfm_seq_len=vfm_seq_len,
        )
        if expert_tokens is None:
            video_kv_cache = self.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                fusion_payload=fusion_payload,
            )
        else:
            # MoT-expert seam: joint [video | expert] prefill. Sub-select
            # the video and expert rows/cols from the full [video | action | expert]
            # mask (dropping the action span is exact: neither video nor z rows may
            # attend action columns — the same discipline as the baseline
            # video-only prefill).
            z_start = video_seq_len + action_seq_len
            keep = torch.cat(
                [
                    torch.arange(0, video_seq_len, device=attention_mask.device),
                    torch.arange(
                        z_start, z_start + vfm_seq_len, device=attention_mask.device
                    ),
                ]
            )
            prefill_mask = attention_mask.index_select(0, keep).index_select(1, keep)
            video_kv_cache = self.mot.prefill_video_cache_with_expert(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                joint_attention_mask=prefill_mask,
                expert_stream={
                    "name": expert_tokens["name"],
                    "tokens": expert_tokens["tokens"],
                    # z rides the video frame-0 RoPE slice (== the full 1-frame
                    # freqs here — infer_action prefills exactly one frame).
                    "freqs": video_pre["freqs"][:vfm_seq_len],
                    "t_mod": expert_tokens["t_mod"],
                },
                fusion_payload=fusion_payload,
            )

        infer_timesteps_action, infer_deltas_action = (
            self.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_action.dtype,
                shift_override=sigma_shift,
            )
        )
        for step_t_action, step_delta_action in zip(
            infer_timesteps_action, infer_deltas_action
        ):
            timestep_action = step_t_action.unsqueeze(0).to(
                dtype=latents_action.dtype, device=self.device
            )

            pred_action_posi = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                expert_seq_len=vfm_seq_len,
            )
            pred_action = pred_action_posi

            latents_action = self.infer_action_scheduler.step(
                pred_action, step_delta_action, latents_action
            )

        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        active_action_mask: Optional[torch.Tensor] = None,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            **({"active_action_mask": active_action_mask} if active_action_mask is not None else {}),
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            # Shape-compatible protocol variants need an explicit route identity;
            # otherwise a predictive checkpoint can silently load as the baseline.
            "model_variant": str(getattr(self, "model_variant", "base")),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if self.injection is not None:
            payload["injection"] = self.injection.trainable_state_dict()
        if getattr(self, "multiview", None) is not None:
            mv_state = self.multiview.trainable_state_dict()
            if mv_state:  # only view_tag='embed' has params; none/rope add nothing
                payload["multiview"] = mv_state
        extra_payload_fn = getattr(self, "_extra_checkpoint_payload", None)
        if callable(extra_payload_fn):
            extra_payload = extra_payload_fn()
            if not isinstance(extra_payload, dict):
                raise TypeError("_extra_checkpoint_payload() must return a dictionary.")
            overlap = sorted(set(payload) & set(extra_payload))
            if overlap:
                raise ValueError(
                    f"Extra checkpoint payload overwrites reserved keys: {overlap}."
                )
            payload.update(extra_payload)
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if getattr(self, "action_interface", None) is not None:
            payload["action_interface"] = self.action_interface
        if getattr(self, "proprio_interface", None) is not None:
            payload["proprio_interface"] = self.proprio_interface
        if getattr(self, "finetune_source", None) is not None:
            payload["finetune_source"] = self.finetune_source
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, *, reset_proprio=False):
        """Load a ``.pt`` checkpoint of a training run, a released ``.safetensors`` file, or a released model named
        ``hf://<organisation>/<repository>/<model>`` (downloaded from the Hugging Face Hub, see ``vr4wam.hub``)."""
        from vr4wam.checkpoint_io import load_checkpoint_payload
        from vr4wam.hub import resolve_checkpoint

        payload = load_checkpoint_payload(resolve_checkpoint(path))
        if payload.get("proprio_interface") != getattr(self, "proprio_interface", None):
            raise ValueError("Checkpoint proprio interface differs from the configured model")
        if reset_proprio or getattr(self, "action_interface", None) is not None or "action_interface" in payload:
            from vr4wam.research.libero_finetune import validate_transfer_checkpoint

            if reset_proprio and optimizer is not None:
                raise ValueError("Cross-dataset finetuning must start with a fresh optimizer.")
            validate_transfer_checkpoint(self, payload, reset_proprio=reset_proprio)
        expected_variant = str(getattr(self, "model_variant", "base"))
        checkpoint_variant = payload.get("model_variant")
        if checkpoint_variant is None:
            if expected_variant != "base":
                raise ValueError(
                    f"Checkpoint {path} has no model_variant metadata and is therefore "
                    "a legacy/base-route checkpoint; it cannot be loaded into "
                    f"model_variant={expected_variant!r}."
                )
        elif str(checkpoint_variant) != expected_variant:
            raise ValueError(
                f"Checkpoint {path} was saved for model_variant={checkpoint_variant!r}, "
                f"but the current model is model_variant={expected_variant!r}."
            )
        pre_load_hook = getattr(self, "_validate_checkpoint_payload_before_load", None)
        if callable(pre_load_hook):
            pre_load_hook(payload, path)
        if "mot" in payload:
            load_result = self.mot.load_state_dict(payload["mot"], strict=False)
            # MoT-expert seam (inert for baseline checkpoints — they produce no
            # unexpected `mixtures.<name>.*` keys for an unregistered name): a conditioning-
            # expert checkpoint loaded WITHOUT its injection attached would silently drop the
            # expert weights under strict=False and the model would evaluate as the baseline —
            # the exact failure the INJECTION-env discipline exists to prevent. Make it loud. The
            # reverse direction (a baseline warm-start ckpt into a registered-expert model) takes
            # the `missing`-keys path and stays allowed — that IS the warm-start semantics.
            unexpected_experts = sorted(
                {
                    key.split(".", 2)[1]
                    for key in load_result.unexpected_keys
                    if key.startswith("mixtures.") and key.count(".") >= 2
                }
                - set(self.mot.mixtures.keys())
            )
            if unexpected_experts:
                raise ValueError(
                    f"Checkpoint {path} carries MoT expert(s) {unexpected_experts} that are "
                    "not registered on this model — attach the matching injection (e.g. "
                    "`injection=mot_<teacher>`, the eval INJECTION env) BEFORE "
                    "load_checkpoint, otherwise the model silently degrades to the baseline."
                )
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if reset_proprio:
            logger.info("[finetune] retained all action/world weights; kept fresh LIBERO proprio projection.")
        elif self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(
                    payload["proprio_encoder"], strict=True
                )
            else:
                logger.warning(
                    "Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params."
                )
        elif "proprio_encoder" in payload:
            logger.warning(
                "Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring."
            )

        if self.injection is not None:
            if "injection" in payload:
                self.injection.load_trainable_state_dict(payload["injection"])
            else:
                logger.warning(
                    "Checkpoint has no `injection` weights; keeping current injection params."
                )
        elif "injection" in payload:
            logger.warning(
                "Checkpoint contains `injection` weights but current model has no injection; ignoring."
            )

        if getattr(self, "multiview", None) is not None:
            if "multiview" in payload:
                self.multiview.load_trainable_state_dict(payload["multiview"])
            # else: view_tag='none'/'rope' have no params, or a fresh multi-view run — nothing to load.
        elif "multiview" in payload:
            logger.warning(
                "Checkpoint contains `multiview` weights but current model has no multiview; ignoring."
            )

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if reset_proprio:
            self.finetune_source = {"checkpoint": str(path), "step": payload.get("step"), "reset_modules": ["proprio_encoder"]}
        elif "finetune_source" in payload:
            self.finetune_source = payload["finetune_source"]
        return payload

    @classmethod
    def from_pretrained(cls, repo_id: str, name: str | None = None, **kwargs):
        """Build a released model and load its weights from the Hugging Face Hub, for example
        ``VR4WAM.from_pretrained("Robbyant-Research/VR4WAM", "libero/wan_vae")``. The model is built from the configs
        of this code with the overrides that the repository lists for it, so it may be a subclass (the coupled
        models are ``VR4WAMComposition``). Keyword arguments go to ``vr4wam.hub.from_pretrained``."""
        from vr4wam.hub import from_pretrained

        return from_pretrained(repo_id, name, **kwargs)

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
