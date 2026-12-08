# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""DINOv3 (Meta) frozen teacher ``Φ`` — the canonical DINO-family teacher.

DINOv3 (`facebookresearch/dinov3`, the LVD-1689M **ViT-L/16** pretrain) is the
semantic-family image-SSL teacher used by the DINO REPA, fusion and MoT-expert
configurations.

Why a separate implementation from the legacy HF ``AutoModel`` path:

1. **Not in transformers 4.49** (DINOv3 shipped 2025-08, after the pinned version) —
   there is no ``Dinov3Model``; ``AutoModel.from_pretrained`` cannot build it.
2. **Raw Meta ``.pth``** (a torch.hub backbone ``state_dict``), not a HF directory.
3. **DINOv3 License is NOT Apache** — so the architecture code is **NOT vendored** into
   the repo. The ``dinov3`` package is installed from a clone (``pip install -e . --no-deps``)
   in the training environment (mirrors the ``vggt_omega`` pattern), so nothing
   license-encumbered is committed.

So :meth:`load` imports the installed ``dinov3`` package, builds ViT-L/16 with
``pretrained=False`` (arch only, no download), and ``load_state_dict``s the staged ``.pth``.
The forward uses ``forward_features(x)["x_norm_patchtokens"]`` — DINOv3 returns the
**post-LayerNorm** patch tokens with the CLS + storage(register) tokens **already stripped**,
so (unlike VGGT) the REPA target is the correctly-normalized feature with no extra handling.
Everything else (1+4k frame-selection, per-camera split, ``(f h w)`` resample, ImageNet
preprocess) reuses the established per-frame teacher helpers in :class:`DINOv2Teacher`.

Cacheable (a per-frame semantic teacher like SigLIP): the content-addressed grid
cache applies (``cache_mode=read`` with a prebuilt cache); the released configs encode online
(``cache_mode=off``). The cache signature (``teacher_class=DINOv3Teacher``,
``patch_size=16`` → 14×14 grid) prevents cross-loading any incompatible legacy cache.
Code and weights come from the DINOv3 release (https://github.com/facebookresearch/dinov3, DINOv3 License):
install the package from a clone (``pip install -e . --no-deps``) and download the ViT-L/16 LVD-1689M
backbone to ``checkpoints/dinov3_vitl16_pretrain_lvd1689m.pth``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from einops import rearrange

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.dinov2 import DINOv2Teacher
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
# DINOv3 uses the standard ImageNet-1k normalization (dinov3/data/transforms.py).
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@register_teacher("dinov3")
class DINOv3Teacher(DINOv2Teacher):
    """Frozen DINOv3 ViT-L/16 teacher producing per-latent patch features.

    Args:
        model_id: local path to the DINOv3 backbone ``.pth`` (the raw Meta torch.hub
            ``state_dict``) of the DINOv3 release.
        out_dim: teacher feature width (ViT-L embed_dim = 1024). Validated at load.
        input_size: square side fed to the backbone (multiple of ``patch_size``; DINOv3 RoPE
            handles any size — 224 → 14×14 patch grid). ``patch_size`` = 16 (DINOv3 ViT/16).
        arch: the ``dinov3.hub.backbones`` builder name (``dinov3_vitl16``).
        compute_dtype: backbone dtype (``float32`` to match the other teachers / kill the
            precision confound; ``bfloat16`` only if a node OOMs — the ViT-L is small so fp32 fits).
        image_mean / image_std / input_range / multicam / num_cameras / camera_layout:
            forwarded to :class:`DINOv2Teacher` (DINOv3 shares the ImageNet preprocessing).
    """

    _supports_native_balanced = True
    _supports_non_video_cache_source = True

    def __init__(
        self,
        model_id: str = "checkpoints/dinov3_vitl16_pretrain_lvd1689m.pth",
        out_dim: int = 1024,
        input_size: int = 224,
        patch_size: int = 16,
        arch: str = "dinov3_vitl16",
        compute_dtype: str = "float32",
        cache_model_fingerprint: str = "",
        cache_source_fingerprint: str = "",
        image_mean: Sequence[float] = _IMAGENET_MEAN,
        image_std: Sequence[float] = _IMAGENET_STD,
        **kwargs,
    ):
        if compute_dtype not in _DTYPES:
            raise ValueError(
                f"compute_dtype must be one of {sorted(_DTYPES)}, got {compute_dtype!r}."
            )
        self.compute_dtype = str(compute_dtype)
        self.cache_model_fingerprint = str(cache_model_fingerprint)
        self.cache_source_fingerprint = str(cache_source_fingerprint)
        # DINOv3 is a per-frame semantic teacher (like SigLIP): the inherited
        # content-addressed grid cache applies. cache_mode / cache_dir flow through **kwargs to
        # DINOv2Teacher.__init__; the signature's teacher_class + patch_size keep a DINOv3 cache
        # distinct from incompatible legacy caches.
        kwargs.pop("dtype", None)  # compute_dtype owns the backbone dtype
        super().__init__(
            model_id=model_id,
            out_dim=int(out_dim),
            input_size=int(input_size),
            patch_size=int(patch_size),
            image_mean=image_mean,
            image_std=image_std,
            dtype=_DTYPES[compute_dtype],
            **kwargs,
        )
        self.arch = str(arch)
        if self.video_key == "teacher_video_native":
            from vr4wam.research.injection.teachers.dinov3_native_target_cache import (
                PREFETCHED_TARGET_KEY,
            )

            self.prefetched_target_key = PREFETCHED_TARGET_KEY
        # forward_features already strips CLS + storage tokens -> no manual prefix drop.
        self.num_register_tokens = 0

    def cache_signature_fields(self) -> dict[str, object]:
        """DINOv3 options that change cached patch-grid values."""
        fields = super().cache_signature_fields()
        fields.update({"arch": self.arch, "compute_dtype": self.compute_dtype})
        if self.cache_model_fingerprint:
            fields["cache_model_fingerprint"] = self.cache_model_fingerprint
        if self.cache_source_fingerprint:
            fields["cache_source_fingerprint"] = self.cache_source_fingerprint
        return fields

    def supports_latent_frame_subset(self) -> bool:
        """Exact native-target reads can omit loss-masked current targets."""

        return self.cache_mode == "read" and self.video_key == "teacher_video_native"

    def target_rgb_groups(self, num_latent_frames: int) -> list[list[int]]:
        """Expose cache endpoint dependencies for a shared native RGB timeline."""

        if self.cache_mode == "read" and self.video_key == "teacher_video_native":
            num_latent_frames = int(num_latent_frames)
            if num_latent_frames <= 0:
                raise ValueError(
                    f"num_latent_frames must be positive, got {num_latent_frames}."
                )
            return [[0]] + [[4 * index] for index in range(1, num_latent_frames)]
        return super().target_rgb_groups(num_latent_frames)

    def _build_grid_cache(self):
        if self.video_key == "teacher_video_native":
            from vr4wam.research.injection.teachers.dinov3_native_target_cache import (
                NativeDINOv3TargetCache,
                native_dinov3_teacher_signature,
            )

            cache = NativeDINOv3TargetCache(self.cache_dir, require_complete=True)
            expected_teacher = native_dinov3_teacher_signature(self)
            if cache.signature.get("teacher") != expected_teacher:
                raise ValueError(
                    "Native DINOv3 target cache teacher signature mismatch; "
                    "refusing non-equivalent targets."
                )
            return cache
        return super()._build_grid_cache()

    @staticmethod
    def _select_native_cache_online_frames(
        video: torch.Tensor,
        num_latent_frames: int,
    ) -> torch.Tensor:
        """Restore cached block-last endpoints from a shared full RGB timeline."""

        if video.ndim != 6:
            return video
        num_latent_frames = int(num_latent_frames)
        timeline_frames = int(video.shape[3])
        if timeline_frames == num_latent_frames:
            return video
        expected_timeline_frames = 1 + 4 * (num_latent_frames - 1)
        if timeline_frames != expected_timeline_frames:
            raise ValueError(
                "Native DINOv3 cache online fallback expects either one explicit "
                "camera frame per Wan latent or the complete 1+4k policy timeline; "
                f"got T={timeline_frames}, latent_frames={num_latent_frames}."
            )
        positions = torch.arange(
            0,
            timeline_frames,
            4,
            device=video.device,
            dtype=torch.long,
        )
        return video.index_select(dim=3, index=positions)

    @torch.no_grad()
    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        reads_native = (
            self.cache_mode == "read" and self.video_key == "teacher_video_native"
        )
        if not reads_native:
            return super()._encode(sample, video_meta)

        from vr4wam.research.injection.teachers.dinov3_native_target_cache import (
            STORAGE_DTYPE,
            NativeDINOv3TargetCache,
        )
        from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

        has_cache_payload = (
            self.prefetched_target_key in sample or CACHE_INDEX_KEY in sample
        )
        if not has_cache_payload:
            video = sample.get(self.video_key)
            if video is None:
                raise KeyError(
                    f"DINOv3 teacher video_key={self.video_key!r} is missing from "
                    f"sample keys {sorted(sample)}."
                )
            video = self._select_native_cache_online_frames(
                video, int(video_meta["grid_size"][0])
            )
            self._ensure_loaded()
            return self._encode_with_backbone(
                video, video_meta, self._backbone_patch_grid
            )

        f, h, w = (int(value) for value in video_meta["grid_size"])
        selected = self._latent_frame_indices(video_meta, f)
        cache = self._ensure_grid_cache()
        if not isinstance(cache, NativeDINOv3TargetCache):
            raise TypeError(
                f"Native DINOv3 cache path opened {type(cache).__name__}, expected "
                "NativeDINOv3TargetCache."
            )
        if selected != cache.selected_latent_frames:
            raise ValueError(
                "Native DINOv3 cache selected-frame mismatch: "
                f"runtime={selected}, cache={cache.selected_latent_frames}."
            )
        if cache.target_shape != (self.out_dim, h, w):
            raise ValueError(
                "Native DINOv3 cache target shape mismatch: "
                f"runtime={(self.out_dim, h, w)}, cache={cache.target_shape}."
            )
        targets = sample.get(self.prefetched_target_key)
        if targets is None:
            indices = sample.get(CACHE_INDEX_KEY)
            if indices is None:
                raise KeyError(
                    "Native DINOv3 cache-read needs prefetched targets or a cache index."
                )
            targets = cache.get_batch(indices, device=self._effective_device())
        if not isinstance(targets, torch.Tensor):
            raise TypeError(f"sample[{self.prefetched_target_key!r}] must be a tensor.")
        expected = (
            int(video_meta["batch_size"]),
            len(selected),
            self.out_dim,
            h,
            w,
        )
        if tuple(targets.shape) != expected or targets.dtype is not STORAGE_DTYPE:
            raise ValueError(
                "Native DINOv3 prefetched target mismatch: "
                f"got {targets.dtype}/{tuple(targets.shape)}, expected "
                f"{STORAGE_DTYPE}/{expected}."
            )
        targets = targets.to(device=self._effective_device(), non_blocking=True)
        compact = self._grids_to_tokens(
            [targets[:, index] for index in range(len(selected))], h, w
        )
        return self._restore_latent_frame_tokens(compact, selected, f, h, w)

    # ------------------------------------------------------------------ #
    # Lazy frozen-backbone loading (installed dinov3 package, NOT vendored) #
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        if self.backbone is not None:
            return
        try:
            import dinov3.hub.backbones as _backbones
        except Exception as exc:
            raise RuntimeError(
                "Could not import the `dinov3` package. It is NOT vendored (DINOv3 License is "
                "non-Apache) — clone https://github.com/facebookresearch/dinov3 and run "
                "`pip install -e . --no-deps`. "
                "Original error above."
            ) from exc

        builder = getattr(_backbones, self.arch, None)
        if builder is None:
            raise ValueError(f"`dinov3.hub.backbones` has no builder {self.arch!r}.")
        # pretrained=False -> build the architecture only (no hub download); load the staged .pth by hand.
        model = builder(pretrained=False)
        try:
            sd = torch.load(self.model_id, map_location="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to torch.load the DINOv3 .pth '{self.model_id}'. It must be the "
                "ViT-L/16 LVD-1689M backbone of the DINOv3 release. Original error above."
            ) from exc
        if isinstance(sd, dict):
            for k in ("model", "teacher", "state_dict"):
                if isinstance(sd.get(k), dict):
                    sd = sd[k]
                    break
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # RoPE sin/cos are non-persistent buffers (rebuilt per-forward) -> legitimately absent from the .pth.
        missing = [
            m for m in missing if "rope" not in m.lower() and "periods" not in m.lower()
        ]
        if missing:
            raise RuntimeError(
                f"{len(missing)} DINOv3 weights missing after load_state_dict (e.g. {missing[:4]}) — "
                f"wrong arch/checkpoint? Expected the {self.arch} backbone state_dict "
                f"(unexpected keys: {len(unexpected)})."
            )

        embed_dim = int(getattr(model, "embed_dim", self.out_dim))
        selected_width = (
            embed_dim * len(self.intermediate_layers)
            if self.intermediate_layers
            else embed_dim
        )
        if selected_width != int(self.out_dim):
            raise ValueError(
                f"DINOv3 selected hidden width={selected_width} != out_dim={self.out_dim}; "
                "set out_dim to embed_dim times the number of selected blocks."
            )
        depth = len(getattr(model, "blocks", ()))
        if self.intermediate_layers and (
            depth <= 0 or self.intermediate_layers[-1] >= depth
        ):
            raise ValueError(
                "DINOv3 intermediate layer index is outside the backbone: "
                f"layers={self.intermediate_layers}, depth={depth}."
            )

        model.eval()
        model.requires_grad_(False)
        model = model.to(device=self._effective_device(), dtype=self._effective_dtype())
        self.backbone = model
        logger.info(
            "Loaded frozen DINOv3 teacher '%s' (arch=%s, out_dim=%d, input_size=%d, patch_size=%d, "
            "multicam=%s).",
            self.model_id,
            self.arch,
            self.out_dim,
            self.input_size,
            self.patch_size,
            self.multicam,
        )

    # ------------------------------------------------------------------ #
    # Per-frame feature extraction (DINOv3 forward_features)              #
    # ------------------------------------------------------------------ #
    def _backbone_patch_grid(self, frame: torch.Tensor) -> torch.Tensor:
        """Frozen DINOv3 on a ``[N,3,H,W]`` stack -> patch grid ``[N, d, ph, pw]``.

        ``forward_features(x)["x_norm_patchtokens"]`` returns the POST-LayerNorm patch tokens
        with CLS + storage(register) tokens already stripped — exactly the REPA target, no
        manual prefix-drop or extra norm (cf. the VGGT pre-norm gotcha).
        """
        self._ensure_loaded()
        proc = self._preprocess_frame(frame)
        proc = proc.to(device=self._effective_device(), dtype=self._effective_dtype())
        dt = self._effective_dtype()
        use_ac = proc.is_cuda and dt in (torch.bfloat16, torch.float16)
        with torch.autocast(device_type=proc.device.type, dtype=dt, enabled=use_ac):
            if self.intermediate_layers:
                selected = self.backbone.get_intermediate_layers(
                    proc,
                    n=self.intermediate_layers,
                    reshape=False,
                    return_class_token=False,
                    return_extra_tokens=False,
                    norm=True,
                )
                patch = torch.cat(tuple(selected), dim=-1)
            else:
                out = self.backbone.forward_features(proc)
                patch = out["x_norm_patchtokens"]

        ph, pw = self._processed_patch_grid_shape(proc)
        expected = ph * pw
        if patch.shape[1] != expected:
            raise ValueError(
                f"DINOv3 returned {patch.shape[1]} patch tokens but expected {expected} "
                f"(={ph}x{pw}) for processed input {tuple(proc.shape[-2:])} / "
                f"patch_size={self.patch_size}."
            )
        if patch.shape[-1] != self.out_dim:
            raise ValueError(
                f"DINOv3 token dim {patch.shape[-1]} != out_dim {self.out_dim}."
            )
        return rearrange(patch, "b (ph pw) d -> b d ph pw", ph=ph, pw=pw)
