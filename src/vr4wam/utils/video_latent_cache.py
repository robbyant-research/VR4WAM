# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Exact, read-only cache for the frozen Wan video VAE used during training.

The cache stores the output of ``VR4WAM._encode_video_latents`` for every
training-dataset index.  It is an infrastructure optimization only: the VAE is
frozen and deterministic, and the cached tensor is stored in the model dtype
without quantization.  Cache reads are fail-closed; there is no online fallback
for a missing index or a mismatched cache signature.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import uuid
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from omegaconf import DictConfig, OmegaConf

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

FORMAT_VERSION = 1
CACHE_INDEX_KEY = "video_latent_cache_index"
CACHE_LATENTS_KEY = "video_latent_cache_latents"
META_FILENAME = "meta.json"
COMPLETE_FILENAME = "COMPLETE.json"
STORAGE_DTYPE = torch.bfloat16
SHARD_WRITE_ATTEMPTS = 3

_DATA_FIELDS = (
    "_target_",
    "dataset_dirs",
    "shape_meta",
    "num_frames",
    "global_sample_stride",
    "action_video_freq_ratio",
    "video_size",
    "camera_key",
    "val_set_proportion",
    "is_training_set",
    "episodes_per_task",
    "episode_subset_seed",
    "expected_episode_subset_sha256",
    "skip_padding_as_possible",
    "concat_multi_camera",
)
_PROCESSOR_FIELDS = (
    "_target_",
    "shape_meta",
    "num_obs_steps",
    "num_output_cameras",
    "train_transforms",
    "val_transforms",
)

_DETERMINISTIC_VIDEO_TRANSFORMS = {
    "vr4wam.datasets.lerobot.transforms.image.ToTensor",
    "torchvision.transforms.CenterCrop",
    "torchvision.transforms.ConvertImageDtype",
    "torchvision.transforms.Normalize",
    "torchvision.transforms.PILToTensor",
    "torchvision.transforms.Resize",
    "torchvision.transforms.ToTensor",
    "torchvision.transforms.v2.CenterCrop",
    "torchvision.transforms.v2.Normalize",
    "torchvision.transforms.v2.Resize",
    "torchvision.transforms.v2.ToDtype",
    "torchvision.transforms.v2.ToImage",
}


def _plain(value: Any) -> Any:
    if isinstance(value, DictConfig):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def file_sha256(path: str | os.PathLike, chunk_size: int = 8 << 20) -> str:
    """Return a full-content SHA-256 for a model or dataset metadata file."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _metadata_tree_contract(dataset_dirs: Sequence[str]) -> list[dict[str, Any]]:
    """Fingerprint the metadata that defines each LeRobot dataset's index map.

    Video payloads are assumed immutable once a dataset snapshot is published.
    Hashing all videos would cost as much IO as building the cache itself, while
    hashing ``meta/`` catches the practical index/order/version drift that could
    make the same integer index refer to a different window.
    """
    contracts: list[dict[str, Any]] = []
    for raw_dir in dataset_dirs:
        root = Path(raw_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(
                f"Video-latent cache dataset directory not found: {root}"
            )
        meta_root = root / "meta"
        if not meta_root.is_dir():
            raise FileNotFoundError(
                f"Video-latent cache requires LeRobot metadata under {meta_root}."
            )
        files = sorted(path for path in meta_root.rglob("*") if path.is_file())
        if not files:
            raise ValueError(f"LeRobot metadata directory is empty: {meta_root}")
        digest = hashlib.sha256()
        total_bytes = 0
        for path in files:
            relative = path.relative_to(meta_root).as_posix()
            size = path.stat().st_size
            total_bytes += size
            digest.update(relative.encode("utf-8"))
            digest.update(str(size).encode("ascii"))
            digest.update(file_sha256(path).encode("ascii"))
        contracts.append(
            {
                "dataset_name": root.name,
                "metadata_files": len(files),
                "metadata_bytes": total_bytes,
                "metadata_sha256": digest.hexdigest(),
            }
        )
    return contracts


def _transform_targets(value: Any) -> list[str]:
    value = _plain(value)
    if value is None:
        return []
    if isinstance(value, Mapping):
        target = value.get("_target_")
        if target is not None:
            return [str(target)]
        targets: list[str] = []
        for child in value.values():
            targets.extend(_transform_targets(child))
        return targets
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        targets = []
        for child in value:
            targets.extend(_transform_targets(child))
        return targets
    raise TypeError(
        "Video transform config must contain mappings/lists, "
        f"got {type(value).__name__}."
    )


def _video_transform_contract(processor: Any) -> dict[str, Any]:
    if not isinstance(processor, Mapping):
        raise TypeError("data.train.processor must be mapping-like for latent caching.")
    targets = _transform_targets(processor.get("train_transforms"))
    unsupported = [
        target for target in targets if target not in _DETERMINISTIC_VIDEO_TRANSFORMS
    ]
    if unsupported:
        raise ValueError(
            "Frozen-VAE latent caching requires a deterministic, audited video "
            "transform pipeline. Unsupported transform target(s): "
            f"{unsupported}. Keep the online VAE path or audit and allowlist them."
        )
    return {
        "policy": "explicit-deterministic-allowlist-v1",
        "targets": targets,
    }


def _source_contract(value: Any) -> dict[str, str]:
    target = (
        value if inspect.isfunction(value) or inspect.ismethod(value) else type(value)
    )
    module = str(getattr(target, "__module__", type(value).__module__))
    qualname = str(getattr(target, "__qualname__", type(value).__qualname__))
    try:
        source = inspect.getsource(target)
    except (OSError, TypeError) as error:
        raise ValueError(
            f"Cannot fingerprint cache implementation source for {module}.{qualname}."
        ) from error
    return {
        "symbol": f"{module}.{qualname}",
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
    }


def _implementation_contract(dataset: Any, vae: Any, multiview: Any) -> dict[str, Any]:
    """Bind a cache to the exact code that constructs and encodes its videos."""
    from vr4wam.models.wan22.vr4wam import VR4WAM
    from vr4wam.research.multiview.multiview import MultiView

    callables: dict[str, Any] = {
        "dataset_get": dataset._get,
        "vae_batch_encode": vae.encode,
        "vae_model_encode": vae.model.encode,
        "vr4wam_encode_wrapper": VR4WAM._encode_video_latents,
        # Keep this source in every signature, including the plain baseline path. That
        # lets concat+camera-RoPE share the baseline's exact latent cache while still
        # invalidating both if the concat no-op wrapper ever changes.
        "multiview_encode": MultiView.encode_and_merge,
    }
    inner_dataset = getattr(dataset, "lerobot_dataset", None)
    if inner_dataset is not None:
        callables["inner_dataset_get"] = inner_dataset.__getitem__
    for name in ("resize_transform", "crop_transform", "normalize_transform"):
        transform = getattr(dataset, name, None)
        if transform is not None:
            callables[f"dataset_{name}"] = transform
    processor = getattr(dataset, "_processor", None)
    if processor is not None:
        callables["processor_preprocess"] = processor.preprocess
        transforms = getattr(processor, "train_transforms", None)
        if isinstance(transforms, Mapping):
            transforms = [
                transform
                for camera_transforms in transforms.values()
                for transform in camera_transforms
            ]
        if transforms is not None:
            for index, transform in enumerate(transforms):
                callables[f"processor_video_transform_{index}"] = transform
    return {name: _source_contract(value) for name, value in callables.items()}


def _data_contract(data_cfg: Any, dataset: Any) -> dict[str, Any]:
    plain_cfg = _plain(data_cfg)
    if not isinstance(plain_cfg, Mapping):
        raise TypeError(f"data.train must be mapping-like, got {type(plain_cfg)}")
    contract = {key: plain_cfg.get(key) for key in _DATA_FIELDS}
    processor = plain_cfg.get("processor")
    if isinstance(processor, Mapping):
        contract["processor"] = {key: processor.get(key) for key in _PROCESSOR_FIELDS}
        contract["video_transform_determinism"] = _video_transform_contract(processor)
    else:
        contract["processor"] = processor

    dataset_dirs = contract.get("dataset_dirs")
    if not isinstance(dataset_dirs, Sequence) or isinstance(dataset_dirs, (str, bytes)):
        raise ValueError("data.train.dataset_dirs must be a non-empty sequence.")
    contract["dataset_metadata"] = _metadata_tree_contract(
        [str(path) for path in dataset_dirs]
    )
    contract["dataset_length"] = int(len(dataset))
    contract["data_subset_protocol"] = _plain(
        getattr(dataset, "data_subset_protocol", None)
    )
    # External split manifests may define row order outside the LeRobot meta tree.
    source = getattr(dataset, "lerobot_dataset", dataset)
    index_contract = getattr(source, "cache_index_contract", None)
    if callable(index_contract):
        identity = index_contract()
        if not isinstance(identity, Mapping) or not identity:
            raise ValueError("Dataset cache_index_contract must be a non-empty mapping.")
        contract["base_dataset_index"] = dict(identity)
    return contract


def build_dataset_index_contract(data_cfg: Any, dataset: Any) -> dict[str, Any]:
    """Public exact index/data fingerprint shared by frozen feature caches."""

    return _data_contract(data_cfg, dataset)


def _latent_encoding_contract(multiview: Any) -> dict[str, Any]:
    if multiview is None or str(getattr(multiview, "encoding", "concat")) != "perview":
        return {"encoding": "concat"}
    return {
        "encoding": "perview",
        "num_views": int(multiview.num_views),
        "layout": str(multiview.layout),
    }


def _runtime_contract(device: torch.device) -> dict[str, Any]:
    import torchvision

    payload: dict[str, Any] = {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
        "cudnn": (
            None
            if not torch.backends.cudnn.is_available()
            else int(torch.backends.cudnn.version())
        ),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "device_type": device.type,
    }
    if device.type == "cuda":
        index = device.index
        if index is None:
            index = torch.cuda.current_device()
        payload.update(
            {
                "device_name": torch.cuda.get_device_name(index),
                "device_capability": list(torch.cuda.get_device_capability(index)),
            }
        )
    return payload


def _expected_latent_shape(data_cfg: Any, vae: Any) -> list[int]:
    plain_cfg = _plain(data_cfg)
    num_frames = int(plain_cfg["num_frames"])
    ratio = int(plain_cfg.get("action_video_freq_ratio", 1))
    video_frames = (num_frames - 1) // ratio + 1
    height, width = (int(value) for value in plain_cfg["video_size"])
    spatial_factor = int(vae.upsampling_factor)
    temporal_factor = int(vae.temporal_downsample_factor)
    if height % spatial_factor != 0 or width % spatial_factor != 0:
        raise ValueError(
            "Video dimensions are not divisible by the VAE spatial factor: "
            f"video_size={(height, width)}, factor={spatial_factor}."
        )
    if (video_frames - 1) % temporal_factor != 0:
        raise ValueError(
            "Video frame count is not compatible with the VAE temporal factor: "
            f"frames={video_frames}, factor={temporal_factor}."
        )
    return [
        int(vae.z_dim),
        1 + (video_frames - 1) // temporal_factor,
        height // spatial_factor,
        width // spatial_factor,
    ]


def build_video_latent_cache_signature(
    *,
    data_cfg: Any,
    dataset: Any,
    vae: Any,
    vae_path: str | os.PathLike,
    model_dtype: torch.dtype,
    device: torch.device | str,
    multiview: Any = None,
) -> dict[str, Any]:
    """Build the exactness contract shared by precompute and training."""
    device = torch.device(device)
    if model_dtype is not STORAGE_DTYPE:
        raise ValueError(
            "Video-latent cache currently stores exact bf16 VAE outputs only; "
            f"model dtype is {model_dtype}."
        )
    if bool(torch.backends.cudnn.benchmark):
        raise ValueError(
            "Video-latent cache requires torch.backends.cudnn.benchmark=False; "
            "autotuned convolution algorithms are not an exact online-VAE contract."
        )
    vae_path = Path(vae_path).expanduser().resolve()
    if not vae_path.is_file():
        raise FileNotFoundError(f"Wan VAE weights not found: {vae_path}")
    data_contract = _data_contract(data_cfg, dataset)
    return {
        "format_version": FORMAT_VERSION,
        "data": data_contract,
        "vae": {
            "class": type(vae).__name__,
            "weights_name": vae_path.name,
            "weights_bytes": vae_path.stat().st_size,
            "weights_sha256": file_sha256(vae_path),
            "z_dim": int(vae.z_dim),
            "spatial_downsample_factor": int(vae.upsampling_factor),
            "temporal_downsample_factor": int(vae.temporal_downsample_factor),
        },
        "latent_encoding": _latent_encoding_contract(multiview),
        "implementation": _implementation_contract(dataset, vae, multiview),
        "latent_shape": _expected_latent_shape(data_cfg, vae),
        "storage_dtype": str(STORAGE_DTYPE),
        "runtime": _runtime_contract(device),
    }


def _meta_payload(
    signature: Mapping[str, Any],
    *,
    num_samples: int,
    shard_size: int,
) -> dict[str, Any]:
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}.")
    if shard_size <= 0:
        raise ValueError(f"shard_size must be positive, got {shard_size}.")
    return {
        "format_version": FORMAT_VERSION,
        "signature": dict(signature),
        "signature_sha256": _payload_sha256(signature),
        "num_samples": int(num_samples),
        "shard_size": int(shard_size),
        "num_shards": int(math.ceil(num_samples / shard_size)),
        "latent_shape": list(signature["latent_shape"]),
        "storage_dtype": str(STORAGE_DTYPE),
    }


def _signature_error(expected: Mapping[str, Any], found: Mapping[str, Any]) -> str:
    expected_sha = _payload_sha256(expected)
    found_sha = _payload_sha256(found)
    return (
        "Video-latent cache signature mismatch; refusing a non-equivalent cache "
        f"(expected {expected_sha}, found {found_sha}). Rebuild the cache for this "
        "data/VAE/runtime contract."
    )


def _validated_compatibility_cache_signature(
    cache_dir: str | os.PathLike,
    runtime_signature: Mapping[str, Any],
    compatibility: Any,
) -> dict[str, Any]:
    """Resolve one report-pinned cache signature without weakening strict mode.

    This is intentionally narrower than a generic alias: the current runtime
    signature, the immutable cache signature, the code archive of the check, and the
    exact 8-rank bit-exact report must all match a pinned contract.  Any absent
    or drifted field fails before ``VideoLatentCache`` opens a shard.
    """
    compatibility = _plain(compatibility)
    if not isinstance(compatibility, Mapping):
        raise TypeError("video_latent_cache.compatibility must be a mapping.")
    required = {
        "schema",
        "runtime_signature_sha256",
        "cache_signature_sha256",
        "gate_report_path",
        "gate_report_sha256",
        "gate_code_archive",
        "gate_code_sha256",
    }
    missing = sorted(required - set(compatibility))
    if missing:
        raise ValueError(
            f"Video-latent cache compatibility contract is missing {missing}."
        )
    if compatibility["schema"] != "video-latent-cache-compatibility-v1":
        raise ValueError("Unknown video-latent cache compatibility schema.")

    digest_fields = (
        "runtime_signature_sha256",
        "cache_signature_sha256",
        "gate_report_sha256",
        "gate_code_sha256",
    )
    for field in digest_fields:
        value = str(compatibility[field])
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError(
                f"Video-latent cache compatibility {field} must be lowercase SHA-256."
            )

    runtime_sha256 = _payload_sha256(runtime_signature)
    if runtime_sha256 != compatibility["runtime_signature_sha256"]:
        raise ValueError(
            "Current video-latent runtime signature is not the one certified by "
            "the compatibility report: "
            f"expected {compatibility['runtime_signature_sha256']}, "
            f"found {runtime_sha256}."
        )

    cache_dir = Path(cache_dir)
    meta_path = cache_dir / META_FILENAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing video-latent cache metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cache_signature = meta.get("signature")
    if not isinstance(cache_signature, Mapping):
        raise TypeError("Video-latent cache meta.json has no mapping signature.")
    cache_signature = dict(cache_signature)
    cache_sha256 = _payload_sha256(cache_signature)
    if meta.get("signature_sha256") != cache_sha256:
        raise ValueError(
            "Video-latent cache embedded signature does not match its metadata digest."
        )
    if cache_sha256 != compatibility["cache_signature_sha256"]:
        raise ValueError(
            "Video-latent cache signature is not the one certified by the "
            f"compatibility report: expected {compatibility['cache_signature_sha256']}, "
            f"found {cache_sha256}."
        )

    report_path = Path(str(compatibility["gate_report_path"]))
    if not report_path.is_absolute() or not report_path.is_file():
        raise FileNotFoundError(
            f"Video-latent compatibility report is unavailable: {report_path}"
        )
    report_sha256 = file_sha256(report_path)
    if report_sha256 != compatibility["gate_report_sha256"]:
        raise ValueError(
            "Video-latent compatibility report digest mismatch: "
            f"expected {compatibility['gate_report_sha256']}, found {report_sha256}."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_report_fields = {
        "schema": "video-latent-cache-content-v2",
        "status": "pass",
        "signature_mode": "explicit_compatibility_validation",
        "runtime_signature_sha256": runtime_sha256,
        "cache_signature_sha256": cache_sha256,
        "code_archive": compatibility["gate_code_archive"],
        "code_sha256": compatibility["gate_code_sha256"],
        "dataset_num_samples": int(meta["num_samples"]),
        "cache_num_samples": int(meta["num_samples"]),
        "cache_shard_size": int(meta["shard_size"]),
        "world_size": 8,
        "validated_samples": 64,
        "validated_unique_shards": 64,
        "online_cache_bit_exact_all_ranks": True,
        "max_abs_delta": 0.0,
    }
    mismatches = {
        key: {"expected": expected, "found": report.get(key)}
        for key, expected in expected_report_fields.items()
        if report.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            "Video-latent compatibility report does not certify this exact "
            f"cache/runtime pair: {mismatches}."
        )
    differences = report.get("signature_differences")
    if not isinstance(differences, list) or not differences:
        raise ValueError(
            "Video-latent compatibility report must enumerate the signature drift."
        )
    rank_payloads = report.get("rank_payloads")
    if not isinstance(rank_payloads, list) or len(rank_payloads) != 8:
        raise ValueError(
            "Video-latent compatibility report lacks complete 8-rank evidence."
        )
    ranks = sorted(int(item.get("rank", -1)) for item in rank_payloads)
    if ranks != list(range(8)) or any(
        item.get("bit_exact") is not True
        or item.get("mismatched_indices") != []
        or float(item.get("max_abs_delta", float("inf"))) != 0.0
        or len(item.get("indices", [])) != 8
        for item in rank_payloads
    ):
        raise ValueError(
            "Video-latent compatibility report has incomplete or non-exact "
            "rank evidence."
        )
    return cache_signature


class VideoLatentCacheBuilder:
    """Resumable writer for contiguous, memory-mappable latent shards."""

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        signature: Mapping[str, Any],
        *,
        num_samples: int,
        shard_size: int = 512,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.meta = _meta_payload(
            signature,
            num_samples=num_samples,
            shard_size=shard_size,
        )
        meta_path = self.cache_dir / META_FILENAME
        if meta_path.exists():
            found = json.loads(meta_path.read_text(encoding="utf-8"))
            if found != self.meta:
                raise ValueError(
                    "Existing video-latent cache metadata differs from this build. "
                    f"Use a new directory or remove the stale cache: {meta_path}"
                )
        else:
            _atomic_write_json(meta_path, self.meta)

    @property
    def num_shards(self) -> int:
        return int(self.meta["num_shards"])

    def shard_bounds(self, shard_id: int) -> tuple[int, int]:
        if shard_id < 0 or shard_id >= self.num_shards:
            raise IndexError(f"shard_id {shard_id} outside [0, {self.num_shards}).")
        start = shard_id * int(self.meta["shard_size"])
        stop = min(start + int(self.meta["shard_size"]), int(self.meta["num_samples"]))
        return start, stop

    def shard_path(self, shard_id: int) -> Path:
        return self.cache_dir / f"shard_{shard_id:06d}.pt"

    def _validate_shard_tensor(self, shard_id: int, tensor: torch.Tensor) -> None:
        start, stop = self.shard_bounds(shard_id)
        expected_shape = (stop - start, *self.meta["latent_shape"])
        if tensor.dtype is not STORAGE_DTYPE:
            raise ValueError(
                f"Cache shard {shard_id} dtype {tensor.dtype} != {STORAGE_DTYPE}."
            )
        if tuple(tensor.shape) != tuple(expected_shape):
            raise ValueError(
                f"Cache shard {shard_id} shape {tuple(tensor.shape)} != {expected_shape}."
            )

    def _validate_shard_file(self, shard_id: int, path: Path) -> None:
        tensor = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
        self._validate_shard_tensor(shard_id, tensor)

    def shard_is_valid(self, shard_id: int) -> bool:
        path = self.shard_path(shard_id)
        if not path.is_file():
            return False
        try:
            self._validate_shard_file(shard_id, path)
        except Exception as error:
            logger.warning("Invalid latent-cache shard %s: %s", path, error)
            return False
        return True

    def write_shard(self, shard_id: int, latents: torch.Tensor) -> Path:
        latents = latents.detach().to(device="cpu").contiguous()
        self._validate_shard_tensor(shard_id, latents)
        path = self.shard_path(shard_id)
        last_error: Exception | None = None
        for attempt in range(1, SHARD_WRITE_ATTEMPTS + 1):
            temporary = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
            try:
                torch.save(latents, str(temporary))
                self._validate_shard_file(shard_id, temporary)
                os.replace(temporary, path)
                self._validate_shard_file(shard_id, path)
                return path
            except Exception as error:
                last_error = error
                logger.warning(
                    "Latent-cache shard %d write attempt %d/%d failed: %s",
                    shard_id,
                    attempt,
                    SHARD_WRITE_ATTEMPTS,
                    error,
                )
            finally:
                temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to write a valid latent-cache shard {shard_id} after "
            f"{SHARD_WRITE_ATTEMPTS} attempts."
        ) from last_error

    def finalize(self) -> Path:
        missing = [
            shard_id
            for shard_id in range(self.num_shards)
            if not self.shard_is_valid(shard_id)
        ]
        if missing:
            preview = missing[:16]
            suffix = "..." if len(missing) > len(preview) else ""
            raise RuntimeError(
                f"Cannot finalize incomplete video-latent cache; missing/invalid shards "
                f"{preview}{suffix} ({len(missing)}/{self.num_shards})."
            )
        payload = {
            "format_version": FORMAT_VERSION,
            "signature_sha256": self.meta["signature_sha256"],
            "num_samples": self.meta["num_samples"],
            "num_shards": self.meta["num_shards"],
        }
        path = self.cache_dir / COMPLETE_FILENAME
        _atomic_write_json(path, payload)
        return path


class VideoLatentCache:
    """Fail-closed, lazy-mmap reader used by each training process."""

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        *,
        expected_signature: Mapping[str, Any],
        max_open_shards: int = 64,
        require_complete: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        if max_open_shards < 1:
            raise ValueError("max_open_shards must be >= 1.")
        self.max_open_shards = int(max_open_shards)
        meta_path = self.cache_dir / META_FILENAME
        complete_path = self.cache_dir / COMPLETE_FILENAME
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing video-latent cache metadata: {meta_path}")
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        found_signature = self.meta.get("signature", {})
        if dict(expected_signature) != found_signature:
            raise ValueError(_signature_error(expected_signature, found_signature))
        if require_complete:
            if not complete_path.is_file():
                raise RuntimeError(
                    f"Video-latent cache is incomplete (missing {COMPLETE_FILENAME}): "
                    f"{self.cache_dir}"
                )
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if complete.get("signature_sha256") != self.meta.get("signature_sha256"):
                raise ValueError(
                    "Video-latent cache COMPLETE marker does not match meta.json; "
                    "rebuild it."
                )
        self.num_samples = int(self.meta["num_samples"])
        self.shard_size = int(self.meta["shard_size"])
        self.num_shards = int(self.meta["num_shards"])
        self.latent_shape = tuple(int(value) for value in self.meta["latent_shape"])
        self._shards: OrderedDict[int, torch.Tensor] = OrderedDict()

        if require_complete:
            missing = [
                shard_id
                for shard_id in range(self.num_shards)
                if not self._shard_path(shard_id).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Completed video-latent cache is missing {len(missing)} shard(s): "
                    f"{missing[:16]}"
                )

    def __len__(self) -> int:
        return self.num_samples

    def _shard_path(self, shard_id: int) -> Path:
        return self.cache_dir / f"shard_{shard_id:06d}.pt"

    def _expected_rows(self, shard_id: int) -> int:
        start = shard_id * self.shard_size
        return min(self.shard_size, self.num_samples - start)

    def _shard(self, shard_id: int) -> torch.Tensor:
        tensor = self._shards.pop(shard_id, None)
        if tensor is None:
            tensor = torch.load(
                str(self._shard_path(shard_id)),
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            expected_shape = (self._expected_rows(shard_id), *self.latent_shape)
            if (
                tensor.dtype is not STORAGE_DTYPE
                or tuple(tensor.shape) != expected_shape
            ):
                raise ValueError(
                    f"Video-latent cache shard {shard_id} has dtype/shape "
                    f"{tensor.dtype}/{tuple(tensor.shape)}, expected "
                    f"{STORAGE_DTYPE}/{expected_shape}."
                )
        self._shards[shard_id] = tensor
        while len(self._shards) > self.max_open_shards:
            self._shards.popitem(last=False)
        return tensor

    def get_row(self, index: int) -> torch.Tensor:
        """Return one exact CPU latent view for DataLoader-worker prefetch."""
        index = int(index)
        if index < 0 or index >= self.num_samples:
            raise IndexError(
                f"Video-latent cache index outside [0, {self.num_samples}): {index}"
            )
        shard_id, row = divmod(index, self.shard_size)
        return self._shard(shard_id)[row]

    def get_batch(
        self,
        indices: torch.Tensor | Sequence[int],
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        non_blocking: bool = True,
    ) -> torch.Tensor:
        """Gather a batch in input order and transfer it to the model device."""
        if dtype is not STORAGE_DTYPE:
            raise ValueError(
                f"Video-latent cache is exact only at {STORAGE_DTYPE}, requested {dtype}."
            )
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device="cpu").reshape(
            -1
        )
        if index_tensor.numel() == 0:
            raise ValueError("Video-latent cache cannot gather an empty batch.")
        invalid = (index_tensor < 0) | (index_tensor >= self.num_samples)
        if bool(invalid.any().item()):
            bad = index_tensor[invalid].tolist()
            raise IndexError(
                f"Video-latent cache index outside [0, {self.num_samples}): {bad[:16]}"
            )

        grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for output_row, index in enumerate(index_tensor.tolist()):
            shard_id, row = divmod(index, self.shard_size)
            grouped[shard_id].append((output_row, row))

        target_device = torch.device(device)
        pin_memory = target_device.type == "cuda" and torch.cuda.is_available()
        output = torch.empty(
            (index_tensor.numel(), *self.latent_shape),
            dtype=STORAGE_DTYPE,
            device="cpu",
            pin_memory=pin_memory,
        )
        for shard_id, locations in grouped.items():
            output_rows = torch.tensor(
                [item[0] for item in locations], dtype=torch.long
            )
            shard_rows = torch.tensor([item[1] for item in locations], dtype=torch.long)
            values = self._shard(shard_id).index_select(0, shard_rows)
            output.index_copy_(0, output_rows, values)
        return output.to(
            device=target_device,
            dtype=dtype,
            non_blocking=bool(non_blocking and pin_memory),
        )


class VideoLatentPrefetchDataset(torch.utils.data.Dataset):
    """Add exact cache rows outside the signature-bound base dataset."""

    def __init__(self, dataset: Any, cache: VideoLatentCache) -> None:
        self.validate(dataset, cache)
        self.dataset = dataset
        self.cache = cache

    @staticmethod
    def validate(dataset: Any, cache: VideoLatentCache) -> None:
        """Validate wrapper construction without mutating the base dataset."""
        if len(dataset) != len(cache):
            raise ValueError(
                "Video-latent cache and training dataset lengths differ: "
                f"{len(cache)} != {len(dataset)}."
            )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        if CACHE_INDEX_KEY not in sample:
            raise RuntimeError(
                "Base dataset did not emit the actual video-latent cache index."
            )
        sample[CACHE_LATENTS_KEY] = self.cache.get_row(int(sample[CACHE_INDEX_KEY]))
        return sample

    def __getattr__(self, name: str) -> Any:
        if name in {"dataset", "cache"}:
            raise AttributeError(name)
        dataset = object.__getattribute__(self, "dataset")
        return getattr(dataset, name)


class VideoLatentOnlyDataset(torch.utils.data.Dataset):
    """Load non-RGB fields and attach the exact cache row in each worker."""

    def __init__(self, dataset: Any, cache: VideoLatentCache) -> None:
        self.validate(dataset, cache)
        self.dataset = dataset
        self.cache = cache

    @staticmethod
    def validate(dataset: Any, cache: VideoLatentCache) -> None:
        """Validate wrapper construction without mutating the base dataset."""
        if len(dataset) != len(cache):
            raise ValueError(
                "Video-latent cache and training dataset lengths differ: "
                f"{len(cache)} != {len(dataset)}."
            )
        if not hasattr(dataset, "get_without_video"):
            raise TypeError("Raw-video omission requires dataset.get_without_video().")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset.get_without_video(index)
        if "video" in sample:
            raise RuntimeError("Image-free dataset unexpectedly emitted raw video.")
        if CACHE_INDEX_KEY not in sample:
            raise RuntimeError(
                "Image-free dataset did not emit the actual cache index."
            )
        sample[CACHE_LATENTS_KEY] = self.cache.get_row(int(sample[CACHE_INDEX_KEY]))
        return sample

    def __getattr__(self, name: str) -> Any:
        if name in {"dataset", "cache"}:
            raise AttributeError(name)
        dataset = object.__getattribute__(self, "dataset")
        return getattr(dataset, name)


class VideoLatentNativeTeacherOnlyDataset(torch.utils.data.Dataset):
    """Attach cached policy latents while loading only native teacher RGB."""

    def __init__(self, dataset: Any, cache: VideoLatentCache) -> None:
        self.validate(dataset, cache)
        self.dataset = dataset
        self.cache = cache

    @staticmethod
    def validate(dataset: Any, cache: VideoLatentCache) -> None:
        if len(dataset) != len(cache):
            raise ValueError(
                "Video-latent cache and training dataset lengths differ: "
                f"{len(cache)} != {len(dataset)}."
            )
        if not hasattr(dataset, "get_native_teacher_only"):
            raise TypeError(
                "Selective native teacher loading requires "
                "dataset.get_native_teacher_only()."
            )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset.get_native_teacher_only(index)
        if "video" in sample:
            raise RuntimeError(
                "Native-teacher-only dataset unexpectedly emitted policy RGB."
            )
        native = sample.get("teacher_video_native")
        if not isinstance(native, torch.Tensor) or native.dtype != torch.uint8:
            raise RuntimeError(
                "Native-teacher-only dataset did not emit exact uint8 teacher RGB."
            )
        if CACHE_INDEX_KEY not in sample:
            raise RuntimeError(
                "Native-teacher-only dataset did not emit the actual cache index."
            )
        sample[CACHE_LATENTS_KEY] = self.cache.get_row(int(sample[CACHE_INDEX_KEY]))
        return sample

    def __getattr__(self, name: str) -> Any:
        if name in {"dataset", "cache"}:
            raise AttributeError(name)
        dataset = object.__getattribute__(self, "dataset")
        return getattr(dataset, name)


class VideoLatentNativeTargetCacheOnlyDataset(torch.utils.data.Dataset):
    """Attach cached policy latents without decoding policy or teacher RGB."""

    def __init__(self, dataset: Any, cache: VideoLatentCache) -> None:
        self.validate(dataset, cache)
        self.dataset = dataset
        self.cache = cache

    @staticmethod
    def validate(dataset: Any, cache: VideoLatentCache) -> None:
        if len(dataset) != len(cache):
            raise ValueError(
                "Video-latent cache and training dataset lengths differ: "
                f"{len(cache)} != {len(dataset)}."
            )
        if not hasattr(dataset, "get_native_target_cache_only"):
            raise TypeError(
                "Native target caching requires dataset.get_native_target_cache_only()."
            )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset.get_native_target_cache_only(index)
        if "video" in sample or "teacher_video_native" in sample:
            raise RuntimeError(
                "Native-target-cache-only dataset unexpectedly emitted RGB."
            )
        native_pad = sample.get("teacher_video_native_is_pad")
        if (
            not isinstance(native_pad, torch.Tensor)
            or native_pad.dtype is not torch.bool
        ):
            raise RuntimeError(
                "Native-target-cache-only dataset did not emit its exact padding mask."
            )
        if CACHE_INDEX_KEY not in sample:
            raise RuntimeError(
                "Native-target-cache-only dataset did not emit the actual cache index."
            )
        sample[CACHE_LATENTS_KEY] = self.cache.get_row(int(sample[CACHE_INDEX_KEY]))
        return sample

    def __getattr__(self, name: str) -> Any:
        if name in {"dataset", "cache"}:
            raise AttributeError(name)
        dataset = object.__getattribute__(self, "dataset")
        return getattr(dataset, name)


def _all_loss_branches_have_prefetched_native_targets(injection: Any) -> bool:
    """Return true only when every branch can train without any RGB source."""
    branches = getattr(injection, "branches", None)
    if branches is None:
        active = (injection,)
    else:
        values = getattr(branches, "values", None)
        if values is None:
            return False
        active = tuple(values())
    if not active:
        return False
    for branch in active:
        teacher = getattr(branch, "teacher", None)
        coupling = getattr(branch, "coupling", None)
        is_loss = not bool(
            getattr(coupling, "is_input_coupling", False)
            or getattr(coupling, "is_expert_coupling", False)
        )
        prefetched_key = getattr(teacher, "prefetched_target_key", "")
        if not (
            is_loss
            and str(getattr(teacher, "cache_mode", "off")) == "read"
            and str(getattr(teacher, "video_key", "video")) == "teacher_video_native"
            and isinstance(prefetched_key, str)
            and bool(prefetched_key)
        ):
            return False
    return True


def _distributed_signature(builder, accelerator=None) -> dict[str, Any]:
    if accelerator is None or int(accelerator.num_processes) == 1:
        return builder()
    payload = [builder() if accelerator.is_main_process else None]
    from accelerate.utils import broadcast_object_list

    broadcast_object_list(payload, from_process=0)
    return payload[0]


def _dataset_identity_graph(dataset: Any) -> set[int]:
    """Collect dataset/container identities that can share mutable decode state."""
    if dataset is None:
        return set()
    pending = [dataset]
    identities: set[int] = set()
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in identities:
            continue
        identities.add(identity)
        for name in ("dataset", "lerobot_dataset", "multi_dataset"):
            child = getattr(current, name, None)
            if child is not None:
                pending.append(child)
        for name in ("datasets", "_datasets"):
            children = getattr(current, name, None)
            if isinstance(children, Mapping):
                pending.extend(children.values())
            elif children is not None:
                pending.extend(children)
    return identities


def maybe_attach_video_latent_cache(
    model: Any,
    train_dataset: Any,
    cfg: Any,
    *,
    accelerator: Any = None,
    val_dataset: Any = None,
) -> Any:
    """Attach the exact cache in ``read`` mode; default/off is a strict no-op."""
    cache_cfg = OmegaConf.select(cfg, "video_latent_cache", default=None)
    if cache_cfg is None:
        return train_dataset
    raw_mode = cache_cfg.get("mode", "off")
    if raw_mode is None or raw_mode is False:
        return train_dataset
    mode = str(raw_mode).strip().lower()
    if mode in {"", "off", "none", "false"}:
        return train_dataset
    if mode != "read":
        raise ValueError(
            f"Training supports video_latent_cache.mode=off/read, got {mode!r}."
        )
    from vr4wam.models.wan22.vr4wam import VR4WAM

    model_encoder = getattr(type(model), "_encode_video_latents", None)
    if model_encoder is not VR4WAM._encode_video_latents:
        raise TypeError(
            "Video-latent cache supports models that inherit "
            "VR4WAM._encode_video_latents unchanged. This model overrides or "
            "does not expose that contract; keep the online VAE path or add a "
            "separately validated cache profile."
        )
    if not hasattr(train_dataset, "enable_video_latent_cache_index"):
        raise TypeError(
            "Video-latent cache currently requires RobotVideoDataset with "
            "enable_video_latent_cache_index()."
        )
    if bool(getattr(train_dataset, "skip_padding_as_possible", False)):
        raise ValueError(
            "Video-latent cache is incompatible with skip_padding_as_possible=true "
            "because that option randomly changes the requested sample index."
        )
    cache_dir = cache_cfg.get("dir")
    if not cache_dir:
        raise ValueError(
            "video_latent_cache.mode=read requires video_latent_cache.dir."
        )
    vae_path = getattr(model, "model_paths", {}).get("vae")
    if not vae_path:
        raise ValueError(
            "Model does not expose model_paths['vae']; cannot verify cache."
        )

    def build_signature() -> dict[str, Any]:
        return build_video_latent_cache_signature(
            data_cfg=cfg.data.train,
            dataset=train_dataset,
            vae=model.vae,
            vae_path=vae_path,
            model_dtype=model.torch_dtype,
            device=model.device,
            multiview=getattr(model, "multiview", None),
        )

    signature = _distributed_signature(build_signature, accelerator=accelerator)
    expected_cache_signature = signature
    compatibility = cache_cfg.get("compatibility")
    if compatibility is not None:
        expected_cache_signature = _validated_compatibility_cache_signature(
            cache_dir,
            signature,
            compatibility,
        )
    cache = VideoLatentCache(
        cache_dir,
        expected_signature=expected_cache_signature,
        max_open_shards=int(cache_cfg.get("max_open_shards", 64)),
    )
    prefetch_in_workers = bool(cache_cfg.get("prefetch_in_workers", False))
    omit_raw_video = bool(cache_cfg.get("omit_raw_video", False))
    if omit_raw_video:
        if not prefetch_in_workers:
            raise ValueError(
                "video_latent_cache.omit_raw_video=true requires "
                "prefetch_in_workers=true."
            )
        if _dataset_identity_graph(train_dataset) & _dataset_identity_graph(
            val_dataset
        ):
            raise ValueError(
                "Raw-video omission requires distinct train and validation dataset "
                "graphs because it disables image decoding on the training dataset."
            )
        uses_native_teacher = bool(
            getattr(model, "injection", None) is not None
            and getattr(train_dataset, "emit_native_teacher_video", False)
        )
        if getattr(model, "injection", None) is not None and not uses_native_teacher:
            raise ValueError(
                "Raw-video omission is currently limited to models without VFM "
                "injection or native-per-camera teachers with selective RGB."
            )
        if bool(getattr(train_dataset, "emit_full_video", False)) or bool(
            getattr(train_dataset, "emit_past_video", False)
        ):
            raise ValueError(
                "Raw-video omission is incompatible with full/past video payloads."
            )
        if uses_native_teacher:
            target_cache_only = _all_loss_branches_have_prefetched_native_targets(
                model.injection
            )
            method_suffix = (
                "native_target_cache_only"
                if target_cache_only
                else "native_teacher_only"
            )
            enable_dataset = getattr(
                train_dataset, f"enable_video_latent_{method_suffix}", None
            )
            validate_dataset = getattr(
                train_dataset, f"validate_video_latent_{method_suffix}", None
            )
            if enable_dataset is None or validate_dataset is None:
                raise TypeError(
                    "Native teacher raw-video omission requires the matching "
                    f"{method_suffix} dataset validation and enablement methods."
                )
            validate_dataset()
            wrapper_type = (
                VideoLatentNativeTargetCacheOnlyDataset
                if target_cache_only
                else VideoLatentNativeTeacherOnlyDataset
            )
            wrapper_type.validate(train_dataset, cache)
            enable_dataset()
            train_dataset = wrapper_type(train_dataset, cache)
        else:
            if not hasattr(train_dataset, "enable_video_latent_only"):
                raise TypeError(
                    "Raw-video omission requires RobotVideoDataset "
                    "enable_video_latent_only()."
                )
            validate_dataset = getattr(
                train_dataset, "validate_video_latent_only", None
            )
            if validate_dataset is None:
                raise TypeError(
                    "Raw-video omission requires non-mutating dataset validation."
                )
            validate_dataset()
            VideoLatentOnlyDataset.validate(train_dataset, cache)
            train_dataset.enable_video_latent_only()
            train_dataset = VideoLatentOnlyDataset(train_dataset, cache)
    elif prefetch_in_workers:
        VideoLatentPrefetchDataset.validate(train_dataset, cache)
        train_dataset.enable_video_latent_cache_index()
        train_dataset = VideoLatentPrefetchDataset(train_dataset, cache)
    else:
        train_dataset.enable_video_latent_cache_index()
    model.video_latent_cache = cache
    logger.info(
        "Frozen VAE latent cache enabled: %s (%d samples, %d shards, shape=%s, "
        "prefetch_in_workers=%s, omit_raw_video=%s).",
        cache.cache_dir,
        cache.num_samples,
        cache.num_shards,
        cache.latent_shape,
        prefetch_in_workers,
        omit_raw_video,
    )
    return train_dataset
