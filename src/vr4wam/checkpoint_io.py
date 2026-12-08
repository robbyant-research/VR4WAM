# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Checkpoint files in the PyTorch format of training runs and in the safetensors format of the released models.

A VR4WAM checkpoint is a dictionary whose entries are state dictionaries (``mot``, ``proprio_encoder``, ...), single
tensors, or plain values (``step``, ``model_variant``, ``action_interface``, ...). The safetensors file stores each
tensor of a state dictionary as ``<entry>.<key>`` and each single tensor as ``<entry>``; the plain values and the
layout go into its metadata as JSON. Loading the file gives back the dictionary of the original checkpoint, so
everything that reads a checkpoint works on both formats. This module needs only ``torch`` and ``safetensors``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

SAFETENSORS_SUFFIX = ".safetensors"
METADATA_KEY = "vr4wam"
FORMAT_VERSION = 1


def is_safetensors(path: str | Path) -> bool:
    return Path(str(path)).suffix == SAFETENSORS_SUFFIX


def resolve_artifact_path(path: str | Path | None) -> str | None:
    """The file at ``path``, or the ``.safetensors`` file of the same name when ``path`` names a missing ``.pt``.

    Configs name interface artifacts ``encoder.pt``; the released ones are ``encoder.safetensors``.
    """
    if path in (None, ""):
        return None
    candidate = Path(str(path))
    if candidate.is_file():
        return str(candidate)
    if candidate.suffix != SAFETENSORS_SUFFIX:
        converted = candidate.with_suffix(SAFETENSORS_SUFFIX)
        if converted.is_file():
            return str(converted)
    return None


def load_checkpoint_payload(path: str | Path, *, weights_only: bool | None = None) -> dict[str, Any]:
    """Read a checkpoint dictionary from a ``.safetensors`` file or a PyTorch file (``torch.load`` on CPU)."""
    if is_safetensors(path):
        return _load_safetensors(str(path))
    kwargs = {} if weights_only is None else {"weights_only": weights_only}
    return torch.load(str(path), map_location="cpu", **kwargs)


def save_checkpoint_safetensors(payload: Mapping[str, Any], path: str | Path) -> None:
    """Write a checkpoint dictionary as a safetensors file that :func:`load_checkpoint_payload` reads back exactly."""
    from safetensors.torch import save_file

    tensors: dict[str, torch.Tensor] = {}
    groups: list[str] = []
    singles: list[str] = []
    values: dict[str, Any] = {}
    for name, value in payload.items():
        if not isinstance(name, str) or not name or "." in name:
            raise ValueError(f"Checkpoint entry names must be non-empty strings without '.', got {name!r}.")
        if torch.is_tensor(value):
            tensors[name] = value
            singles.append(name)
        elif isinstance(value, Mapping) and value and all(torch.is_tensor(item) for item in value.values()):
            for key, tensor in value.items():
                if not isinstance(key, str) or not key:
                    raise ValueError(f"State dictionary keys of {name!r} must be non-empty strings, got {key!r}.")
                tensors[f"{name}.{key}"] = tensor
            groups.append(name)
        else:
            if _contains_tensor(value):
                raise ValueError(f"Entry {name!r} mixes tensors with other values; it cannot be stored.")
            try:
                restored = json.loads(json.dumps(value, allow_nan=False))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Entry {name!r} is not JSON serializable: {error}") from error
            if restored != value:
                raise ValueError(f"Entry {name!r} changes under JSON (tuples or non-string keys); store lists.")
            values[name] = value
    layout = {
        "format_version": FORMAT_VERSION,
        "entries": list(payload.keys()),
        "tensor_groups": groups,
        "tensors": singles,
        "values": values,
    }
    metadata = {"format": "pt", METADATA_KEY: json.dumps(layout, allow_nan=False)}
    save_file(_independent_contiguous(tensors), str(path), metadata=metadata)


def compare_checkpoint_payloads(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """Differences between two checkpoint dictionaries: entry names, tensor names, dtypes, shapes, values."""
    problems: list[str] = []
    if list(expected.keys()) != list(actual.keys()):
        problems.append(f"entries differ: {list(expected.keys())} != {list(actual.keys())}")
    for name in expected.keys() & actual.keys():
        a, b = expected[name], actual[name]
        if torch.is_tensor(a) or torch.is_tensor(b):
            problems.extend(_compare_tensor(name, a, b))
        elif isinstance(a, Mapping) and a and all(torch.is_tensor(item) for item in a.values()):
            if not isinstance(b, Mapping) or set(a) != set(b):
                problems.append(f"{name}: state dictionary keys differ")
                continue
            for key in a:
                problems.extend(_compare_tensor(f"{name}.{key}", a[key], b[key]))
        elif a != b:
            problems.append(f"{name}: {a!r} != {b!r}")
    return problems


def _compare_tensor(name: str, a: Any, b: Any) -> list[str]:
    if not (torch.is_tensor(a) and torch.is_tensor(b)):
        return [f"{name}: tensor on one side only"]
    if a.dtype != b.dtype or a.shape != b.shape:
        return [f"{name}: {a.dtype} {tuple(a.shape)} != {b.dtype} {tuple(b.shape)}"]
    if not torch.equal(a, b):
        return [f"{name}: values differ"]
    return []


def _load_safetensors(path: str) -> dict[str, Any]:
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        raw = (handle.metadata() or {}).get(METADATA_KEY)
        if raw is None:
            raise ValueError(f"{path} is not a VR4WAM checkpoint: its metadata has no {METADATA_KEY!r} entry.")
        layout = json.loads(raw)
        if layout.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"{path} has checkpoint format_version {layout.get('format_version')!r}; "
                f"this code reads version {FORMAT_VERSION}."
            )
        singles = set(layout["tensors"])
        groups: dict[str, dict[str, torch.Tensor]] = {name: {} for name in layout["tensor_groups"]}
        loaded: dict[str, Any] = {}
        for key in handle.keys():
            if key in singles:
                loaded[key] = handle.get_tensor(key)
                continue
            group, sep, sub = key.partition(".")
            if not sep or group not in groups:
                raise ValueError(f"{path} holds tensor {key!r} outside the entries named in its metadata.")
            groups[group][sub] = handle.get_tensor(key)
    missing = sorted(singles - loaded.keys()) + sorted(name for name, group in groups.items() if not group)
    if missing:
        raise ValueError(f"{path} lacks the tensors of entries {missing}.")
    loaded.update(groups)
    loaded.update(layout["values"])
    return {name: loaded[name] for name in layout["entries"]}


def _contains_tensor(value: Any) -> bool:
    if torch.is_tensor(value):
        return True
    if isinstance(value, Mapping):
        return any(_contains_tensor(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_tensor(item) for item in value)
    return False


def _independent_contiguous(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Contiguous tensors that share no storage (safetensors refuses tied or overlapping tensors)."""
    out: dict[str, torch.Tensor] = {}
    seen: set[int] = set()
    for key, tensor in tensors.items():
        tensor = tensor.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        pointer = tensor.untyped_storage().data_ptr()
        if pointer in seen and tensor.numel() > 0:
            tensor = tensor.clone()
            pointer = tensor.untyped_storage().data_ptr()
        seen.add(pointer)
        out[key] = tensor.contiguous()
    return out
