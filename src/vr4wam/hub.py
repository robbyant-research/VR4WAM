# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Released VR4WAM models on the Hugging Face Hub.

A released model is named ``hf://<organisation>/<repository>/<model>``, for example
``hf://Robbyant-Research/VR4WAM/libero/vjepa21_wan_vae_ff``. Commands that take a checkpoint (``ckpt=``,
``finetune_checkpoint=``, ``--checkpoint``, ``--checkpoint-dir``, ``ckpt_setting``) also take such a name: the files
are downloaded into the Hugging Face cache on first use and read from there afterwards. The ``config.json`` of the
repository lists its models, their files and the config overrides that build them; :func:`from_pretrained` builds a
model from that list. Set ``HF_HUB_OFFLINE=1`` to work from the cache only.
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HUB_PREFIX = "hf://"
DEFAULT_REPOSITORY = "Robbyant-Research/VR4WAM"
INDEX_FILE = "config.json"
INDEX_VERSION = 1


@dataclass(frozen=True)
class HubModel:
    """A released model in the local Hugging Face cache."""

    repo_id: str
    name: str
    root: Path  # the local copy of the repository (only the downloaded files are there)
    weights: Path
    dataset_stats: Path | None
    overrides: tuple[str, ...]
    step: int | None

    @property
    def directory(self) -> Path:
        return self.weights.parent


def is_hub_name(value: Any) -> bool:
    # A name that went through pathlib reads "hf:/..." (Path collapses the double slash).
    return isinstance(value, (str, Path)) and str(value).startswith("hf:/")


def parse_hub_name(value: str | Path) -> tuple[str, str]:
    """``hf://<organisation>/<repository>/<model>`` -> (``<organisation>/<repository>``, ``<model>``)."""
    text = str(value)
    parts = [part for part in text[len("hf:") :].split("/") if part] if is_hub_name(text) else []
    if len(parts) < 3:
        raise ValueError(
            f"{text!r} is not a released model name; expected hf://<organisation>/<repository>/<model>, "
            f"e.g. {HUB_PREFIX}{DEFAULT_REPOSITORY}/libero/wan_vae."
        )
    return "/".join(parts[:2]), "/".join(parts[2:])


def read_index(repo_id: str = DEFAULT_REPOSITORY, *, revision: str | None = None) -> tuple[dict[str, Any], Path]:
    """The model list (``config.json``) of a model repository, and the local folder of that revision."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id, INDEX_FILE, revision=revision))
    index = json.loads(path.read_text())
    if index.get("vr4wam_index_version") != INDEX_VERSION:
        raise ValueError(
            f"{repo_id}/{INDEX_FILE} has index version {index.get('vr4wam_index_version')!r}; "
            f"this code reads version {INDEX_VERSION}."
        )
    return index, path.parent


def download_model(name: str, *, repo_id: str | None = None, revision: str | None = None) -> HubModel:
    """Download one released model (``libero/wan_vae`` or ``hf://.../libero/wan_vae``) and return its local files."""
    if is_hub_name(name):
        repo_id, name = parse_hub_name(name)
    return _download_model(name, repo_id or DEFAULT_REPOSITORY, revision)


@functools.lru_cache(maxsize=None)
def _download_model(name: str, repo_id: str, revision: str | None) -> HubModel:
    from huggingface_hub import hf_hub_download

    index, snapshot = read_index(repo_id, revision=revision)
    models = index.get("models", {})
    if name not in models:
        raise KeyError(f"{repo_id} has no model {name!r}; its models are: {', '.join(sorted(models))}.")
    entry = models[name]
    # The cache keeps each revision in a folder named by its commit: fetch the files of the index's commit, which
    # also reads them from the cache without asking the Hub again.
    pinned = snapshot.name if snapshot.parent.name == "snapshots" else revision
    local = {filename: Path(hf_hub_download(repo_id, filename, revision=pinned)) for filename in entry["files"]}
    stats_name = entry.get("dataset_stats")
    return HubModel(
        repo_id=repo_id,
        name=name,
        root=snapshot,
        weights=local[entry["weights"]],
        dataset_stats=local[stats_name] if stats_name else None,
        overrides=tuple(entry.get("overrides", ())),
        step=entry.get("step"),
    )


def resolve_checkpoint(value: Any) -> Any:
    """The local weights file for a released model name; any other value is returned unchanged."""
    return str(download_model(str(value)).weights) if is_hub_name(value) else value


def resolve_checkpoint_dir(value: Any) -> Any:
    """The local directory of a released model (its weights and ``dataset_stats.json``); other values unchanged."""
    return str(download_model(str(value)).directory) if is_hub_name(value) else value


def resolve_dataset_stats(stats: Any, checkpoint: Any = None) -> Any:
    """The ``dataset_stats.json`` to use: ``stats`` itself, or that of a released model named by ``stats`` or, when
    ``stats`` is empty, by ``checkpoint``."""
    source = stats if is_hub_name(stats) else checkpoint if stats in (None, "", "None", "null") else None
    if source is None or not is_hub_name(source):
        return stats
    model = download_model(str(source))
    if model.dataset_stats is None:
        raise ValueError(f"{source} has no dataset_stats.json (a pretrained model is not a policy for a benchmark).")
    return str(model.dataset_stats)


def hub_interface_dir(value: Any) -> str | None:
    """The ``interfaces/`` folder next to a released model (from ``hf://...`` or a local ``hf download`` tree)."""
    if is_hub_name(value):
        iface = download_model(str(value)).root / "interfaces"
        return str(iface) if iface.is_dir() else None
    if value in (None, "", "None", "null"):
        return None
    raw = Path(os.path.abspath(os.path.expanduser(os.path.expandvars(str(value)))))
    candidates = [raw, *list(raw.parents)[:4]]
    if raw.exists():
        resolved = raw.resolve()
        candidates.extend([resolved, *list(resolved.parents)[:4]])
    for parent in candidates:
        iface = parent / "interfaces"
        if (iface / "vjepa21" / "pca" / "encoder.safetensors").is_file() or (
            iface / "vjepa21" / "pca" / "encoder.pt"
        ).is_file():
            return str(iface)
    return None


def use_hub_interfaces(cfg: Any, checkpoint_or_dir: Any) -> str | None:
    """Point ``cfg.benchmark.interface_dir`` at the released model's ``interfaces/`` folder when needed."""
    from omegaconf import OmegaConf

    from .checkpoint_io import resolve_artifact_path

    iface = hub_interface_dir(checkpoint_or_dir)
    if iface is None:
        return None
    current = OmegaConf.select(cfg, "benchmark.interface_dir")
    if not is_hub_name(checkpoint_or_dir) and current:
        if resolve_artifact_path(Path(str(current)) / "vjepa21" / "pca" / "encoder.pt") is not None:
            return str(current)
    OmegaConf.update(cfg, "benchmark.interface_dir", iface)
    return iface


def default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "configs"


def from_pretrained(
    repo_or_name: str,
    name: str | None = None,
    *,
    revision: str | None = None,
    overrides: Sequence[str] = (),
    device: str = "cuda",
    torch_dtype=None,
    load_text_encoder: bool | None = None,
    config_dir: str | Path | None = None,
):
    """Build a released model with the configs of this code and load its weights.

    ``from_pretrained("libero/wan_vae")``, ``from_pretrained("Robbyant-Research/VR4WAM", "libero/wan_vae")`` and
    ``from_pretrained("hf://Robbyant-Research/VR4WAM/libero/wan_vae")`` are the same model. ``overrides`` are added
    after those of the repository. The model is returned in eval mode, with ``model.pretrained`` (a
    :class:`HubModel`: weights, ``dataset_stats.json``, overrides) and ``model.pretrained_config`` (the composed
    config). Pass ``load_text_encoder=True`` when encoding prompts online (e.g. ``model.infer_action(prompt=...)``).
    Frozen encoders and the Wan2.2 files are read from the paths of the configs, as in training (see the README).
    """
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    if name is None:
        hub = download_model(repo_or_name, revision=revision)
    else:
        hub = download_model(name, repo_id=repo_or_name, revision=revision)
    config_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    if not (config_dir / "train.yaml").is_file():
        raise FileNotFoundError(
            f"No VR4WAM configs at {config_dir}; install the code repository in editable mode or pass config_dir."
        )
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base=None):
        cfg = compose(config_name="train", overrides=[*hub.overrides, *overrides])
    explicit_keys = {ov.split("=", 1)[0].lstrip("+~") for ov in overrides}
    # The PCA interface of the V-JEPA 2.1 models comes with the repository (interfaces/vjepa21/pca/).
    if "benchmark.interface_dir" not in explicit_keys and (hub.root / "interfaces").is_dir():
        OmegaConf.update(cfg, "benchmark.interface_dir", str(hub.root / "interfaces"))
    # Every learned DiT parameter comes from hub.weights; skip unused Wan2.2 backbone loads and scratch randomization.
    if "model.skip_dit_load_from_pretrain" not in explicit_keys:
        OmegaConf.update(cfg, "model.skip_dit_load_from_pretrain", True)
    if "model.action_dit_pretrained_path" not in explicit_keys:
        OmegaConf.update(cfg, "model.action_dit_pretrained_path", None)
    if load_text_encoder is not None and "model.load_text_encoder" not in explicit_keys:
        OmegaConf.update(cfg, "model.load_text_encoder", bool(load_text_encoder))
    model = instantiate(cfg.model, model_dtype=torch_dtype or torch.bfloat16, device=device)
    model.load_checkpoint(str(hub.weights))
    model = model.to(device).eval()
    model.pretrained = hub
    model.pretrained_config = cfg
    return model
