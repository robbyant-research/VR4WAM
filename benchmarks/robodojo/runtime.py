# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
try:
    from .protocol import PROTOCOL_ENV, load_protocol, resolve_protocol_path, runnable_tasks
except ImportError:
    from protocol import PROTOCOL_ENV, load_protocol, resolve_protocol_path, runnable_tasks

# Deploy settings the overlay writes into XPolicyLab's FastWAM deploy.yml. sim_overrides (the evaluated
# model's Hydra overrides) has no default: it must name the checkpoint's benchmark / space(s) / coupling.
DEPLOY_DEFAULTS = {"sim_cfg_name": "sim_robotwin.yaml"}
DEPLOY_KEYS = ("sim_cfg_name", "sim_overrides")


RUNTIME_MANIFEST = ".fastwam_robodojo_runtime.json"
# Marks the policy-dir `data` link (relative training checkout paths) as created by prepare_runtime.
DATA_LINK_MARKER = ".data.fastwam-link"
SOURCE_REVISIONS_MANIFEST = ".fastwam_source_revisions.json"
EVAL_POLICY_PYTHON_NEEDLE = '="$(python3 -c '
EVAL_POLICY_PYTHON_REPLACEMENT = '="$(CONDA_PREFIX= python3 -c '
EVAL_POLICY_SCALAR_READS = 4
EVAL_POLICY_PYTHONPATH_NEEDLE = (
    'export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"'
)
EVAL_POLICY_PYTHONPATH_REPLACEMENT = (
    'export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/third_party/curobo:'
    '${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"'
)
ROBODOJO_UTILS_INIT = (
    "# Temporary FastWAM compatibility marker: make RoboDojo's local utils "
    "a regular package.\n"
)
EVAL_CLIENT_APP_LAUNCHER_IMPORT = "from isaaclab.app import AppLauncher\n"
EVAL_CLIENT_UTILS_IMPORT = "import utils as _robodojo_local_utils\n"
EVAL_CLIENT_APP_CREATED = "simulation_app = app_launcher.app\n"
EVAL_CLIENT_CDN_ALIAS = (
    "# FastWAM offline overlay: serve NVIDIA content-CDN files from a local mirror when one is configured.\n"
    "if os.environ.get(\"VR4WAM_OV_CONTENT_MIRROR\"):\n"
    "    import omni.client as _fastwam_omni_client\n"
    "\n"
    "    for _fastwam_cdn in (\n"
    "        \"https://omniverse-content-production.s3.us-west-2.amazonaws.com/\",\n"
    "        \"https://omniverse-content-production.s3-us-west-2.amazonaws.com/\",\n"
    "        \"http://omniverse-content-production.s3.us-west-2.amazonaws.com/\",\n"
    "        \"http://omniverse-content-production.s3-us-west-2.amazonaws.com/\",\n"
    "    ):\n"
    "        _fastwam_omni_client.set_alias(_fastwam_cdn, os.environ[\"VR4WAM_OV_CONTENT_MIRROR\"])\n"
    "    print(\"VR4WAM_OV_CONTENT_MIRROR\", os.environ[\"VR4WAM_OV_CONTENT_MIRROR\"], flush=True)\n"
)
SETUP_ENV_CLIENT_DEPLOY_READ_NEEDLE = "\n    python - <<PY\nimport yaml\n"
SETUP_ENV_CLIENT_DEPLOY_READ_REPLACEMENT = "\n    CONDA_PREFIX= python - <<PY\nimport yaml\n"
SETUP_ENV_CLIENT_JULY_DEPLOY_READ = "read eval_batch yaml_protocol < <(python - <<PY\nimport yaml\n"
LOOPBACK_HOST_PATCHES = (
    ("scripts/internal/run_policy_eval.sh", 'policy_server_ip="localhost"', 'policy_server_ip="127.0.0.1"'),
    ("XPolicyLab/policy/FastWAM/setup_eval_policy_server.sh", "policy_server_host=${10:-localhost}",
     "policy_server_host=${10:-127.0.0.1}"),
)


def _git_head(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() if exc.stderr else str(exc)
        raise RuntimeError(
            f"Failed to resolve git HEAD for {repo_dir}: {detail}"
        ) from exc


def _sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _directory_snapshot(root: Path) -> dict[str, tuple[str, int, str]]:
    """Return a content-and-mode snapshot without following directory symlinks."""
    snapshot: dict[str, tuple[str, int, str]] = {}
    for current_root, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(current_root)
        for name in sorted([*dirnames, *filenames]):
            path = current / name
            relative = path.relative_to(root).as_posix()
            metadata = path.lstat()
            mode = stat.S_IMODE(metadata.st_mode)
            if path.is_symlink():
                snapshot[relative] = ("symlink", mode, os.readlink(path))
            elif path.is_dir():
                snapshot[relative] = ("directory", mode, "")
            elif path.is_file():
                snapshot[relative] = ("file", mode, _sha256(path))
            else:
                raise RuntimeError(f"Unsupported entry in runtime source tree: {path}")
    return snapshot


def _official_runnable_tasks(robodojo_root: Path) -> list[str]:
    inventory = robodojo_root / "scripts" / "internal" / "task_inventory.py"
    try:
        output = subprocess.check_output(
            [os.environ.get("PYTHON", "python3"), str(inventory), "--only-runnable"],
            cwd=robodojo_root,
            text=True,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() if exc.stderr else str(exc)
        raise RuntimeError(f"RoboDojo task inventory failed: {detail}") from exc
    return [line.strip() for line in output.splitlines() if line.strip()]


def _runtime_revisions(
    root: Path,
    repositories: dict[str, Path],
) -> tuple[dict[str, str], dict[str, str]]:
    manifest_path = root / SOURCE_REVISIONS_MANIFEST
    manifest_commits: dict[str, str] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1:
            raise RuntimeError(
                f"Unsupported RoboDojo source manifest schema: {manifest_path}"
            )
        manifest_commits = {
            str(name): str(commit)
            for name, commit in manifest.get("commits", {}).items()
        }

    actual: dict[str, str] = {}
    sources: dict[str, str] = {}
    for name, repo_dir in repositories.items():
        try:
            actual[name] = _git_head(repo_dir)
            sources[name] = "git"
        except RuntimeError:
            if name not in manifest_commits:
                raise RuntimeError(
                    f"Cannot verify source revision for {name} at {repo_dir}. "
                    f"Provide its git metadata or {manifest_path}."
                )
            actual[name] = manifest_commits[name]
            sources[name] = SOURCE_REVISIONS_MANIFEST
    return actual, sources


def validate_runtime(
    robodojo_root: Path,
    *,
    allow_unpinned: bool = False,
    protocol_selector: str | None = None,
) -> dict[str, Any]:
    root = robodojo_root.expanduser().resolve()
    protocol = load_protocol(protocol_selector)
    xpolicylab_root = root / "XPolicyLab"
    isaaclab_root = root / "third_party" / "IsaacLab"
    curobo_root = root / "third_party" / "curobo"
    required_files = [
        root / "scripts" / "robodojo.sh",
        root / "scripts" / "eval_policy.sh",
        root / "scripts" / "internal" / "summarize_result.py",
        root / "src" / "eval_client" / "main.py",
        root / "utils" / "load_file.py",
        root / "task" / "RoboDojo" / "config" / "_task.yml",
        xpolicylab_root / "setup_policy_server.py",
        xpolicylab_root / "policy" / "FastWAM" / "model.py",
        xpolicylab_root / "policy" / "FastWAM" / "deploy.yml",
        isaaclab_root / "source" / "isaaclab" / "isaaclab" / "__init__.py",
        curobo_root / "curobo" / "__init__.py",
    ]
    missing = [
        str(file_path) for file_path in required_files if not file_path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "RoboDojo runtime is incomplete. Initialize the pinned submodules first:\n"
            + "\n".join(f"  - {file_path}" for file_path in missing)
        )

    actual, revision_sources = _runtime_revisions(
        root,
        {
            "robodojo": root,
            "xpolicylab": xpolicylab_root,
            "isaaclab": isaaclab_root,
            "curobo": curobo_root,
        },
    )
    expected = {
        "robodojo": protocol["sources"]["robodojo"]["commit"],
        "xpolicylab": protocol["sources"]["xpolicylab"]["commit"],
        "isaaclab": protocol["sources"]["isaaclab"]["commit"],
        "curobo": protocol["sources"]["curobo"]["commit"],
    }
    if not allow_unpinned and actual != expected:
        raise RuntimeError(
            "RoboDojo runtime commit mismatch; refusing protocol drift. "
            f"expected={expected}, actual={actual}"
        )

    expected_tasks = set(runnable_tasks(protocol))
    actual_tasks = set(_official_runnable_tasks(root))
    if expected_tasks != actual_tasks:
        raise RuntimeError(
            "RoboDojo task inventory does not match protocol.json. "
            f"missing={sorted(expected_tasks - actual_tasks)}, "
            f"extra={sorted(actual_tasks - expected_tasks)}"
        )

    return {
        "robodojo_root": str(root),
        "protocol": resolve_protocol_path(protocol_selector).name,
        "commits": actual,
        "revision_sources": revision_sources,
        "runnable_tasks": len(actual_tasks),
        "logical_tasks": protocol["evaluation"]["logical_task_count"],
        "required_cells": protocol["evaluation"]["required_cells"],
    }


def resolve_policy_files(repo: Path, policy_files: dict[str, str] | None) -> dict[str, Path]:
    """Files installed into XPolicyLab/policy/<name>/ over the upstream ones (name -> source)."""
    resolved: dict[str, Path] = {}
    for name, source in (policy_files or {}).items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name.endswith(".upstream"):
            raise ValueError(f"Policy file names are plain file names, got {name!r}")
        path = Path(source)
        path = path if path.is_absolute() else repo / path
        if not path.is_file():
            raise FileNotFoundError(f"Policy file source not found: {path}")
        resolved[name] = path
    return resolved


def resolve_deploy_settings(
    repo: Path,
    deploy_settings: dict[str, str] | None,
    protocol_selector: str | None = None,
    base_deploy: Path | None = None,
) -> dict[str, str]:
    """The deploy.yml values the overlay writes: defaults, then the non-null values of an installed deploy.yml
    (``base_deploy``), then explicit --deploy-set values."""
    defaults = dict(
        (load_protocol(protocol_selector).get("policy") or {}).get("deploy_defaults", DEPLOY_DEFAULTS)
    )
    if base_deploy is not None:
        import yaml

        installed = yaml.safe_load(base_deploy.read_text(encoding="utf-8")) or {}
        for key in DEPLOY_KEYS:
            if installed.get(key) not in (None, "", "null", "None"):
                defaults[key] = installed[key] if isinstance(installed[key], str) else json.dumps(installed[key])
    settings = {**defaults, **{str(k): str(v) for k, v in (deploy_settings or {}).items()}}
    for key in DEPLOY_KEYS:
        if not settings.get(key) or settings[key] in {"null", "None"}:
            raise ValueError(
                f"Deploy setting `{key}` is required (pass --deploy-set {key}=... ; sim_overrides is the "
                'evaluated model\'s Hydra overrides, e.g. \'["benchmark=robodojo_finetune", "space=vjepa21"]\').'
            )
    if not (repo / "configs" / settings["sim_cfg_name"]).is_file():
        raise FileNotFoundError(f"Sim config not found: {repo / 'configs' / settings['sim_cfg_name']}")
    overrides = json.loads(settings["sim_overrides"])
    if not isinstance(overrides, list) or not all(isinstance(item, str) for item in overrides):
        raise ValueError("sim_overrides must be a JSON list of Hydra overrides.")
    return settings


def _replace_deploy_setting(text: str, key: str, value: str) -> str:
    pattern = rf"(?m)^{re.escape(key)}:\s*.*$"
    updated, count = re.subn(pattern, f"{key}: {value}", text)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one `{key}` entry in XPolicyLab FastWAM deploy.yml."
        )
    return updated


def _patch_eval_policy_scalar_reads(text: str) -> str:
    unpatched = text.count(EVAL_POLICY_PYTHON_NEEDLE)
    patched = text.count(EVAL_POLICY_PYTHON_REPLACEMENT)
    if unpatched == EVAL_POLICY_SCALAR_READS and patched == 0:
        return text.replace(
            EVAL_POLICY_PYTHON_NEEDLE,
            EVAL_POLICY_PYTHON_REPLACEMENT,
        )
    if unpatched == 0 and patched == EVAL_POLICY_SCALAR_READS:
        return text
    raise RuntimeError(
        "Expected exactly four uniform YAML scalar reads in RoboDojo "
        "scripts/eval_policy.sh; refusing a partial or drifted runtime patch. "
        f"unpatched={unpatched}, patched={patched}"
    )


def _patch_setup_env_client_deploy_read(text: str) -> str:
    unpatched = text.count(SETUP_ENV_CLIENT_DEPLOY_READ_NEEDLE)
    patched = text.count(SETUP_ENV_CLIENT_DEPLOY_READ_REPLACEMENT)
    if unpatched == 1 and patched == 0:
        return text.replace(
            SETUP_ENV_CLIENT_DEPLOY_READ_NEEDLE,
            SETUP_ENV_CLIENT_DEPLOY_READ_REPLACEMENT,
        )
    if unpatched == 0 and patched == 1:
        return text
    if unpatched == 0 and patched == 0 and text.count(SETUP_ENV_CLIENT_JULY_DEPLOY_READ) == 1:
        return text
    raise RuntimeError(
        "Expected one deploy.yml read in XPolicyLab utils/setup_env_client.sh (the earlier "
        "RoboDojo form, or the form after `conda activate` since 5d0be149); refusing a partial or drifted "
        f"runtime patch. unpatched={unpatched}, patched={patched}"
    )


def _patch_eval_client_cdn_alias(text: str) -> str:
    marker_count = text.count(EVAL_CLIENT_CDN_ALIAS)
    anchor_count = text.count(EVAL_CLIENT_APP_CREATED)
    if marker_count == 0 and anchor_count == 1:
        return text.replace(EVAL_CLIENT_APP_CREATED, EVAL_CLIENT_APP_CREATED + EVAL_CLIENT_CDN_ALIAS)
    if marker_count == 1 and anchor_count == 1:
        return text
    if marker_count == 0 and anchor_count == 0:
        # No app-creation line (minimal test stubs): nothing to alias. Offline runs check the block is present.
        return text
    raise RuntimeError(
        "Expected one `simulation_app = app_launcher.app` and at most one FastWAM CDN alias block in "
        f"RoboDojo src/eval_client/main.py; refusing runtime drift. anchor={anchor_count}, alias={marker_count}"
    )


def _patch_loopback_host(text: str, needle: str, replacement: str, name: str) -> str:
    unpatched = text.count(needle)
    patched = text.count(replacement)
    if unpatched == 1 and patched == 0:
        return text.replace(needle, replacement)
    if unpatched == 0 and patched == 1:
        return text
    raise RuntimeError(
        f"Expected one policy-server loopback host in RoboDojo {name}; refusing a partial or "
        f"drifted runtime patch. unpatched={unpatched}, patched={patched}"
    )


def _patch_eval_policy_curobo_path(text: str) -> str:
    unpatched = text.count(EVAL_POLICY_PYTHONPATH_NEEDLE)
    patched = text.count(EVAL_POLICY_PYTHONPATH_REPLACEMENT)
    if unpatched == 1 and patched == 0:
        return text.replace(
            EVAL_POLICY_PYTHONPATH_NEEDLE,
            EVAL_POLICY_PYTHONPATH_REPLACEMENT,
        )
    if unpatched == 0 and patched == 1:
        return text
    raise RuntimeError(
        "Expected one uniform RoboDojo client PYTHONPATH export; refusing a "
        "partial or drifted pinned-cuRobo patch. "
        f"unpatched={unpatched}, patched={patched}"
    )


def _patch_eval_client_utils_import(text: str) -> str:
    marker_count = text.count(EVAL_CLIENT_UTILS_IMPORT)
    anchor_count = text.count(EVAL_CLIENT_APP_LAUNCHER_IMPORT)
    if marker_count == 0 and anchor_count == 1:
        return text.replace(
            EVAL_CLIENT_APP_LAUNCHER_IMPORT,
            EVAL_CLIENT_UTILS_IMPORT + "\n" + EVAL_CLIENT_APP_LAUNCHER_IMPORT,
        )
    if marker_count == 1 and anchor_count == 1:
        return text
    raise RuntimeError(
        "Expected one AppLauncher import and at most one FastWAM local-utils "
        "preload in RoboDojo src/eval_client/main.py; refusing runtime drift. "
        f"anchor={anchor_count}, preload={marker_count}"
    )


def prepare_runtime(
    robodojo_root: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    allow_unpinned: bool = False,
    protocol_selector: str | None = None,
    deploy_settings: dict[str, str] | None = None,
    policy_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    root = robodojo_root.expanduser().resolve()
    repo = repo_root.expanduser().resolve()
    validation = validate_runtime(
        root, allow_unpinned=allow_unpinned, protocol_selector=protocol_selector
    )
    overrides = resolve_policy_files(repo, policy_files)
    settings = resolve_deploy_settings(
        repo, deploy_settings, protocol_selector, base_deploy=overrides.get("deploy.yml")
    )

    policy_dir = root / "XPolicyLab" / "policy" / "FastWAM"
    nested_fastwam = policy_dir / "FastWAM"
    upstream_backup = policy_dir / "FastWAM.upstream"
    deploy_file = policy_dir / "deploy.yml"
    deploy_backup = policy_dir / "deploy.yml.upstream"
    eval_policy_file = root / "scripts" / "eval_policy.sh"
    eval_policy_backup = root / "scripts" / "eval_policy.sh.upstream"
    eval_client_file = root / "src" / "eval_client" / "main.py"
    eval_client_backup = root / "src" / "eval_client" / "main.py.upstream"
    setup_env_client_file = root / "XPolicyLab" / "utils" / "setup_env_client.sh"
    setup_env_client_backup = root / "XPolicyLab" / "utils" / "setup_env_client.sh.upstream"
    utils_init_file = root / "utils" / "__init__.py"
    manifest_file = root / RUNTIME_MANIFEST

    if nested_fastwam.is_symlink():
        if nested_fastwam.resolve() != repo:
            raise RuntimeError(
                f"Existing FastWAM overlay points to {nested_fastwam.resolve()}, expected {repo}."
            )
    else:
        if upstream_backup.exists():
            raise RuntimeError(
                f"Refusing to overwrite existing runtime backup: {upstream_backup}"
            )
        if not nested_fastwam.is_dir():
            raise FileNotFoundError(
                f"Official XPolicyLab FastWAM source is missing: {nested_fastwam}"
            )
        nested_fastwam.rename(upstream_backup)
        nested_fastwam.symlink_to(repo, target_is_directory=True)

    data_link = policy_dir / "data"
    data_target = repo / "data"
    if data_link.is_symlink():
        if Path(os.readlink(data_link)) != data_target:
            raise RuntimeError(f"Existing {data_link} points to {os.readlink(data_link)}, expected {data_target}.")
    elif data_link.exists():
        raise RuntimeError(f"Refusing to shadow an upstream {data_link} with the FastWAM data link.")
    else:
        data_link.symlink_to(data_target, target_is_directory=True)
        (policy_dir / DATA_LINK_MARKER).write_text("created by the FastWAM runtime overlay\n", encoding="utf-8")

    if not deploy_backup.exists():
        shutil.copy2(deploy_file, deploy_backup)
    # Other policy files (e.g. an EE-capable model.py) replace the upstream ones; each keeps
    # a <name>.upstream backup, or is recorded as created so restore removes it.
    installed: dict[str, dict[str, Any]] = {}
    for name, source in overrides.items():
        if name == "deploy.yml":
            installed[name] = {"source": str(source), "sha256": _sha256(source), "created": False}
            continue
        target = policy_dir / name
        backup = policy_dir / f"{name}.upstream"
        created_marker = policy_dir / f".{name}.fastwam-created"
        if not backup.exists() and not created_marker.exists():
            if target.is_file():
                shutil.copy2(target, backup)
            else:
                created_marker.write_text("created by the FastWAM runtime overlay\n", encoding="utf-8")
        shutil.copy2(source, target)
        installed[name] = {
            "source": str(source),
            "sha256": _sha256(source),
            "created": created_marker.exists(),
        }
    # Always rewrite from the upstream (or installed) copy so a re-prepare with other
    # settings never inherits values from an earlier overlay.
    base_deploy = overrides.get("deploy.yml", deploy_backup)
    deploy_text = base_deploy.read_text(encoding="utf-8")
    for key, value in settings.items():
        deploy_text = _replace_deploy_setting(deploy_text, key, value)
    deploy_file.write_text(deploy_text, encoding="utf-8")

    if not eval_policy_backup.exists():
        shutil.copy2(eval_policy_file, eval_policy_backup)
    eval_policy_text = _patch_eval_policy_curobo_path(
        eval_policy_file.read_text(encoding="utf-8")
    )
    eval_policy_text = _patch_eval_policy_scalar_reads(eval_policy_text)
    eval_policy_file.write_text(eval_policy_text, encoding="utf-8")

    if not eval_client_backup.exists():
        shutil.copy2(eval_client_file, eval_client_backup)
    eval_client_text = _patch_eval_client_utils_import(
        eval_client_file.read_text(encoding="utf-8")
    )
    eval_client_text = _patch_eval_client_cdn_alias(eval_client_text)
    eval_client_file.write_text(eval_client_text, encoding="utf-8")
    cdn_alias = EVAL_CLIENT_CDN_ALIAS in eval_client_text
    if os.environ.get("VR4WAM_OV_CONTENT_MIRROR") and not cdn_alias:
        raise RuntimeError(
            "VR4WAM_OV_CONTENT_MIRROR is set but src/eval_client/main.py has no app-creation line to alias the "
            "content CDN after; offline scenes would lose their CDN materials."
        )

    # Written (with a backup) only when the patch changes the file: the earlier RoboDojo form stays as is.
    setup_env_client_sha256 = None
    if setup_env_client_file.is_file():
        setup_env_client_text = setup_env_client_file.read_text(encoding="utf-8")
        patched_setup_env_client = _patch_setup_env_client_deploy_read(setup_env_client_text)
        if patched_setup_env_client != setup_env_client_text:
            if not setup_env_client_backup.exists():
                shutil.copy2(setup_env_client_file, setup_env_client_backup)
            setup_env_client_file.write_text(patched_setup_env_client, encoding="utf-8")
        setup_env_client_sha256 = _sha256(setup_env_client_file)

    # Policy server bind / connect host: 127.0.0.1 (each file keeps a <name>.upstream backup).
    loopback_host_sha256: dict[str, str] = {}
    for rel, needle, replacement in LOOPBACK_HOST_PATCHES:
        target = root / rel
        if not target.is_file():
            continue
        text = target.read_text(encoding="utf-8")
        patched_text = _patch_loopback_host(text, needle, replacement, rel)
        if patched_text != text:
            backup = target.with_name(target.name + ".upstream")
            if not backup.exists():
                shutil.copy2(target, backup)
            target.write_text(patched_text, encoding="utf-8")
        loopback_host_sha256[rel] = _sha256(target)

    utils_init_created = False
    if not utils_init_file.exists():
        utils_init_file.write_text(ROBODOJO_UTILS_INIT, encoding="utf-8")
        utils_init_created = True
    elif (
        utils_init_file.is_file()
        and utils_init_file.read_text(encoding="utf-8") == ROBODOJO_UTILS_INIT
    ):
        utils_init_created = True

    payload = {
        "schema_version": 1,
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(repo),
        "robodojo_root": str(root),
        "protocol": validation["protocol"],
        "commits": validation["commits"],
        "overlay": str(nested_fastwam),
        "data_link": str(data_target),
        "deploy_settings": settings,
        "policy_files": installed,
        "deploy_sha256": _sha256(deploy_file),
        "eval_policy_sha256": _sha256(eval_policy_file),
        "eval_client_sha256": _sha256(eval_client_file),
        "setup_env_client_sha256": setup_env_client_sha256,
        "loopback_host_sha256": loopback_host_sha256,
        "cdn_alias": cdn_alias,
        "cdn_mirror": os.environ.get("VR4WAM_OV_CONTENT_MIRROR"),
        "utils_init_created": utils_init_created,
        "utils_init_sha256": _sha256(utils_init_file),
    }
    manifest_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def restore_runtime(robodojo_root: Path, *, repo_root: Path = PROJECT_ROOT) -> None:
    root = robodojo_root.expanduser().resolve()
    repo = repo_root.expanduser().resolve()
    policy_dir = root / "XPolicyLab" / "policy" / "FastWAM"
    nested_fastwam = policy_dir / "FastWAM"
    upstream_backup = policy_dir / "FastWAM.upstream"
    deploy_file = policy_dir / "deploy.yml"
    deploy_backup = policy_dir / "deploy.yml.upstream"
    eval_policy_file = root / "scripts" / "eval_policy.sh"
    eval_policy_backup = root / "scripts" / "eval_policy.sh.upstream"
    eval_client_file = root / "src" / "eval_client" / "main.py"
    eval_client_backup = root / "src" / "eval_client" / "main.py.upstream"
    setup_env_client_file = root / "XPolicyLab" / "utils" / "setup_env_client.sh"
    setup_env_client_backup = root / "XPolicyLab" / "utils" / "setup_env_client.sh.upstream"
    # Loopback-host backups outside the policy dir (the policy-dir one is restored with the policy files below).
    loopback_backups = [
        (root / rel).with_name(Path(rel).name + ".upstream")
        for rel, _needle, _replacement in LOOPBACK_HOST_PATCHES
        if not rel.startswith("XPolicyLab/policy/FastWAM/")
    ]
    utils_init_file = root / "utils" / "__init__.py"
    manifest_file = root / RUNTIME_MANIFEST

    # Installed policy files (prepare_runtime policy_files) other than deploy.yml.
    if policy_dir.is_dir():
        for backup in sorted(policy_dir.glob("*.upstream")):
            if backup.is_file() and backup.name != deploy_backup.name:
                shutil.copy2(backup, policy_dir / backup.name[: -len(".upstream")])
                backup.unlink()
        for marker in sorted(policy_dir.glob(".*.fastwam-created")):
            installed_file = policy_dir / marker.name[1 : -len(".fastwam-created")]
            if installed_file.is_file():
                installed_file.unlink()
            marker.unlink()
        data_marker = policy_dir / DATA_LINK_MARKER
        if data_marker.exists():
            if (policy_dir / "data").is_symlink():
                (policy_dir / "data").unlink()
            data_marker.unlink()

    if nested_fastwam.is_symlink():
        if nested_fastwam.resolve() != repo:
            raise RuntimeError(
                f"Refusing to remove overlay pointing outside the requested FastWAM root: "
                f"{nested_fastwam.resolve()}"
            )
        nested_fastwam.unlink()
    elif nested_fastwam.is_dir() and upstream_backup.is_dir():
        if not manifest_file.is_file():
            raise RuntimeError(
                "Found both the runtime source and its backup without a FastWAM "
                f"runtime manifest; refusing ambiguous cleanup under {policy_dir}."
            )
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (
            Path(str(manifest.get("overlay", ""))) != nested_fastwam
            or Path(str(manifest.get("repo_root", ""))) != repo
        ):
            raise RuntimeError(
                "The stale runtime manifest does not match the requested overlay; "
                f"refusing cleanup under {policy_dir}."
            )
        if _directory_snapshot(nested_fastwam) != _directory_snapshot(upstream_backup):
            raise RuntimeError(
                "The runtime archive was re-extracted over an active overlay, but "
                "the restored source differs from its backup; refusing cleanup."
            )
        # GNU tar replaces the overlay symlink with the archived upstream
        # directory on a persistent stage. The two trees are proven identical,
        # so keep the freshly restored source and discard only its duplicate.
        shutil.rmtree(upstream_backup)
    elif nested_fastwam.is_dir() and not upstream_backup.exists():
        if (
            manifest_file.exists()
            or deploy_backup.exists()
            or eval_policy_backup.exists()
            or eval_client_backup.exists()
            or setup_env_client_backup.exists()
            or any(backup.exists() for backup in loopback_backups)
        ):
            raise RuntimeError(
                "The runtime source is present but its overlay backup is missing; "
                f"refusing incomplete cleanup under {policy_dir}."
            )
        if (
            utils_init_file.is_file()
            and utils_init_file.read_text(encoding="utf-8") == ROBODOJO_UTILS_INIT
        ):
            utils_init_file.unlink()
        return
    elif nested_fastwam.exists():
        raise RuntimeError(
            f"Refusing to replace non-symlink runtime source: {nested_fastwam}"
        )

    if upstream_backup.is_dir():
        upstream_backup.rename(nested_fastwam)
    elif not nested_fastwam.is_dir():
        raise FileNotFoundError(f"Runtime source backup not found: {upstream_backup}")

    if deploy_backup.is_file():
        shutil.copy2(deploy_backup, deploy_file)
        deploy_backup.unlink()
    if eval_policy_backup.is_file():
        shutil.copy2(eval_policy_backup, eval_policy_file)
        eval_policy_backup.unlink()
    if eval_client_backup.is_file():
        shutil.copy2(eval_client_backup, eval_client_file)
        eval_client_backup.unlink()
    if setup_env_client_backup.is_file():
        shutil.copy2(setup_env_client_backup, setup_env_client_file)
        setup_env_client_backup.unlink()
    for backup in loopback_backups:
        if backup.is_file():
            shutil.copy2(backup, backup.with_name(backup.name[: -len(".upstream")]))
            backup.unlink()
    if utils_init_file.is_file():
        if utils_init_file.read_text(encoding="utf-8") != ROBODOJO_UTILS_INIT:
            raise RuntimeError(
                f"Refusing to remove an unrecognized RoboDojo utils package: {utils_init_file}"
            )
        utils_init_file.unlink()
    if manifest_file.is_file():
        manifest_file.unlink()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the pinned RoboDojo/XPolicyLab runtime."
    )
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=PROJECT_ROOT, help="this repository")
    parser.add_argument("--allow-unpinned", action="store_true")
    parser.add_argument(
        "--protocol",
        help=f"Protocol pin name or JSON path (default: ${PROTOCOL_ENV}, else protocol.json: RoboDojo 87c83151).",
    )
    parser.add_argument(
        "--deploy-set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override one existing key of XPolicyLab's FastWAM deploy.yml (repeatable).",
    )
    parser.add_argument(
        "--policy-file",
        action="append",
        default=[],
        metavar="NAME=SRC",
        help="Install SRC (absolute or FastWAM-relative) as XPolicyLab/policy/FastWAM/NAME (repeatable).",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--restore", action="store_true")
    return parser.parse_args()


def parse_deploy_settings(items: list[str]) -> dict[str, str]:
    """KEY=VALUE items (deploy.yml keys, or policy file names for --policy-file)."""
    settings: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", key):
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        settings[key] = value
    return settings


def main() -> None:
    args = _parse_args()
    if args.protocol:
        resolve_protocol_path(args.protocol)
        os.environ[PROTOCOL_ENV] = args.protocol
    if args.restore:
        restore_runtime(args.robodojo_root, repo_root=args.repo_root)
        print("RoboDojo runtime overlay restored.")
        return
    if args.check:
        payload = validate_runtime(
            args.robodojo_root,
            allow_unpinned=args.allow_unpinned,
            protocol_selector=args.protocol,
        )
    else:
        payload = prepare_runtime(
            args.robodojo_root,
            repo_root=args.repo_root,
            allow_unpinned=args.allow_unpinned,
            protocol_selector=args.protocol,
            deploy_settings=parse_deploy_settings(args.deploy_set),
            policy_files=parse_deploy_settings(args.policy_file),
        )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
