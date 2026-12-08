# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Pure (stdlib-only) task-sharding + GPU-mapping helpers for the persistent LIBERO eval engine.

Kept free of torch / libero / hydra imports so the correctness-critical sharding logic is
CPU-unit-testable without the eval stack.
Used by ``eval_libero_worker.py`` (the worker) and ``run_libero_manager.py`` (the manager).
"""

from __future__ import annotations

from pathlib import Path


_DISTRIBUTED_ENV_KEYS = frozenset(
    {
        "GROUP_RANK",
        "GROUP_WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "MV2_COMM_WORLD_RANK",
        "MV2_COMM_WORLD_SIZE",
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "PMI_FD",
        "PMI_RANK",
        "PMI_SIZE",
        "RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "TORCHELASTIC_RUN_ID",
        "WORLD_SIZE",
    }
)


def standalone_worker_env(base_env: dict[str, str]) -> dict[str, str]:
    """Remove inherited distributed-launch state from an eval worker environment.

    Persistent LIBERO workers are independent single-GPU processes. A multi-node
    job launcher injects one distributed rank per node for training, and forwarding that
    state makes all local workers on a node contend for the same rendezvous port.
    Node-level sharding uses ``NODE_SIZE``/``NODE_RANK``, which are intentionally
    preserved.
    """

    return {
        key: value
        for key, value in base_env.items()
        if key not in _DISTRIBUTED_ENV_KEYS
    }


def read_shard(task_file: Path, worker_index: int, num_workers: int) -> list[tuple[str, int]]:
    """Interleaved static shard: worker ``i`` takes task lines where ``idx % num_workers == i``.

    The task file is suite-grouped (all ``libero_10``, then ``libero_goal``, ...), so striding
    by ``num_workers`` hands every worker a balanced suite mix — and therefore a balanced
    episode-length / cost mix. Guarantees (covered by tests): the union over all workers is
    exactly the file's tasks, and the shards are pairwise disjoint.

    Returns ``[(suite, task_id), ...]``.
    """
    if num_workers <= 0:
        raise ValueError(f"num_workers must be positive, got {num_workers}")
    if not (0 <= worker_index < num_workers):
        raise ValueError(f"worker_index {worker_index} out of range [0, {num_workers})")
    shard: list[tuple[str, int]] = []
    with Path(task_file).open("r", encoding="utf-8") as f:
        idx = 0
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if idx % num_workers == worker_index:
                suite, task_id = line.split(",")
                shard.append((suite.strip(), int(task_id)))
            idx += 1
    return shard


def read_worker_group(
    task_file: Path,
    *,
    first_worker_index: int,
    worker_count: int,
    num_workers: int,
) -> set[tuple[str, int]]:
    """Return the exact task set owned by one contiguous worker group.

    Multi-node evaluation assigns each node a contiguous range of global worker
    indices. Completion on that node must be checked against the union of those
    shards, not against the full task file owned by all nodes.
    """

    if worker_count <= 0:
        raise ValueError(f"worker_count must be positive, got {worker_count}")
    if first_worker_index < 0:
        raise ValueError(
            "first_worker_index must be non-negative, got "
            f"{first_worker_index}"
        )
    last_worker_index = first_worker_index + worker_count
    if last_worker_index > num_workers:
        raise ValueError(
            "worker group exceeds the global worker range: "
            f"[{first_worker_index}, {last_worker_index}) vs {num_workers}"
        )

    tasks: set[tuple[str, int]] = set()
    for worker_index in range(first_worker_index, last_worker_index):
        shard = read_shard(task_file, worker_index, num_workers)
        overlap = tasks.intersection(shard)
        if overlap:
            raise RuntimeError(
                f"Worker shards overlap unexpectedly: {sorted(overlap)[:3]}"
            )
        tasks.update(shard)
    return tasks


def worker_shard_coordinates(
    *,
    local_worker_index: int,
    local_worker_count: int,
    node_rank: int,
    node_count: int,
    node_local_task_file: bool,
) -> tuple[int, int]:
    """Return the worker index/count appropriate for one task-file scope.

    The first pass reads the global task file, so workers use global indices.
    A recovery file contains only one node's missing tasks, so that file must
    be repartitioned over the node's local worker indices.
    """

    if local_worker_count <= 0 or node_count <= 0:
        raise ValueError("Worker and node counts must be positive.")
    if not (0 <= local_worker_index < local_worker_count):
        raise ValueError(
            f"local_worker_index {local_worker_index} out of range "
            f"[0, {local_worker_count})."
        )
    if not (0 <= node_rank < node_count):
        raise ValueError(
            f"node_rank {node_rank} out of range [0, {node_count})."
        )
    if node_local_task_file:
        return local_worker_index, local_worker_count
    return (
        node_rank * local_worker_count + local_worker_index,
        node_count * local_worker_count,
    )


def num_workers_for(num_gpus: int, render_mode: str) -> int:
    """How many persistent compute workers fit on ``num_gpus`` physical GPUs, given the layout.

    ``num_gpus`` is the TOTAL physical GPUs to use. ``split`` pairs each compute GPU with a
    separate render GPU, so it yields ``num_gpus // 2`` workers; ``same_gpu`` yields ``num_gpus``.
    """
    if num_gpus <= 0:
        raise ValueError(f"num_gpus must be positive, got {num_gpus}")
    if render_mode == "same_gpu":
        return num_gpus
    if render_mode == "split":
        if num_gpus < 2:
            raise ValueError(f"render_mode='split' needs >=2 GPUs, got num_gpus={num_gpus}")
        return num_gpus // 2
    raise ValueError(f"Unknown render_mode: {render_mode!r}. Expected 'same_gpu' or 'split'.")


def worker_gpu_env(worker_index: int, num_gpus: int, render_mode: str) -> tuple[str, str, int]:
    """Map a worker to ``(CUDA_VISIBLE_DEVICES, MUJOCO_EGL_DEVICE_ID, compute_gpu_id)``.

    ``num_gpus`` = total physical GPUs to use. The model goes on ``cuda:0`` (first visible) =
    the physical compute GPU; EGL enumerates physical devices, so ``MUJOCO_EGL_DEVICE_ID`` is the
    physical render-GPU id.

    ``split`` (RECOMMENDED, validated): ``num_gpus//2`` workers; worker ``i`` computes on GPU
        ``i`` and renders on a SEPARATE GPU ``i + num_gpus//2``. Render and compute never share.
    ``same_gpu``: ``num_gpus`` workers; worker ``i`` computes AND renders on GPU ``i``.
        DISCOURAGED — MuJoCo EGL render and the 5B CUDA infer contend on the shared GPU: ~3-5x
        slower, and under peak contention the rollout is CORRUPTED (tasks that pass under
        ``split`` fail 0/1). Kept only for experimentation.
    """
    nworkers = num_workers_for(num_gpus, render_mode)
    if not (0 <= worker_index < nworkers):
        raise ValueError(
            f"worker_index {worker_index} out of range [0, {nworkers}) for "
            f"num_gpus={num_gpus} render_mode={render_mode!r}"
        )
    if render_mode == "same_gpu":
        return str(worker_index), str(worker_index), worker_index
    # split: render on a dedicated GPU in the upper half
    render = worker_index + num_gpus // 2
    return f"{worker_index},{render}", str(render), worker_index
