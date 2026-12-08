#!/usr/bin/env bash
# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

set -euo pipefail

NPROC_PER_NODE="${1:?Usage: bash scripts/train.sh <num_gpus_per_node> benchmark=<b> [space=<s>] [space2=<s2> coupling=<c>] [overrides...]}"
shift

EXTRA_ARGS=("$@")
NUM_MACHINES="${NNODES:-1}"
MACHINE_RANK="${NODE_RANK:-0}"
MAIN_PROCESS_IP="${MASTER_ADDR:-127.0.0.1}"
MAIN_PROCESS_PORT="${MASTER_PORT:-29500}"

is_integer() {
  [[ "${1}" =~ ^[0-9]+$ ]]
}

RDZV_ARGS=()
if [[ -n "${VR4WAM_RDZV_TIMEOUT_SECONDS:-}" ]]; then
  if ! is_integer "${VR4WAM_RDZV_TIMEOUT_SECONDS}" || ((VR4WAM_RDZV_TIMEOUT_SECONDS <= 0)); then
    echo "Error: VR4WAM_RDZV_TIMEOUT_SECONDS (${VR4WAM_RDZV_TIMEOUT_SECONDS}) must be a positive integer." >&2
    exit 1
  fi
  RDZV_ARGS=(--rdzv_conf "timeout=${VR4WAM_RDZV_TIMEOUT_SECONDS}")
fi

if ! is_integer "${NUM_MACHINES}" || ! is_integer "${MACHINE_RANK}"; then
  echo "Error: NUM_MACHINES (${NUM_MACHINES}) and MACHINE_RANK (${MACHINE_RANK}) must be integers." >&2
  exit 1
fi

# Run name from the composition choices, e.g. robotwin_vjepa21_wan_vae_feature_forcing.
BENCHMARK="" SPACE="wan_vae" SPACE2="" COUPLING=""
for arg in "${EXTRA_ARGS[@]}"; do
  case "${arg}" in
    benchmark=*) BENCHMARK="${arg#benchmark=}" ;;
    space=*) SPACE="${arg#space=}" ;;
    space2=*) SPACE2="${arg#space2=}" ;;
    coupling=*) COUPLING="${arg#coupling=}" ;;
  esac
done
if [[ -z "${BENCHMARK}" ]]; then
  echo "Error: pass benchmark=<name> (configs/benchmark/)." >&2
  exit 1
fi
TASK_BASENAME="${BENCHMARK}_${SPACE}"
if [[ -n "${SPACE2}" && "${SPACE2}" != "none" ]]; then
  TASK_BASENAME="${TASK_BASENAME}_${SPACE2}_${COUPLING:-none}"
fi

if [[ -z "${RUN_ID:-}" ]]; then
  if (( NUM_MACHINES <= 1 )); then
    RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
  else
    RUN_ID_SYNC_TIMEOUT="${RUN_ID_SYNC_TIMEOUT:-180}"
    RUN_ID_SYNC_PORT="${RUN_ID_SYNC_PORT:-$((MAIN_PROCESS_PORT + 11))}"

    export RUN_ID_SYNC_HOST="${MAIN_PROCESS_IP}"
    export RUN_ID_SYNC_PORT
    export RUN_ID_SYNC_TIMEOUT
    export RUN_ID_SYNC_MACHINE_RANK="${MACHINE_RANK}"
    export RUN_ID_SYNC_NUM_MACHINES="${NUM_MACHINES}"
    export RUN_ID_SYNC_TASK_BASENAME="${TASK_BASENAME}"

    RUN_ID="$(
      python - <<'PY'
import datetime
import os
from datetime import timedelta

import torch.distributed as dist

host = os.environ["RUN_ID_SYNC_HOST"]
port = int(os.environ["RUN_ID_SYNC_PORT"])
timeout_s = int(os.environ["RUN_ID_SYNC_TIMEOUT"])
machine_rank = int(os.environ["RUN_ID_SYNC_MACHINE_RANK"])
num_machines = int(os.environ["RUN_ID_SYNC_NUM_MACHINES"])
task_basename = os.environ.get("RUN_ID_SYNC_TASK_BASENAME", "train")

store = dist.TCPStore(
    host_name=host,
    port=port,
    world_size=num_machines,
    is_master=(machine_rank == 0),
    timeout=timedelta(seconds=timeout_s),
)
key = f"run_id::{task_basename}"
if machine_rank == 0:
    run_id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    store.set(key, run_id)
run_id = store.get(key).decode("utf-8")
print(run_id)
PY
    )"

    echo "[run_id_sync] mode=tcpstore host=${RUN_ID_SYNC_HOST} port=${RUN_ID_SYNC_PORT} timeout_s=${RUN_ID_SYNC_TIMEOUT} run_id=${RUN_ID}"
  fi
fi

# accelerate's --num_processes is the GLOBAL total (≠ torchrun's per-node), so multiply.
# Without --num_machines/--machine_rank/--main_process_ip/--main_process_port the config's
# num_machines:1 wins and every node runs a standalone group (N independent jobs, N wandb runs).
# These args alone are NOT enough either: the accelerate config must also set
# deepspeed_multinode_launcher: standard (see accelerate_zero1_ds.yaml), otherwise accelerate
# defaults to pdsh -> `deepspeed --hostfile None` -> silent fallback to local-only groups.
TOTAL_PROCESSES=$((NPROC_PER_NODE * NUM_MACHINES))

echo "[launch] nproc_per_node=${NPROC_PER_NODE} num_machines=${NUM_MACHINES} machine_rank=${MACHINE_RANK} total_processes=${TOTAL_PROCESSES} main_ip=${MAIN_PROCESS_IP} main_port=${MAIN_PROCESS_PORT} run_id=${RUN_ID}"

ACCELERATE_ARGS=(
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml
)
if ((${#RDZV_ARGS[@]} > 0)); then
  ACCELERATE_ARGS+=("${RDZV_ARGS[@]}")
fi
ACCELERATE_ARGS+=(
  --num_processes "${TOTAL_PROCESSES}"
  --num_machines "${NUM_MACHINES}"
  --machine_rank "${MACHINE_RANK}"
  --main_process_ip "${MAIN_PROCESS_IP}"
  --main_process_port "${MAIN_PROCESS_PORT}"
  scripts/train.py
  "output_dir=./runs/${TASK_BASENAME}/${RUN_ID}"
  "wandb.name=${TASK_BASENAME}"
)
if ((${#EXTRA_ARGS[@]} > 0)); then
  ACCELERATE_ARGS+=("${EXTRA_ARGS[@]}")
fi

accelerate launch "${ACCELERATE_ARGS[@]}"
