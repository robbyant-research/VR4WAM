# RoboDojo

Closed-loop evaluation on RoboDojo (Isaac Sim) through RoboDojo's own benchmark CLI (`scripts/robodojo.sh`).
XPolicyLab serves the policy from its policy slot named `FastWAM` (`XPolicyLab/policy/FastWAM`), a name fixed by
XPolicyLab; `runtime.py` points that slot at this repository. The models are fine-tuned with
`benchmark=robodojo_finetune`.

## Protocol (`protocol.json`)

- RoboDojo Verified: RoboDojo `87c83151` with its XPolicyLab submodule and the assets at revision `72891601`.
- Dual-arm robot `arx_x5`, dataset `RoboDojo`, three cameras (head and two wrists).
- 42 tasks in five dimensions: generalization (12), precision (8), long-horizon (8), memory (6), open (8). Each
  generalization task also has a `_random` variant, which gives 54 runnable tasks.
- Seeds 0, 1 and 2: 126 task-seed cells. A standalone task runs 50 episodes; a generalization task runs 25 standard
  and 25 `_random` episodes (`--eval-num native`).
- Results are a score and a success rate per dimension and overall.
- Actions are end-effector poses (`evaluation.action_type: ee`).
- VR4WAM policies predict 32 steps and execute 24 per query (`replan_steps` in the deploy file), with 10 sampling steps.

## Install the runtime

`protocol.json` pins the runtime; the manager refuses other commits unless `--allow-unpinned` is given.

| Source | Commit |
|---|---|
| RoboDojo, https://github.com/RoboDojo-Benchmark/RoboDojo.git | `87c83151bcd040c9d22dfeb81873321b60e4f477` |
| XPolicyLab, https://github.com/XPolicyLab/XPolicyLab.git (submodule) | `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e` |
| IsaacLab fork, https://github.com/yuechen0614/IsaacLab.git (submodule) | `afca7b09d60d8beb9c1cb28b43066499940b969b` |
| cuRobo fork, https://github.com/yuechen0614/curobo.git (submodule) | `d17b54ce32cba095c0b000c4c58777075d11de0e` |

The simulator needs Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2 and torch 2.7.0+cu128, on GPUs with RT cores.

```bash
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git <robodojo>
git -C <robodojo> checkout 87c83151bcd040c9d22dfeb81873321b60e4f477
git -C <robodojo> submodule update --init --recursive
python benchmarks/robodojo/runtime.py --robodojo-root <robodojo> --check   # commits and the 54-task inventory
```

Then set up RoboDojo's simulator environment and its `Assets/` as RoboDojo's README describes. The pinned assets are
the `Assets/` folder of the Hugging Face dataset `RoboDojo-Benchmark/RoboDojo` at revision
`7289160159f99f9a65d3dc56921b053e14676326` (15,018 files, about 41 GB). The policy server runs in a second environment
that has this repository's dependencies.

## Data for training

`robodojo_finetune` trains on an end-effector export built from the two official LeRobot releases of
`RoboDojo-Benchmark/RoboDojo` at the revision recorded in the config (`robodojo.revision`; the training data stays at
this revision, only the evaluation assets above are newer):

```bash
huggingface-cli download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --revision 1127bda94f172d757386945af3eb3a6754d1a4e6 \
  --include "data/RoboDojo_lerobot_v21_video/*" "data/RoboDojo_ee_lerobot_v30_video/*" --local-dir <robodojo-data>
python scripts/data/prepare_robodojo_eef16.py --joint-root <robodojo-data>/data/RoboDojo_lerobot_v21_video \
  --ee-root <robodojo-data>/data/RoboDojo_ee_lerobot_v30_video --output data/datasets/robodojo/robodojo_ee_v21_1127bda
python scripts/precompute_text_embeds.py benchmark=robodojo_finetune
```

- The converter keeps the joint release's episodes and links its videos (keep the download in place). It sets
  `observation.state` and `action` to the 16-D end-effector values of the EE release (per arm: position, quaternion
  wxyz, gripper; the action is the next pose), checks every episode, and writes `meta/vr4wam_eef16.json`, which the
  data loader requires.
- The text cache goes to `data/robodojo/text-cache-t5-128/`. Normalization statistics are fitted in every run and
  written to `<run>/dataset_stats.json`.
- Training: `bash scripts/train.sh 8 benchmark=robodojo_finetune space=<s> [space2=<s2> coupling=<c>]
  finetune_checkpoint=<pretrained checkpoint>`: 15,000 steps at global batch 1024, for example `batch_size=8` on 128
  GPUs; on fewer GPUs raise `gradient_accumulation_steps`. Encoder spaces read the pretrained model's interface from
  `data/pretrain/<space>/`.

## Evaluate

```bash
python benchmarks/robodojo/run_robodojo_manager.py --robodojo-root <robodojo> \
  --checkpoint-dir runs/robodojo_finetune_vjepa21_wan_vae_feature_forcing/<time> --checkpoint-label <name> \
  --policy-file model.py=benchmarks/robodojo/xpolicylab_vr4wam/model.py \
  --policy-file deploy.yml=benchmarks/robodojo/xpolicylab_vr4wam/deploy_ee.yml \
  --policy-file deploy.py=benchmarks/robodojo/xpolicylab_vr4wam/deploy.py \
  --deploy-set 'sim_overrides=["benchmark=robodojo_finetune", "space=vjepa21", "space2=wan_vae", "coupling=feature_forcing"]' \
  --gpu-ids 0,1,2,3,4,5,6,7
```

- `sim_overrides` is a JSON list of the model's training overrides (without `finetune_checkpoint`). The deploy policy
  composes `configs/sim_robotwin.yaml` with it.
- `--checkpoint-dir` is a run directory, a released model folder (`model.safetensors` + `dataset_stats.json`), or a
  Hub model name (`hf://Robbyant-Research/VR4WAM/robodojo/<model>`). The manager takes its `dataset_stats.json` and
  `model.safetensors` (or the last `checkpoints/weights/step_*.pt` by name). `--checkpoint-label` (default: the
  directory name) is the name RoboDojo records.
- The three `--policy-file` entries install the XPolicyLab wrapper of this repository (`model.py`), its
  end-effector deploy file, which sets `image_preprocess_mode: train_equivalent`, and the episode loop (`deploy.py`).
- `deploy.py` is XPolicyLab's loop with one change. This XPolicyLab checks every action chunk and takes it for joint
  actions, because RoboDojo's evaluation client does not pass the action type on; an end-effector chunk then fails at
  the first query with `KeyError: Missing action keys`. `deploy.py` gives the check the action type of the run.
- Run with `--dry-run` first. It checks the pins, the task inventory, the policy files and the checkpoint, prints the
  official commands and changes nothing.

Before running, the manager prepares the slot: `XPolicyLab/policy/FastWAM/FastWAM` becomes a symlink to this repository
(the original is kept as `FastWAM.upstream`), the policy files and deploy settings are installed, and a few RoboDojo
launch scripts are patched (each with an `.upstream` backup). Undo all of it with
`python benchmarks/robodojo/runtime.py --robodojo-root <robodojo> --restore`.

| Option | Default | Meaning |
|---|---|---|
| `--seeds` | `0,1,2` | subset of the official seeds |
| `--dimensions`, `--tasks` | all | a subset of dimensions, or exact runnable task names |
| `--shard-count`, `--shard-index` | `1`, `0` | split tasks over machines; a generalization pair stays on one shard |
| `--gpu-ids`, `--workers-per-gpu` | `0`, `1` | policy-server and simulator workers; `--policy-gpu-ids` with `--env-gpu-ids` separates them |
| `--policy-env`, `--eval-env` | `vr4wam`, `RoboDojo` | environment names handed to RoboDojo's CLI for the policy server and the simulator |
| `--no-resume` | off | by default the manager passes `--resume` to RoboDojo's CLI |
| `--no-summarize` | off | skip the final `scripts/robodojo.sh summarize` (use on all shards but the last) |
| `--run-prefix` | `vr4wam-robodojo` | prefix of the run ids |

## Results

For each seed and shard, RoboDojo's CLI writes
`<robodojo>/smoke_results/fastwam/<run-prefix>-seed<s>-shard<ii>of<nn>.json` and `.md`. After the last seed, the manager runs RoboDojo's `scripts/robodojo.sh summarize`. A complete evaluation
covers all 126 cells. As a cheaper check of the deploy path before simulation,
`scripts/benchmark/robodojo_offline_eval.py` replays training episodes through the same policy code (training data,
not a test score).

## Notes for reproducing numbers

- Evaluate the last checkpoint, `step_015000.pt`.
- Numbers of different RoboDojo versions are not comparable. `--protocol f57e163` selects the version before
  RoboDojo Verified (`protocol_f57e163.json`: RoboDojo `f57e163`, XPolicyLab `5d0be149`, assets at `1127bda9`) with
  the same tasks, seeds and episode counts; use it without the `deploy.py` entry, since that XPolicyLab has no action
  check. Each protocol file lists what changed since the version before it (`behavior_changes_vs_*`). RoboDojo's
  first release cannot run end-effector policies.
- The manager hands the checkpoint to XPolicyLab's `FastWAM` policy server through `--ckpt <label>` and the variables
  `FASTWAM_CKPT_ROOT`, `FASTWAM_CHECKPOINT_PATH` and `FASTWAM_DATASET_STATS_PATH`, which that server's
  `setup_eval_policy_server.sh` reads.
- For machines without internet access, `VR4WAM_OV_CONTENT_MIRROR` points Isaac Sim's content downloads at a local
  mirror.
