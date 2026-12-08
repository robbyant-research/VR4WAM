# RoboTwin 2.0

Closed-loop evaluation in RoboTwin 2.0 (SAPIEN) with the clean-to-randomized protocol: `benchmark=robotwin` trains on
clean demonstrations of 50 tasks, and every task is evaluated on clean and on randomized scenes. `robotwin_finetune`
fine-tunes a pretrained model on the same data and is evaluated the same way.

## Protocol

- Tasks: the 50 tasks of RoboTwin's `task_config/_eval_step_limit.yml`, which also sets each task's step limit.
- Two phases per task: `clean` (RoboTwin task config `demo_clean`) and `random` (`demo_randomized`).
- 100 episodes per task and phase (`EVALUATION.eval_num_episodes`). RoboTwin tries candidate seeds upward from
  100000 × (1 + `seed`) and keeps the first 100 that its expert check accepts. `seed` is 42 (`configs/train.yaml`), so
  the candidates start at 4,300,000.
- Instructions: the `unseen` set (`EVALUATION.instruction_type`; the other set is `seen`).
- Inputs: the head camera (resized to 256×320) above the two wrist cameras (128×160 each), and both arms' end-effector
  poses and grippers. Outputs: end-effector targets for both arms.
- The policy predicts 32 steps and executes 24 before the next query (`EVALUATION.replan_steps`). Sampling takes 10
  steps.
- Metric: success rate per task and phase. The overall number is the mean over tasks, for clean and randomized
  separately.

## Install the simulator

1. Clone RoboTwin 2.0 into `third_party/RoboTwin` (the default `EVALUATION.robotwin_root`) at the commit the harness
   was tested with, and apply our change to its evaluation script:

   ```bash
   git clone https://github.com/RoboTwin-Platform/RoboTwin.git third_party/RoboTwin
   cd third_party/RoboTwin && git checkout bf44be51 \
     && git apply ../../benchmarks/robotwin/patches/robotwin_eval_policy.patch && cd ../..
   ```

   The patch lets `script/eval_policy.py` take the episode count and output directory, skip seeds whose scene fails
   to set up, and write `_result_clean.txt` / `_result_random.txt`. It also renders the head and wrist cameras at
   640×480 (`Large_D435` in `task_config/demo_clean.yml` and `demo_randomized.yml`, the field of view of the default
   `D435`), the resolution of the training demonstrations. The manager reads the task list and step limits from
   `task_config/_eval_step_limit.yml` of this checkout. Download RoboTwin's assets as its README describes.
2. Install RoboTwin's simulator packages into the training environment, constrained by the training pins. Never
   install RoboTwin's `script/requirements.txt` or run its `script/_install.sh`: they pin torch 2.4.1 and other
   versions that replace the training stack. pytorch3d is not needed.

   ```bash
   pip install -r benchmarks/robotwin/eval_requirements.txt -c benchmarks/robotwin/eval_constraints.txt \
     --extra-index-url https://download.pytorch.org/whl/cu128
   ```
3. Install cuRobo v0.7.8. RoboTwin builds a cuRobo planner for each arm at every reset, and later cuRobo versions
   moved the modules it imports. cuRobo compiles CUDA kernels, so it needs the CUDA toolkit (`nvcc`) that matches
   your PyTorch build.

   ```bash
   git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git third_party/RoboTwin/envs/curobo
   pip install -e third_party/RoboTwin/envs/curobo --no-build-isolation -c benchmarks/robotwin/eval_constraints.txt
   ```
4. Apply the two fixes of RoboTwin's `script/_install.sh` to the installed packages:

   ```bash
   SAPIEN=$(python -c "import sapien, os; print(os.path.dirname(sapien.__file__))")
   MPLIB=$(python -c "import mplib, os; print(os.path.dirname(mplib.__file__))")
   sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $SAPIEN/wrapper/urdf_loader.py
   sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $MPLIB/planner.py
   ```

The planner moves the arms to the policy's end-effector targets and decides which seeds pass the expert check, so
keep the planner version and these fixes the same for runs you compare.

The first evaluation links `third_party/RoboTwin/policy/vr4wam_policy` to `benchmarks/robotwin/vr4wam_policy`.

## Data for training

Training uses the 50 clean demonstrations of each of the 50 tasks, one LeRobot dataset per task (the
`lerobot_robotwin_eef_clean_50` folder of the Hugging Face dataset
[robbyant/robotwin-clean-and-aug-lerobot](https://huggingface.co/datasets/robbyant/robotwin-clean-and-aug-lerobot),
37 GB):

- directory `<task>-demo_clean_collect_200-50` (one task: `<task>-piper_clean_50-50`), 50 episodes at 50 fps;
- `action` and `observation.state`: 16-D end-effector state (per arm: position, quaternion in `wxyz` order, gripper),
  with `action[t] = observation.state[t+1]`;
- videos `observation.images.{cam_high,cam_left_wrist,cam_right_wrist}` at 480×640.

```bash
huggingface-cli download robbyant/robotwin-clean-and-aug-lerobot --repo-type dataset \
  --revision 595d4acc7e026aa57afba218f4170c6d79e39103 --include 'lerobot_robotwin_eef_clean_50/*' \
  --local-dir data/robotwin/source
python scripts/data/prepare_robotwin_c2r.py \
  --clean-root data/robotwin/source/lerobot_robotwin_eef_clean_50 \
  --source-reference robbyant/robotwin-clean-and-aug-lerobot@595d4ac \
  --quaternion-order wxyz --camera-type Large_D435 \
  --task-list third_party/RoboTwin/task_config/_eval_step_limit.yml \
  --output-dir data/robotwin/clean50 --fit-stats
python scripts/data/fit_robotwin_relative_stats.py   # only for benchmark=robotwin_finetune
python scripts/precompute_text_embeds.py benchmark=robotwin
```

- `prepare_robotwin_c2r.py` checks every episode (finite labels, action equal to the next state, unit quaternions) and
  writes `clean_manifest.json` and `audit.json` to `data/robotwin/clean50/`, the directory the config reads
  (`data.train.clean_manifest`). With `--fit-stats` it also fits the normalization of `benchmark=robotwin`
  (`dataset_stats.json` and its contract file `dataset_stats.json.c2r.json`). `--quaternion-order` and
  `--camera-type` record facts of the export; the loader refuses an order other than the config's `wxyz`.
- `fit_robotwin_relative_stats.py` fits the normalization of `benchmark=robotwin_finetune` (relative end-effector
  actions) into `data/robotwin/clean50-relative/`.
- A few videos of this export fail to decode; the loader then draws another sample (`strict_loading: false`).
- Encoder spaces read the interface fitted on AgiBot from `data/agibot/<space>/` (`benchmark.interface_dir`);
  `robotwin_finetune` reads the pretrained model's interface from `data/pretrain/<space>/`.

## Evaluate

Run with single-threaded workers; the evaluation processes inherit these variables:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python benchmarks/robotwin/run_robotwin_manager.py benchmark=robotwin space=vjepa21 \
  ckpt=runs/robotwin_vjepa21/<time>/checkpoints/weights/step_030000.pt MULTIRUN.num_gpus=8
```

Pass the same model overrides as in training (`benchmark`, `space`, `space2`, `coupling`, ...); `finetune_checkpoint`
is not needed. The manager runs every (task, phase) pair as one RoboTwin process and keeps `max_tasks_per_gpu` of them
on each GPU.

| Override | Default | Meaning |
|---|---|---|
| `MULTIRUN.num_gpus` | `8` | use GPUs 0 to N-1 |
| `MULTIRUN.max_tasks_per_gpu` | `2` | evaluation processes per GPU |
| `EVALUATION.dataset_stats_path` | next to the checkpoint | found in a parent directory of `ckpt` when left out |
| `EVALUATION.task_name` | all 50 tasks | evaluate one task |
| `EVALUATION.task_num_shards`, `EVALUATION.task_shard_index` | `1`, `0` | split whole tasks over machines, balanced by step limit |
| `EVALUATION.instruction_type` | `unseen` | or `seen` |
| `EVALUATION.image_preprocess_mode` | `train_equivalent` | repeats the two resize stages of training; `legacy_direct` resizes each camera image directly |
| `EVALUATION.skip_get_obs_within_replan` | `true` | skip observations between queries, where the policy reads none |
| `+EVALUATION.chunk_minutes=N` | off | chunk mode, below |

A failed process stops the whole run. In chunk mode, one persistent worker per process slot runs seed ranges
("chunks") of all units and appends one record per candidate seed; a chunk whose worker dies resumes from its records
on a fresh worker. A unit's result is still its first 100 accepted seeds. Restart a stopped chunk-mode run with
`+EVALUATION.resume_from=<earlier result directory>` (several joined by `+`).
`+EVALUATION.units=<task>/clean+<task>/random` runs selected units only.

## Results

Results go to `evaluate_results/robotwin/<tag>/<run>/` in the repository. `<tag>` is `<run name>_<time>` for a
checkpoint under `runs/` (otherwise the checkpoint file name); `<run>` is the last part of `EVALUATION.output_dir`, a
time stamp by default. The directory holds:

- `summary.csv`, `summary.json`: success rate (a fraction) per task for clean and randomized, and the mean over tasks
  (`__overall__`);
- `failed_tasks.txt`, `manager.log` and one log per process;
- `<task>/demo_clean/_result_clean.txt` and `<task>/demo_randomized/_result_random.txt`, next to RoboTwin's other
  outputs for that unit; in chunk mode also `episodes.json` with the seeds each unit used.

```bash
python benchmarks/robotwin/summarize_results.py --run evaluate_results/robotwin/<tag>/<run> --expected-tasks 50 \
  --require-complete
```

For a sharded run, name each shard `shard<k>` (`EVALUATION.output_dir=<any path>/shard<k>`) and pass the parent:
`--run evaluate_results/robotwin/<tag> --expected-shards <N>`. `--collect <dir>` compares several runs (one per
subdirectory; `--baseline <name>` adds differences). `--metric clean|random|mean` sets the column used for sorting and
for `--collect` tables.

## Notes for reproducing numbers

- Evaluate the last checkpoint: `step_030000.pt` for `robotwin` and `robotwin_finetune`.
- Use single-threaded workers (the exports above). The harness does not set thread limits itself.
- The cuRobo version, the two package fixes above and any change to RoboTwin's assets or task configs change which
  seeds pass the expert check, and therefore the episodes. Keep them fixed across compared runs.
- RoboTwin draws each episode's instruction text with unseeded randomness, so the texts differ between runs.
- Report clean and randomized success separately, as the summary does.
