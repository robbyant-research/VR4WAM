# LIBERO, LIBERO-Plus and LIBERO-PRO

Closed-loop evaluation in the LIBERO simulator (robosuite on MuJoCo). One harness serves three benchmarks. They differ
in the installed `libero` package and in the list of tasks.

| Benchmark | Config | Tasks | Rollouts per task | Extra summary |
|---|---|---|---|---|
| LIBERO | `sim_libero` (default) | 4 suites × 10 tasks: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` | 50 | — |
| LIBERO-Plus | `--config-name sim_libero_plus` | the same 4 suites as 10,030 perturbed tasks (7 categories × difficulty 1–5) | 1 | per category and category × difficulty |
| LIBERO-PRO | `sim_libero` with the PRO suites | 16 suites `<suite>_{object,swap,lan,task}` × 10 tasks | 50 | per perturbation and perturbation × suite |

## Protocol

- A rollout starts from LIBERO's fixed initial state for that trial and waits 30 no-op steps.
- The agent-view and wrist cameras are rendered at 256×256, rotated by 180° as in the training data, and resized to
  the model input. The proprio is the end-effector position, its axis-angle rotation and the two gripper joints.
- The policy predicts 32 actions per query and executes 10 before it replans (`EVALUATION.replan_steps`). The gripper
  command is binarized. Sampling takes 10 steps.
- A rollout succeeds when the task is done within 400 steps (`libero_spatial`, `libero_object`, `libero_goal`) or 700
  steps (`libero_10`). LIBERO-PRO suites keep the budget of their base suite.
- `seed=42` (`configs/train.yaml`) seeds the environments and the sampling noise.
- LIBERO-PRO: the `lan` (paraphrased instruction) and `task` (new task) suites give the policy the instruction of the
  bddl file; `object` and `swap` keep LIBERO's task text. The fork's `env` suites have no released files.
- LIBERO-Plus instructions (`EVALUATION.instruction_mode`): the released evaluator takes the instruction of a
  perturbed task from its file name, which appends the parameters of the perturbation to 8,493 of the 10,030
  instructions, for example `... and place it on the plate light 1`. Only the 1,537 tasks of the language category
  carry an intended paraphrase. `released` (default) keeps the evaluator's text. `corrected` gives each of the 8,493
  tasks the training instruction of its base task and leaves the language tasks unchanged. The paper reports
  LIBERO-Plus with `corrected`.

## Install the simulator

LIBERO, LIBERO-Plus and LIBERO-PRO all provide a package named `libero`, so use one environment (or image) per
benchmark. Never install their `requirements.txt`: it replaces the training pins. Install
`benchmarks/libero/eval_requirements.txt` under `benchmarks/libero/eval_constraints.txt` instead.

With Docker (the LIBERO image adds the simulator and OSMesa to the training image):

```bash
docker build -f docker/Dockerfile -t vr4wam:train .
docker build -f docker/Dockerfile.libero -t vr4wam:libero .
docker build -f docker/Dockerfile.libero --build-arg LIBERO_REPO=https://github.com/sylvestf/LIBERO-plus -t vr4wam:libero-plus .
```

Without Docker, in a copy of the training environment (Ubuntu packages: `libosmesa6-dev libgl1-mesa-dev libglfw3`,
plus `imagemagick libmagickwand-dev` for LIBERO-Plus):

```bash
pip install -r benchmarks/libero/eval_requirements.txt -c benchmarks/libero/eval_constraints.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/Lifelong-Robot-Learning/LIBERO
export PYTHONPATH=$PWD/LIBERO:$PYTHONPATH MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
echo N | python -c "import libero.libero"   # writes ~/.libero/config.yaml with the paths of this checkout
```

- Put the checkout on `PYTHONPATH` instead of installing it: the repository has no top-level `libero/__init__.py`,
  so `pip install -e LIBERO` installs no importable package.
- On its first import LIBERO asks one question and writes `~/.libero/config.yaml`. The last line above answers it, so
  that evaluation workers never wait for input. The file holds the paths of one checkout: when you switch to
  another of the three benchmarks, delete it or point `LIBERO_CONFIG_PATH` to another directory.
- `mujoco==3.3.2` is the version the released LIBERO data was recorded with. `gym==0.25.2` has the reset/step
  interface LIBERO's environments use.
- The three benchmarks read their initial states with a `torch.load` call that PyTorch 2.6 and later refuses. The
  harness loads them itself, so the checkouts need no patch.
- LIBERO-Plus: clone `https://github.com/sylvestf/LIBERO-plus` instead, and unzip its `assets.zip` (about 6.4 GB) to
  `<checkout>/libero/libero/assets`. `Wand` and `scikit-image` serve its sensor-noise perturbations.
- LIBERO-PRO: clone `https://github.com/Zxy-MLlab/LIBERO-PRO` at commit `eafdb809426b13153aa1e4c42d6601844217dfec`.
  Its bddl and init files come from the Hugging Face dataset `zhouxueyang/LIBERO-Pro` (revision
  `c86fc3b8293185a6f373677018ff3e37f8391602`). Place them as the fork's README describes, then check them with
  `python benchmarks/libero/libero_pro.py check-assets <suite> ...`.

## Data for training

- Download the LeRobot-format LIBERO release used by Fast-WAM, the Hugging Face dataset
  [`yuanty/LIBERO-fastwam`](https://huggingface.co/datasets/yuanty/LIBERO-fastwam), and extract its archives into
  `data/libero_mujoco3.3.2/`. The configs read `libero_{spatial,object,goal,10}_no_noops_lerobot/` there.
- Encode the instructions once: `python scripts/precompute_text_embeds.py benchmark=libero`. This writes
  `data/text_embeds_cache/libero/`, which `libero_finetune` also reads.
- `benchmark=libero` reads fixed normalization statistics from `data/libero/dataset_stats.json`. Create them with one
  run started with `data.train.pretrained_norm_stats=null`, then copy that run's `dataset_stats.json` there.
  `benchmark=libero_finetune` fits its own statistics in every run.
- Encoder spaces read their interface from `data/libero/<space>/` (`benchmark.interface_dir`). Fit it as in the main
  README, with `benchmark=libero`. `libero_finetune` reads the interface of the pretrained model from `data/pretrain/`
  and needs `finetune_checkpoint=<pretrained checkpoint>` for training.

## Evaluate

Run from the repository root, in the environment of the benchmark:

```bash
RUN=runs/libero_vjepa21/<time>
# LIBERO
python benchmarks/libero/run_libero_manager.py benchmark=libero space=vjepa21 \
  ckpt=$RUN/checkpoints/weights/step_043400.pt EVALUATION.dataset_stats_path=$RUN/dataset_stats.json MULTIRUN.num_gpus=8
# LIBERO-Plus: the same overrides with another config, and the instructions of the paper
python benchmarks/libero/run_libero_manager.py --config-name sim_libero_plus benchmark=libero space=vjepa21 \
  ckpt=$RUN/checkpoints/weights/step_043400.pt EVALUATION.dataset_stats_path=$RUN/dataset_stats.json MULTIRUN.num_gpus=8 \
  EVALUATION.instruction_mode=corrected
# LIBERO-PRO: the 16 released suites
SUITES=$(python -c "from benchmarks.libero import libero_pro; print(','.join(libero_pro.suite_names()))")
python benchmarks/libero/run_libero_manager.py benchmark=libero space=vjepa21 \
  ckpt=$RUN/checkpoints/weights/step_043400.pt EVALUATION.dataset_stats_path=$RUN/dataset_stats.json MULTIRUN.num_gpus=8 \
  "MULTIRUN.task_suite_names=[$SUITES]" EVALUATION.output_dir=./evaluate_results/libero_pro/vjepa21
```

Pass the same model overrides as in training (`benchmark`, `space`, `space2`, `coupling`, `space.interface`, ...).
Evaluation rebuilds the model, so it needs the same frozen encoder weights and interface files; it does not need
`finetune_checkpoint`. `EVALUATION.dataset_stats_path` may be left out when `dataset_stats.json` lies in a parent
directory of the checkpoint, as in a run directory. Workers load the Wan2.2 VAE and text encoder from
`$DIFFSYNTH_MODEL_BASE_PATH`; download them once before starting many workers.

| Override | Default | Meaning |
|---|---|---|
| `MULTIRUN.num_gpus` | `8` | use GPUs 0 to N-1 |
| `MULTIRUN.workers_per_gpu` | `2` | model copies per GPU; each runs an interleaved share of the task list |
| `MULTIRUN.cpu_policy` | `balanced` | one BLAS/OpenMP/torch thread per worker and a share of the OSMesa threads; `legacy` leaves BLAS/OpenMP threads unset |
| `MULTIRUN.task_suite_names` | the 4 suites | suites to evaluate |
| `EVALUATION.render_backend` | `osmesa` | `egl` renders on the GPU; with `sim_libero` write `+EVALUATION.render_backend=egl` |
| `MULTIRUN.render_mode` | `split` | EGL only: `split` pairs each compute GPU with a render GPU, `same_gpu` shares one |
| `EVALUATION.instruction_mode` | `released` | LIBERO-Plus: `corrected` removes the perturbation parameters from the instructions (see Protocol) |
| `+MULTIRUN.subsample_every=N` | off | LIBERO-Plus: keep every N-th task of each suite × category × difficulty cell |
| `+MULTIRUN.exclude_categories=[...]` | off | LIBERO-Plus: drop whole categories |
| `MULTIRUN.create_only=true` | `false` | write the task list (`tasks.txt`) and exit |
| `EVALUATION.output_dir` | `./evaluate_results/{libero,libero_plus}/<space>-<coupling>/<time>` | result directory |

With OSMesa every GPU computes, so the manager starts `num_gpus × workers_per_gpu` workers (16 by default). Each
worker holds its own copy of the model and the text encoder: about 25 GB of GPU memory with Wan2.2 VAE as the space
and about 27 GB with V-JEPA 2.1, alone or coupled with Wan2.2 VAE (peaks on an RTX 5880 Ada). The default of two
workers per GPU was set for 141 GB GPUs; on 48 GB GPUs pass `MULTIRUN.workers_per_gpu=1`. Workers
skip tasks that already have a result file, and the manager reruns tasks of a crashed worker (up to two more passes).
To finish an interrupted run, start it again with the same `EVALUATION.output_dir`. On several machines, set `NNODES`
and `NODE_RANK` and share one `EVALUATION.output_dir`; each machine runs its share of the task list. One task, as a
quick check:

```bash
MUJOCO_GL=osmesa python benchmarks/libero/eval_libero_single.py benchmark=libero space=vjepa21 \
  ckpt=$RUN/checkpoints/weights/step_043400.pt EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0 \
  EVALUATION.num_trials=1
```

## Results

Each task writes `<output_dir>/<suite>/gpu<g>_task<id>_results.json`, and rollout videos go to `<suite>/videos/`.
When all tasks are done, the manager runs `summarize_results.py`:

| File | Content |
|---|---|
| `summary.csv`, `summary.json` | success rate per suite and their mean (`Overall`) |
| `task_success_rates.csv` | success rate per task |
| `libero_plus_categories.{csv,json}` | LIBERO-Plus: per category, per category × difficulty, and `total` over all rollouts |
| `libero_pro_breakdown.{csv,json}` | LIBERO-PRO: per perturbation and per perturbation × base suite |

To summarize again: `python benchmarks/libero/summarize_results.py --output_dir <dir>`. For LIBERO-Plus it finds
`task_classification.json` in the installed package; `--task_classification <file>` names it explicitly.

## Notes for reproducing numbers

- Render with OSMesa, the default. It runs on the CPU and gives the same images in every run. EGL images change between
  runs and differ from OSMesa, so never compare numbers across backends. `libero_plus_categories.json` records the
  backend from `MUJOCO_GL` of the summarizing process; export it (the LIBERO image sets `osmesa`).
- Report LIBERO-Plus as the pooled success over all 10,030 rollouts (`total` in `libero_plus_categories.json`). The
  `Overall` of `summary.csv` is the plain mean of the four suite rates. It equals the pooled rate only when the suites
  have equal sizes, as in LIBERO.
- LIBERO-Plus numbers of the two instruction protocols are not comparable, and they never share a result
  directory: the manager refuses to continue a run in a directory that holds results of the other protocol, and
  the summarizer refuses a mix. `libero_plus_categories.json` records the protocol as `instruction_mode`. Before a
  `corrected` run, `python benchmarks/libero/libero_plus_instructions.py check --expect-suffixed 8493
  --expect-language 1537` maps every installed task without a rollout. `corrected` needs
  `EVALUATION.env_num=1`, the default.
- `subsample_every` subsets are for development only. Final numbers use the full task list; `MULTIRUN.create_only=true`
  prints its size.
- Evaluate the last checkpoint of the schedule: `step_043400.pt` for `libero`, `step_021700.pt` for `libero_finetune`.
- The LIBERO-PRO table has no unperturbed column; take it from the LIBERO run of the same checkpoint.
- Cameras are not rendered between replanning steps (`EVALUATION.skip_render_within_replan=true`). The policy inputs
  stay the same, but rollout videos show one frame per query; set it to `false` for full videos.
- `docker/Dockerfile.libero` installs the current default branch of LIBERO or LIBERO-Plus; only LIBERO-PRO has a
  pinned commit here.
