<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.svg">
    <img src="assets/title-light.svg" alt="VR4WAM" width="50%">
  </picture>
</p>

<p align="center"><strong>Exploring Visual Representations for World–Action Models</strong></p>

<p align="center">
  <a href="https://robbyant-research.github.io/VR4WAM/"><img src="https://img.shields.io/badge/Project%20Page-ROBBYANT--RESEARCH.GITHUB.IO-blue?style=flat&amp;logo=github" alt="Project Page"></a>
  <a href="https://robbyant-research.github.io/VR4WAM/VR4WAM.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat&amp;logo=adobeacrobatreader&amp;logoColor=white" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/arXiv-coming%20soon-red?style=flat&amp;logo=arxiv" alt="Paper on arXiv: coming soon">
  <a href="https://huggingface.co/Robbyant-Research/VR4WAM"><img src="https://img.shields.io/badge/HuggingFace-Models-orange?style=flat&amp;logo=huggingface" alt="Models on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="License: MIT"></a>
</p>

<p align="center">
  <img src="assets/teaser.svg" width="100%" alt="VR4WAM teaser: one world–action architecture is trained on each visual space; which representation to predict, how to couple two spaces, and pretraining at scale">
</p>

## What is VR4WAM

VR4WAM is a study of **which visual space a world–action model should predict, and how to combine two spaces**.
A world–action model predicts how the scene evolves and which actions to take; here one architecture is trained from
scratch while only the visual space changes. The repository consists of:

- **The study:** six visual spaces, each read through a frozen encoder: two reconstruction latents (Wan2.2 VAE,
  FLUX.2 AE) and four representation spaces (DINOv3, SigLIP 2, V-JEPA 2.1, VGGT-Ω); three interfaces that turn
  encoder features into the predicted state (PCA, the raw features, and an S-VAE); and five couplings of two spaces
  (REPA, Feature Forcing, Fusion, Joint Attention and Multi-expert).
- **The codebase:** every combination is one command: pick a benchmark, a space, and optionally a second space and
  a coupling. The benchmarks are AgiBot World, LIBERO / LIBERO-Plus, RoboTwin 2.0, RoboCasa, RoboCasa-GR1 and
  RoboDojo.
- **The pretrained models:** pretraining on large-scale bimanual data, and fine-tuning of the pretrained models on
  the simulation benchmarks and on two real robots.

<p align="center">
  <img src="assets/model.svg" width="100%" alt="The world–action model: a frozen encoder turns the frames into visual states; the world Transformer predicts the future states and, in a second pass, conditions the action expert, which denoises the actions">
</p>

A frozen encoder turns the frames into visual states. The world Transformer learns to predict the future states,
and the action expert, which reads the world Transformer at every layer, denoises the action chunk.

## News

- **[2026-12-08]** 🔥 The VR4WAM code, the pretrained and fine-tuned models and the [technical report](https://robbyant-research.github.io/VR4WAM/VR4WAM.pdf) are released.

## What Can Be Combined

### Visual Spaces

`space=` selects the primary space and `space2=` the second one.

| `space=` | Space | Features | Interfaces (`space.interface=`) |
|---|---|---|---|
| `wan_vae` | Wan2.2 VAE latents | 48 channels | `native` (default), `pca` |
| `flux2_ae` | FLUX.2 AE latents | 128 channels | `native` (default), `pca` |
| `dinov3` | DINOv3 ViT-L/16, blocks 5/11/17/23 | 4096 | `pca` (default), `raw`, `svae` |
| `siglip2` | SigLIP 2 Large/16-256, blocks 5/11/17/23 | 4096 | `pca` (default), `raw`, `svae` |
| `vjepa21` | V-JEPA 2.1 ViT-g/16 at 384 px | 1408 | `pca` (default), `raw`, `svae` |
| `vggt_omega` | VGGT-Ω 1B at 512 px, layer 11 | 2048 | `pca` (default), `raw`, `svae` |

`pca` and `svae` are 32-D interfaces fitted on the benchmark's training data; `raw` keeps all channels (one space
only). For `wan_vae`, `native` means the world Transformer denoises the VAE latents with its own patch embedding
(the original world–action model); for `flux2_ae`, `native` uses the 128-D latents as the state.

### Couplings

<p align="center">
  <img src="assets/couplings.svg" width="100%" alt="The five couplings of a primary space A and a second space B. REPA and Feature Forcing use B as a training target; Fusion, Joint Attention and Multi-expert use B as an input">
</p>

*A* is the primary space (`space=`) and *B* the second space (`space2=`); `coupling=` selects how the model uses *B*.

| `coupling=` | What it does | Defaults |
|---|---|---|
| `none` | one space | — |
| `repa` | the world Transformer denoises `space`; a projector on its layer-29 tokens is aligned to `space2` | weight 8 |
| `feature_forcing` | as REPA, and the stop-gradient prediction of `space2` is fed back through a slot | weight 8, slot LayerNorm |
| `fusion` | both spaces are inputs and targets, merged position by position | weight 1 |
| `joint_attention` | both spaces are inputs and targets, as two streams that attend to each other in the last layers | last 24 of 30 layers |
| `multi_expert` | `space2` gets its own expert that shares attention with the world Transformer | width 1024, learning rate ×2 |

Any two different spaces can be coupled; in a coupling, each space uses a 32-D interface (`pca` or `svae`, or
`native` for Wan2.2 VAE). `space2=vjepa21_self` pairs V-JEPA 2.1 with itself (the paper's same-space control).

### Benchmarks

| `benchmark=` | Data | Schedule in the paper | Evaluation |
|---|---|---|---|
| `agibot` | AgiBot World-Beta, 100-task subset | 40k steps, global batch 128 | ID / OOD action loss and Accuracy@0.1, during training |
| `libero` | LIBERO, four suites | 43.4k steps (20 epochs), global batch 128 | [LIBERO / LIBERO-Plus](benchmarks/libero/README.md) |
| `robotwin` | RoboTwin 2.0, clean demonstrations of 50 tasks | 30k steps, global batch 128 | [clean and randomized scenes](benchmarks/robotwin/README.md) |
| `robocasa` | RoboCasa, 24 kitchen tasks | 30k steps | [RoboCasa](benchmarks/robocasa/README.md) |
| `pretrain` | about 24,000 hours of bimanual data (not released) | 500k steps; global batch 512 to step 270k, then 1024 | — |
| `*_finetune` | `libero`, `robotwin`, `robocasa`, `robocasa_gr1`, `robodojo`, `franka`, `arx5`: fine-tune a pretrained model | 10k–50k steps | per benchmark; [RoboCasa-GR1](benchmarks/robocasa_gr1/README.md), [RoboDojo](benchmarks/robodojo/README.md) |

### Initialization

`init=` is `scratch` (default; both backbones randomly initialized), `wan22` (Wan2.2-TI2V-5B world Transformer and
its interpolated action expert) or `finetune` (selected by the `*_finetune` benchmarks).

## Installation

Python 3.10, PyTorch 2.7.1 with CUDA 12.8. With conda (or any virtual environment):

```bash
conda create -n vr4wam python=3.10 -y && conda activate vr4wam
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
```

`requirements.txt` pins the same packages. `docker/Dockerfile` builds the training environment
(`docker build -f docker/Dockerfile -t vr4wam:train .`); the simulators of each benchmark are installed separately,
as described in [benchmarks/](benchmarks/).

## Assets Preparation

Third-party model weights and datasets are not redistributed. The configs expect weights under `./checkpoints` and
data under `./data`.

### 1. Wan2.2 Backbone

The world Transformer uses the Wan2.2-TI2V-5B architecture; its VAE and umT5 text encoder are downloaded on first
use into `$DIFFSYNTH_MODEL_BASE_PATH` (default `./checkpoints`), from ModelScope by default or from Hugging Face with
`DIFFSYNTH_DOWNLOAD_SOURCE=huggingface`. `init=wan22` additionally needs the interpolated action expert:

```bash
python scripts/preprocess_action_dit_backbone.py --model-config configs/model/wam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
```

### 2. Visual Encoders

Required only for the spaces you train with. Weights are not redistributed; each keeps its own license.

**Supported visual encoders**

<table>
<tr>
<td>Wan2.2 VAE ✅</td>
<td>FLUX.2 AE ✅</td>
<td>DINOv3 ViT-L/16 ✅</td>
</tr>
<tr>
<td>SigLIP 2 Large/16 ✅</td>
<td>V-JEPA 2.1 ViT-g/16 ✅</td>
<td>VGGT-Ω 1B ✅</td>
</tr>
</table>

Place them as follows (the paths are set in `configs/space/`):

| Space | File under `checkpoints/` | License |
|---|---|---|
| Wan2.2 VAE (`pca` interface) | `wan22_vae/Wan2.2_VAE.pth` | Apache-2.0 |
| FLUX.2 AE | `native_tokenizers/flux2_ae/encoder.jit` | see black-forest-labs/FLUX.2-dev (gated) |
| DINOv3 | `dinov3_vitl16_pretrain_lvd1689m.pth` | DINOv3 License |
| SigLIP 2 | `siglip2-large-patch16-256/` | Apache-2.0 |
| V-JEPA 2.1 | `vjepa21_vitg384_target_encoder.pt` | see facebookresearch/vjepa2 |
| VGGT-Ω | `vggt_omega_1b_512.pt` | FAIR Noncommercial Research License |

- **Wan2.2 VAE**: copy `Wan2.2_VAE.pth` of Wan-AI/Wan2.2-TI2V-5B.
- **FLUX.2 AE**: export the encoder from the FLUX.2 source and the FLUX.2-dev weights:

  ```bash
  python scripts/model/export_flux2_encoder.py --source <flux2>/src/flux2/autoencoder.py \
    --weights <FLUX.2-dev>/ae.safetensors --source-revision <commit> \
    --output checkpoints/native_tokenizers/flux2_ae/encoder.jit
  ```
- **DINOv3**: request the ViT-L/16 (LVD-1689M) weights from Meta; `pip install -e . --no-deps` in a clone of
  facebookresearch/dinov3.
- **SigLIP 2**: download the model from Hugging Face:

  ```bash
  huggingface-cli download google/siglip2-large-patch16-256 \
    --local-dir checkpoints/siglip2-large-patch16-256
  ```
- **V-JEPA 2.1**: `bash scripts/model/stage_vjepa21_target_encoder.sh` (downloads the public checkpoint, extracts
  the target encoder).
- **VGGT-Ω**: the VGGT-Omega release; `pip install -e .` in a clone of facebookresearch/vggt-omega.

### 3. Benchmark Data

Datasets are not redistributed. Each benchmark's README gives the download and preparation steps; the configs
expect the results under `./data/`.

**Supported benchmarks**

<table>
<tr>
<td>AgiBot World-Beta ✅</td>
<td>LIBERO ✅</td>
<td>RoboTwin 2.0 ✅</td>
</tr>
<tr>
<td>RoboCasa ✅</td>
<td>RoboCasa-GR1 ✅</td>
<td>RoboDojo ✅</td>
</tr>
</table>

- **AgiBot World-Beta** ([Hugging Face](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta), CC BY-NC-SA 4.0):
  the 100-task split is built by `scripts/data/build_agibot_split.py` and `build_agibot_unseen_split.py`, the
  windows checked by `prepare_agibot_dataset.py`.
- **LIBERO**: the LeRobot-format release used by Fast-WAM ([yuanty/LIBERO-fastwam](https://huggingface.co/datasets/yuanty/LIBERO-fastwam)).
- **RoboTwin 2.0**: the 50 clean demonstrations per task of a public LeRobot export
  ([robbyant/robotwin-clean-and-aug-lerobot](https://huggingface.co/datasets/robbyant/robotwin-clean-and-aug-lerobot)),
  checked by `scripts/data/prepare_robotwin_c2r.py`.
- **RoboCasa**: the Cosmos Policy release, converted by `scripts/data/convert_robocasa_cosmos_to_lerobot.py`.
- **RoboCasa-GR1**: the 24,000 demonstrations of `OpenWAM/RoboCasa_GR1` on Hugging Face, converted by
  `scripts/data/convert_robocasa_gr1_to_lerobot.py`.
- **RoboDojo**: the official LeRobot releases, converted by `scripts/data/prepare_robodojo_eef16.py`.

Text prompts are encoded once with the frozen umT5 (`python scripts/precompute_text_embeds.py benchmark=<b>`;
with several GPUs, `torchrun --nproc_per_node=8 scripts/precompute_text_embeds.py benchmark=<b>`). Action and
proprio statistics are computed on the first run when `data.train.pretrained_norm_stats=null`, and written as
`<run>/dataset_stats.json`; later runs and evaluation read that file.

### 4. Pretrained VR4WAM Checkpoints

The pretrained models (500k steps, `safetensors`, 12 GB each) are on Hugging Face,
[Robbyant-Research/VR4WAM](https://huggingface.co/Robbyant-Research/VR4WAM):

| Hub model | File in repository | Visual space(s) | Overrides |
|---|---|---|---|
| `pretrain/wan_vae` | `pretrain/wan_vae/model.safetensors` | Wan2.2 VAE | `space=wan_vae` |
| `pretrain/vjepa21` | `pretrain/vjepa21/model.safetensors` | V-JEPA 2.1 | `space=vjepa21` |
| `pretrain/vjepa21_wan_vae_ff` | `pretrain/vjepa21_wan_vae_ff/model.safetensors` | V-JEPA 2.1 + Wan2.2 VAE (Feature Forcing) | `space=vjepa21 space2=wan_vae coupling=feature_forcing` |

The two models with V-JEPA 2.1 read its features through the 32-D PCA interface of the pretraining,
`interfaces/vjepa21/pca/encoder.safetensors`. Fine-tuning and Python loading fetch `config.json`, the weights and
`interfaces/` into the Hugging Face cache automatically on first use (set `HF_HUB_OFFLINE=1` to work offline from the
cache).

### 5. Fine-Tuned VR4WAM Checkpoints

The three pretrained models fine-tuned on LIBERO, RoboTwin 2.0, RoboCasa and RoboDojo, with the schedules listed under
[Fine-Tuning a Pretrained Model](#fine-tuning-a-pretrained-model). These are the checkpoints behind the results at
scale of the report (12 GB each), in the same [Hugging Face repository](https://huggingface.co/Robbyant-Research/VR4WAM):

```text
config.json
interfaces/vjepa21/pca/encoder.safetensors
<benchmark>/<model>/model.safetensors
<benchmark>/<model>/dataset_stats.json
```

`<model>` is `wan_vae`, `vjepa21` or `vjepa21_wan_vae_ff`, with the overrides of the table above. Success rates in
percent, as in the report (RoboDojo: overall score):

| `<benchmark>` | `benchmark=` | Last step | Evaluated on | `wan_vae` | `vjepa21` | `vjepa21_wan_vae_ff` |
|---|---|---|---|---|---|---|
| `libero` | `libero_finetune` | 21,700 | LIBERO-Plus | 77.5 | 78.8 | 87.1 |
| | | | LIBERO-PRO | 56.6 | 55.5 | 58.0 |
| `robotwin` | `robotwin_finetune` | 30,000 | RoboTwin 2.0, clean scenes | 85.8 | 89.0 | 89.1 |
| | | | RoboTwin 2.0, randomized scenes | 61.8 | 67.1 | 67.0 |
| `robocasa` | `robocasa_finetune` | 30,000 | RoboCasa | 64.1 | 62.8 | 70.0 |
| `robodojo` | `robodojo_finetune` | 15,000 | RoboDojo | 17.8 | 18.8 | 20.8 |

Load any released model in Python (builds the model from `config.json` and this repository's configs, points the PCA
interface at the downloaded `interfaces/` folder, and loads `model.safetensors`):

```python
from vr4wam import VR4WAM

model = VR4WAM.from_pretrained("Robbyant-Research/VR4WAM", "libero/vjepa21_wan_vae_ff")
```

Or pass `hf://Robbyant-Research/VR4WAM/<benchmark>/<model>` directly to the evaluation entry points (`ckpt=`,
`--checkpoint`, `--checkpoint-dir`). For example, LIBERO-Plus with the coupled model:

```bash
python benchmarks/libero/run_libero_manager.py --config-name sim_libero_plus benchmark=libero_finetune \
  space=vjepa21 space2=wan_vae coupling=feature_forcing \
  ckpt=hf://Robbyant-Research/VR4WAM/libero/vjepa21_wan_vae_ff \
  MULTIRUN.num_gpus=8 EVALUATION.instruction_mode=corrected
```

The protocol behind each number and the command of each benchmark are in its guide ([Usage Guidance](#usage-guidance)).

## Quick Start

Quick Start is a minimal end-to-end example: prepare the assets, train a world–action model on one visual space,
and evaluate it in closed loop.

| Component | Selection | Configuration |
|---|---|---|
| Benchmark | LIBERO | [`configs/benchmark/libero.yaml`](configs/benchmark/libero.yaml) |
| Visual space | Wan2.2 VAE, native latents | [`configs/space/wan_vae.yaml`](configs/space/wan_vae.yaml) |
| Coupling | none (one space) | [`configs/coupling/none.yaml`](configs/coupling/none.yaml) |
| Initialization | from scratch | [`configs/init/scratch.yaml`](configs/init/scratch.yaml) |

> **Resource recommendation:** The default per-GPU batch sizes were set for 141 GB GPUs (H20-3e, H200). On 48 GB
> GPUs, train on at least four GPUs with `batch_size=1 model.mot_checkpoint_mixed_attn=true` and
> `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and raise `gradient_accumulation_steps` to keep the global batch.

### From-Scratch Training

1. Download the LeRobot-format LIBERO release
   ([yuanty/LIBERO-fastwam](https://huggingface.co/datasets/yuanty/LIBERO-fastwam)) and extract its archives into
   `data/libero_mujoco3.3.2/`.

2. Encode the instructions once:

   ```bash
   python scripts/precompute_text_embeds.py benchmark=libero
   ```

3. Train. The first run computes the action and proprio statistics:

   ```bash
   bash scripts/train.sh 8 benchmark=libero space=wan_vae data.train.pretrained_norm_stats=null
   ```

   The run is written to `runs/libero_wan_vae/<time>/`. Copy its `dataset_stats.json` to
   `data/libero/dataset_stats.json`; later runs of `benchmark=libero` read it from there. Add `max_steps=1000`
   for a short check of the setup.

4. Install the simulator as in the [LIBERO guide](benchmarks/libero/README.md) and evaluate with the same overrides:

   ```bash
   python benchmarks/libero/run_libero_manager.py benchmark=libero space=wan_vae \
     ckpt=<run>/checkpoints/weights/step_043400.pt \
     EVALUATION.dataset_stats_path=<run>/dataset_stats.json MULTIRUN.num_gpus=8
   ```

### Other Spaces and Couplings

```bash
# one space: the world Transformer predicts V-JEPA 2.1 (PCA32) states on RoboTwin
bash scripts/train.sh 8 benchmark=robotwin space=vjepa21

# two spaces: V-JEPA 2.1 coupled to Wan2.2 VAE latents by Feature Forcing
bash scripts/train.sh 8 benchmark=robotwin space=vjepa21 space2=wan_vae coupling=feature_forcing

# other interfaces, other initializations, any hyperparameter
bash scripts/train.sh 8 benchmark=agibot space=dinov3 space.interface=svae
bash scripts/train.sh 8 benchmark=libero space=wan_vae init=wan22 max_steps=1000
```

An encoder space needs its weights ([Visual Encoders](#2-visual-encoders)) and its interface fitted on the
benchmark ([Interfaces](#interfaces)) before the first run.

### Fine-Tuning a Pretrained Model

1. Get a pretrained checkpoint ([Pretrained VR4WAM Checkpoints](#4-pretrained-vr4wam-checkpoints)) and the data of
   the benchmark.

2. Pass the overrides of the model and its Hub name (or a local `.safetensors` / `.pt` file):

   ```bash
   bash scripts/train.sh 8 benchmark=robotwin_finetune space=vjepa21 space2=wan_vae coupling=feature_forcing \
     finetune_checkpoint=hf://Robbyant-Research/VR4WAM/pretrain/vjepa21_wan_vae_ff
   ```

The fine-tuning schedules of the paper. The configs fix the steps; choose `batch_size`, `gradient_accumulation_steps`
and the number of GPUs so that their product is the global batch:

| `benchmark=` | Steps | Global batch | Actions | Color jitter |
|---|---|---|---|---|
| `libero_finetune` | 21,700 | 128 | end-effector deltas of LIBERO | yes |
| `robotwin_finetune` | 30,000 | 256 | end-effector poses relative to the chunk start, as in pretraining | yes |
| `robocasa_finetune` | 30,000 | 128 | end-effector deltas, as LIBERO | yes |
| `robocasa_gr1_finetune` | 50,000 | 256 | 29 joints; arms and waist relative to the chunk start | yes |
| `robodojo_finetune` | 15,000 | 1024 | end-effector poses relative to the chunk start | yes |
| `franka_finetune` | 10,000 | 128 | end-effector poses relative to the chunk start | no |
| `arx5_finetune` | 24,000 | 128 | 14 joints; arm joints relative to the chunk start, grippers absolute | no |

Fine-tuning starts every weight from the pretrained model except the proprio projection, whose input differs between
robots. RoboCasa-GR1 has 29 action dimensions instead of 26, so the action expert's input and output projections
start fresh as well.

`franka_finetune` and `arx5_finetune` train on our own recordings of two real dual-arm robots, which are not
released. `scripts/data/prepare_franka_eef16.py` and `scripts/data/prepare_arx5_joint14.py` describe the LeRobot
exports they read and write the datasets the configs expect. `scripts/benchmark/franka_offline_eval.py` and
`arx5_offline_eval.py` replay recorded episodes through a fine-tuned model and compare its action chunks with the
recorded ones. For continuous real-time execution without pauses between chunks, `scripts/deploy/rtc_policy_runner.py`
and `src/vr4wam/research/rtc_inference.py` implement training-free Real-Time Chunking (asynchronous double-buffered
replanning with pseudoinverse flow-matching guidance and coordinate-frame re-anchoring).

## Usage Guidance

VR4WAM is configured through composable Hydra groups: `benchmark`, `space`, `space2`, `coupling` and `init`. The
guides below are the entry points for using and extending the repository:

| Guide | Use it when you want to… |
|---|---|
| [Training](#training) | launch on several nodes, choose what a checkpoint stores, or pretrain |
| [Interfaces](#interfaces) | fit the PCA, S-VAE or raw interface of an encoder space |
| [Evaluation](#evaluation) | evaluate a checkpoint in closed loop |
| [LIBERO, LIBERO-Plus, LIBERO-PRO](benchmarks/libero/README.md) | install the simulator and evaluate on the three LIBERO benchmarks |
| [RoboTwin 2.0](benchmarks/robotwin/README.md) | evaluate in clean and randomized scenes |
| [RoboCasa](benchmarks/robocasa/README.md) | convert the data and evaluate on the 24 kitchen tasks |
| [RoboCasa-GR1](benchmarks/robocasa_gr1/README.md) | fine-tune and evaluate a humanoid with 29 joints |
| [RoboDojo](benchmarks/robodojo/README.md) | fine-tune and evaluate through RoboDojo's benchmark CLI |
| [Adding a space or a coupling](#adding-a-space-or-a-coupling) | plug in a new encoder or coupling |
| [Repository layout](#repository-layout) | find where a config, model or script lives |

### Training

`scripts/train.sh <gpus per node>` launches `scripts/train.py` with Accelerate and DeepSpeed ZeRO-1; for several
nodes set `NNODES`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT`. Runs are written to
`runs/<benchmark>_<space>[_<space2>_<coupling>]/<time>/`. Global batch = `batch_size` × gradient accumulation × GPUs.

Multi-expert adds a third expert (about 7B trainable parameters instead of 6B) and does not fit on four 48 GB GPUs.
A full training state (`checkpoint.save_optimizer_state=true`, the default) takes about 160 GB on disk;
`checkpoint.save_optimizer_state=false` saves the weights only (12 GB).

`benchmark=pretrain` trains on our bimanual data (not released; the dataset class reads LeRobot datasets through a
window index built by `scripts/data/build_pretrain_index.py`).

### Interfaces

A `pca`, `svae` or `raw` space needs its interface fitted on the benchmark first (the paper fits AgiBot interfaces
once and reuses them on RoboTwin and RoboCasa, see `benchmark.interface_dir`):

```bash
# PCA32, streamed over the training windows; writes the file the config reads
torchrun --nproc_per_node=8 scripts/data/precompute_single_space_state_cache.py \
  benchmark=agibot space=vjepa21 +single_space_cache.mode=pca_stream

# S-VAE32: cache the raw features, then train the S-VAE (200 epochs)
torchrun --nproc_per_node=8 scripts/data/precompute_single_space_state_cache.py \
  benchmark=agibot space=dinov3 +single_space_cache.mode=raw
torchrun --nproc_per_node=8 scripts/training/train_single_space_svae.py --profile agibot_dinov3_4l \
  --cache-dir data/agibot/dinov3/raw --output-dir data/agibot/dinov3/svae

# raw: per-channel statistics of the training features, from the same raw cache
python scripts/data/fit_raw_normalization.py --profile agibot_dinov3_4l --cache-dir data/agibot/dinov3/raw
```

The `--profile` of a space is listed under `profiles:` in `configs/space/<space>.yaml` (three-camera benchmarks use
the `agibot_*` profiles).

### Evaluation

Evaluation takes the same `benchmark` / `space` / `coupling` overrides as training, plus the checkpoint and its
`dataset_stats.json`, for example:

```bash
python benchmarks/libero/run_libero_manager.py benchmark=libero space=vjepa21 \
  ckpt=<run>/checkpoints/weights/step_043400.pt \
  EVALUATION.dataset_stats_path=<run>/dataset_stats.json MULTIRUN.num_gpus=8
```

Simulator setup and the protocol of each benchmark are in its guide (table above). AgiBot runs report their
validation metrics during training.

### Adding a Space or a Coupling

A new encoder needs a feature extractor, a registered profile and a `configs/space/<name>.yaml`; it then works with
every interface, benchmark and coupling. See [docs/adding_a_space.md](docs/adding_a_space.md).

### Repository Layout

<details>
<summary>Directory tree</summary>

```text
VR4WAM/
├── configs/
│   ├── train.yaml              # training defaults; composes the groups below
│   ├── benchmark/              # data, schedule and protocol of each benchmark
│   ├── space/  space2/         # the six visual spaces (space2/ reuses space/ for the second space)
│   ├── coupling/               # none (one space), repa, feature_forcing, fusion, joint_attention, multi_expert
│   ├── init/                   # scratch (default), wan22, finetune
│   ├── model/wam.yaml          # the shared world–action model
│   └── sim_*.yaml              # evaluation settings (LIBERO, LIBERO-Plus, RoboTwin; RoboDojo uses RoboTwin's)
├── src/vr4wam/
│   ├── models/wan22/           # world Transformer, action expert, VAE, text encoder; single-space and coupled models
│   ├── research/               # visual spaces: encoders (injection/teachers/), interfaces (representation/), validation
│   └── datasets/               # LeRobot-format data: AgiBot World, LIBERO, RoboTwin, RoboCasa(-GR1), RoboDojo, Franka, ARX5, pretraining
├── scripts/
│   ├── train.sh  train.py      # training entry point
│   ├── data/                   # data preparation, feature and latent caches, PCA fitting
│   ├── training/               # S-VAE training; converting a training state to another GPU count
│   ├── model/                  # exporting / extracting frozen encoders
│   ├── benchmark/              # offline replay and compute measurement
│   └── deploy/                 # asynchronous Real-Time Chunking (RTC) real-robot runner
├── benchmarks/                 # evaluation: libero/, robotwin/, robocasa/, robocasa_gr1/, robodojo/ (each with a guide)
├── assets/                     # figures of this README
├── docker/                     # training and LIBERO evaluation images
├── docs/                       # adding a space or a coupling
└── tests/
```

</details>

### Tests

```bash
pip install pytest && pytest tests -q
```

The tests run on CPU; they include every benchmark × space × coupling composition (`tests/test_configs.py`) and a
training step of every pair of spaces with every coupling on a small model.

## License

The code and our pretrained models are released under the [MIT License](LICENSE). Third-party code keeps its license
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); the frozen encoders and the datasets are not part of this
repository and keep their own terms.

## Acknowledgements

This code builds on [Fast-WAM](https://github.com/yuantianyuan01/FastWAM) and uses
[Wan2.2](https://github.com/Wan-Video/Wan2.2) through [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio),
data utilities from [LeRobot](https://github.com/huggingface/lerobot) and
[GalaxeaVLA](https://github.com/OpenGalaxea/GalaxeaVLA), and evaluation code adapted from
[OpenVLA](https://github.com/openvla/openvla) and [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab).
We thank the authors of [AgiBot World](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta), LIBERO,
LIBERO-Plus, LIBERO-PRO, RoboTwin 2.0, RoboCasa, RoboCasa GR-1 Tabletop Tasks and RoboDojo, and of the visual
encoders used here.

## Citation

If you use VR4WAM, please cite:

```bibtex
@article{dong2026exploring,
  title   = {Exploring Visual Representations for World--Action Models},
  author  = {Dong, Jiacheng and Chen, Lin-Zhuo and Xu, Fangyi and Zhang, Jiayi and
             Zheng, Kecheng and Xu, Yinghao},
  journal = {arXiv preprint},
  year    = {2026}
}
```
