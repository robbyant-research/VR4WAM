# Third-party notices

VR4WAM is released under the MIT License ([LICENSE](LICENSE)). It contains code adapted from the projects below,
each under its own license; the license texts are in [`licenses/`](licenses/). Every adapted file starts with a
comment naming its source. The other source files start with the copyright line of VR4WAM, and those modified from
Fast-WAM retain Fast-WAM's copyright line as well.

Pretrained weights (Wan2.2, umT5, FLUX.2 AE, DINOv3, SigLIP 2, V-JEPA 2.1, VGGT-Ω) and datasets are not part of this
repository; they are downloaded from their sources and keep their own terms (see the README).

| Project | License | Copyright | Adapted in |
|---|---|---|---|
| [Fast-WAM](https://github.com/yuantianyuan01/FastWAM) | MIT | 2026 The FastWAM Authors | the code base this repository started from (license in [`licenses/FastWAM-LICENSE.txt`](licenses/FastWAM-LICENSE.txt), notice kept at the top of the files modified from it) |
| [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) | Apache-2.0 | 2023 Zhongjie Duan | `src/vr4wam/models/wan22/wan_video_{dit,vae,text_encoder}.py`, `src/vr4wam/models/wan22/helpers/` |
| [Wan2.2](https://github.com/Wan-Video/Wan2.2) | Apache-2.0 | 2024-2025 The Alibaba Wan Team Authors | the Wan2.2 model code reused through DiffSynth-Studio (same files) |
| [Hugging Face transformers](https://github.com/huggingface/transformers) | Apache-2.0 | The Hugging Face team | T5 layers in `src/vr4wam/models/wan22/wan_video_text_encoder.py` |
| [LeRobot](https://github.com/huggingface/lerobot) | Apache-2.0 | 2024 The Hugging Face team | `src/vr4wam/datasets/lerobot/constants.py`, `src/vr4wam/datasets/lerobot/lerobot/` |
| [GalaxeaVLA](https://github.com/OpenGalaxea/GalaxeaVLA) (code of commit `318207fe`, released under Apache-2.0 before the project's license change) | Apache-2.0 | GalaxeaVLA authors; NOTICE in [`licenses/GalaxeaVLA-NOTICE.txt`](licenses/GalaxeaVLA-NOTICE.txt) | `src/vr4wam/datasets/lerobot/` (`base_lerobot_dataset.py`, `processors/`, `transforms/`, `utils/normalizer.py`, `utils/rotation.py`), `src/vr4wam/utils/{logging_config,pytorch_utils,config_resolvers}.py`, `benchmarks/libero/eval_libero_single.py` |
| [PyTorch3D](https://github.com/facebookresearch/pytorch3d) | BSD-3-Clause | Meta Platforms, Inc. and affiliates | rotation conversions in `src/vr4wam/datasets/lerobot/utils/rotation.py` |
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) | MIT | 2023 Columbia Artificial Intelligence and Robotics Lab | tensor utilities in `src/vr4wam/utils/pytorch_utils.py` |
| [prismatic-vlms](https://github.com/TRI-ML/prismatic-vlms) / [OpenVLA](https://github.com/openvla/openvla) | MIT | 2023 S. Karamcheti, S. Nair, A. Balakrishna and Toyota Research Institute; 2024 M. J. Kim, K. Pertsch, S. Karamcheti | seed utilities in `src/vr4wam/utils/pytorch_utils.py`; LIBERO evaluation in `benchmarks/libero/libero_utils.py` and `eval_libero_single.py` |
| [robosuite](https://github.com/ARISE-Initiative/robosuite) | MIT | 2022 Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab | one function in `benchmarks/libero/libero_utils.py` |
| [NVIDIA Cosmos](https://github.com/nvidia-cosmos/cosmos-predict1) | Apache-2.0 | NVIDIA Corporation & affiliates | `src/vr4wam/utils/misc.py`, `src/vr4wam/datasets/dataset_utils.py` |
| [Cosmos Policy](https://github.com/NVlabs/cosmos-policy) | Apache-2.0 | NVIDIA Corporation & affiliates | RoboCasa protocol values in `benchmarks/robocasa/protocol.py` |
| [V-JEPA 2](https://github.com/facebookresearch/vjepa2) | MIT | Meta Platforms, Inc. and affiliates | `src/vr4wam/research/injection/teachers/_vjepa2_encoder.py`, `_vjepa21_encoder.py` |
| [Open-d4rt](https://github.com/Lijiaxin0111/Open-d4rt) | Apache-2.0 | Open-d4rt authors | `src/vr4wam/research/injection/teachers/_d4rt_encoder.py` |
| [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | Apache-2.0 | XPolicyLab authors | `benchmarks/robodojo/xpolicylab_vr4wam/` |
| [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) | MIT | 2025 Tianxing Chen | `benchmarks/robotwin/vr4wam_policy/` (policy template) |

License texts in [`licenses/`](licenses/): `FastWAM-LICENSE.txt`, `Apache-2.0.txt` (for every Apache-2.0 project above),
`LeRobot-LICENSE.txt` (including the notices LeRobot carries for its own dependencies), `GalaxeaVLA-NOTICE.txt`,
`PyTorch3D-LICENSE.txt`, `DiffusionPolicy-LICENSE.txt`, `prismatic-vlms-LICENSE.txt`, `OpenVLA-LICENSE.txt`,
`robosuite-LICENSE.txt`, `VJEPA2-LICENSE.txt`, `RoboTwin-LICENSE.txt`.

Evaluation also runs third-party simulators that are installed separately and not redistributed here: LIBERO,
LIBERO-Plus, LIBERO-PRO, RoboTwin 2.0, RoboCasa, RoboCasa GR-1 Tabletop Tasks, RoboDojo and XPolicyLab.
