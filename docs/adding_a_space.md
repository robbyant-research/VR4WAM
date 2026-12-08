# Adding a visual space or a coupling

A visual space is a frozen encoder plus an interface (PCA, raw features or S-VAE). Once a space is registered and
has a config, it works with every benchmark, interface and coupling, as the second space as well.

## 1. The encoder

Encoders live in `src/vr4wam/research/injection/teachers/` and subclass `Teacher` (`base.py`). The contract:

- `out_dim`: the feature width;
- `_encode(sample, video_meta)` returns frozen features `[B, f*h*w, out_dim]` in `(f h w)` order, aligned with the
  Wan2.2 VAE latent frames of `video_meta["grid_size"]` (latent frame 0 reads RGB frame 0, latent frame `t >= 1`
  reads RGB frame `1 + 4(t-1)`, the VAE's temporal mapping);
- the encoder is frozen; `encode` runs it under `torch.no_grad` with autocast disabled.

The simplest start is to copy the closest existing encoder and replace its backbone:

| Your encoder | Start from |
|---|---|
| an image ViT on Hugging Face (one frame at a time) | `siglip.py` (`SiglipTeacher`) |
| an image ViT shipped as a raw `state_dict` | `dinov3.py` (`DINOv3Teacher`) |
| a video encoder (tubelets over several frames) | `vjepa21.py` (`VJEPA21Teacher`) |
| a multi-view / 3D model | `vggt.py` (`VGGTOmegaTeacher`) |

Each of these has a `*_native_views.py` variant for the three-camera benchmarks (AgiBot, RoboTwin, RoboCasa,
RoboDojo, pretraining), which encodes each camera view separately and maps the features to the policy token grid.
Copy that variant as well; it is short (`siglip_native_views.py` is about 70 lines).

Register both classes by name and import them in `teachers/__init__.py`:

```python
from vr4wam.research.injection.registry import register_teacher

@register_teacher("myenc")
class MyEncoderTeacher(SiglipTeacher): ...

@register_teacher("myenc_native_views")
class MyEncoderNativeViewsTeacher(MyEncoderTeacher): ...
```

## 2. The profile

Add a `SingleSpaceProfile` to `src/vr4wam/research/single_space_profiles.py` for each camera layout: the two-camera
LIBERO layout (`SINGLE_SPACE_PROFILES`) and the three-camera layout (`AGIBOT_SINGLE_SPACE_PROFILES`, names start
with `agibot_` for historical reasons). A profile fixes the feature width (`input_dim`), the encoder's native token
grid, the registered encoder name and its config, and for three cameras the policy grid (`policy_grid=(12, 10)`,
`policy_camera_layout="robotwin"`). Copy the SigLIP entries (`siglip_4l`, `agibot_siglip_4l`) and edit them.

## 3. The config

Copy `configs/space/siglip2.yaml` to `configs/space/myenc.yaml` and edit `name`, `encoder` (the fields of your
encoder's `__init__`), `teacher_names`, `profiles`, and the feature width in `interfaces`. Then add the two-line
`configs/space2/myenc.yaml`:

```yaml
defaults:
  - /space/myenc@_here_
```

Check that every benchmark and coupling composes: `pytest tests/test_configs.py -q`.

## 4. Interface and training

```bash
# fit the 32-D PCA on the benchmark's training windows (writes the file the config reads)
torchrun --nproc_per_node=8 scripts/data/precompute_single_space_state_cache.py \
  benchmark=robotwin space=myenc +single_space_cache.mode=pca_stream

bash scripts/train.sh 8 benchmark=robotwin space=myenc                                          # one space
bash scripts/train.sh 8 benchmark=robotwin space=myenc space2=wan_vae coupling=feature_forcing  # coupled
```

For the S-VAE interface, cache the raw features (`+single_space_cache.mode=raw`) and train it with
`scripts/training/train_single_space_svae.py`, as in the main README.

## Adding a coupling

Couplings are methods of the composition model in `src/vr4wam/models/wan22/vr4wam_composition.py` (Multi-expert:
`src/vr4wam/research/representation/small_world_composition.py`). A new method adds its name to the accepted
methods in `_configure_composition`, builds its modules there, and defines how the spaces enter the world
Transformer and the loss in the training and inference passes; `tests/research/test_composition_wam.py` shows how to
build and train a small model on CPU. Then add `configs/coupling/<name>.yaml` (copy `fusion.yaml`) and the new
method to the parametrization of `test_every_pair_of_spaces_builds_and_trains_with_every_coupling`.
