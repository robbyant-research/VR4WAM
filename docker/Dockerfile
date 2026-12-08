# Training environment: CUDA 12.8, Python 3.10, torch 2.7.1+cu128 and the pinned dependencies of pyproject.toml.
# The image holds the environment only; mount the repository and the weights at run time.
#   docker build -f docker/Dockerfile -t vr4wam:train .
#   docker run --gpus all -v $PWD:/workspace -v <checkpoints>:/workspace/checkpoints -it vr4wam:train
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3.10-dev git curl ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m venv /opt/vr4wam && /opt/vr4wam/bin/pip install --no-cache-dir uv
ENV PATH=/opt/vr4wam/bin:$PATH \
    VIRTUAL_ENV=/opt/vr4wam

COPY pyproject.toml /tmp/vr4wam/pyproject.toml
RUN uv pip install -r /tmp/vr4wam/pyproject.toml \
        --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
    && python -c "import torch, deepspeed, accelerate, hydra, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

ENV DIFFSYNTH_MODEL_BASE_PATH=/workspace/checkpoints \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/workspace/src:/workspace
WORKDIR /workspace
