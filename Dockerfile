# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
# Environment for training and evaluating cartridges, built from uv.lock.
#
#   docker build -t cartridges .
#   docker run --gpus all --ipc=host -it \
#     -v $PWD/data:/workspace/data \
#     -v $PWD/outputs:/workspace/outputs \
#     cartridges
#
# The host needs an NVIDIA driver with CUDA 13 support and the NVIDIA Container Toolkit. The CUDA
# devel base provides nvcc, which vLLM's FlashInfer kernels need to compile on recent GPUs.
#
# Building this image downloads third-party software, each under its own license: the NVIDIA CUDA
# base image (NVIDIA Deep Learning Container License), uv, Ubuntu packages, and the Python packages
# pinned in uv.lock. You are responsible for complying with those licenses.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
# A C compiler for Triton / torch.compile kernels; curl and git for convenience.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /usr/local/bin/

WORKDIR /workspace
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python

# Dependencies first (cached across source changes), then the project itself.
# uv's download cache lives in a BuildKit cache mount, outside the image.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra serve --extra mlflow --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra serve --extra mlflow

ENV PATH=/workspace/.venv/bin:$PATH \
    CUDA_HOME=/usr/local/cuda

# Runnable under any UID (e.g. a cluster's runAsUser): getpass.getuser() reads $USER instead of
# /etc/passwd, caches (Triton, torch.compile, Hugging Face) go to a world-writable HOME, and new
# directories such as outputs/ can be created in /workspace.
ENV USER=cartridges HOME=/home/cartridges
RUN mkdir -p /home/cartridges && chmod 1777 /home/cartridges /workspace
CMD ["bash"]
