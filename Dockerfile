# Start from the NVIDIA NGC PyTorch image (cuda 12.x + python 3.10+)
# https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.05-py3
FROM ${BASE_IMAGE}

ENV MAX_JOBS=32
ENV VLLM_WORKER_MULTIPROC_METHOD=spawn
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_ROOT_USER_ACTION=ignore

# Install torch 2.8.0 + vllm 0.11.0 (match requirements-cuda.txt / requirements.txt)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "vllm==0.11.0" "torch==2.8.0" "torchvision==0.23.0" "torchaudio==2.8.0" \
    tensordict torchdata "transformers[hf_xet]>=4.54.0,<=4.57.0" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas ray[default] codetiming hydra-core pylatexenc \
    qwen-vl-utils wandb liger-kernel math_verify pytest py-spy pre-commit ruff

# Install flash-attn (prebuilt wheel for torch 2.8 + cu12)
RUN ABI_FLAG=$(python -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')") && \
    URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abi${ABI_FLAG}-cp312-cp312-linux_x86_64.whl" && \
    wget -nv -P /tmp "${URL}" && \
    pip install --no-cache-dir "/tmp/$(basename ${URL})" && \
    rm -f /tmp/flash_attn-*.whl

WORKDIR /workspace/RAPO
COPY . .

RUN pip install --no-cache-dir -e .
