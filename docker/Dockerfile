# Base image: Ubuntu with CUDA support
FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

# ----------------------------------------------------
# Install system dependencies
# ----------------------------------------------------
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    git \
    python3 \
    python3-pip \
    python3-venv \
    software-properties-common \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# ----------------------------------------------------
# Install Cog (Linux CLI)
# ----------------------------------------------------
RUN curl -o /usr/local/bin/cog -L https://github.com/replicate/cog/releases/latest/download/cog_`uname -s`_`uname -m` \
    && chmod +x /usr/local/bin/cog

# ----------------------------------------------------
# Install Replicate CLI (Python package)
# ----------------------------------------------------
RUN pip install --no-cache-dir replicate

# Fix numpy version
RUN pip3 install --no-cache-dir "numpy<2.0.0"

# Torch first
RUN pip3 install --no-cache-dir \
    torch==2.2.1 \
    torchvision==0.17.1 \
    safetensors \
    pillow

# Install diffusers/transformers (this WILL install a newer hub)
RUN pip3 install --no-cache-dir \
    diffusers==0.27.2 \
    transformers==4.36.2 \
    accelerate==0.25.0

# FORCE downgrade huggingface-hub (overwrite the one diffusers installed)
RUN pip3 uninstall -y huggingface-hub
RUN pip3 install --no-cache-dir huggingface-hub==0.19.4

# ----------------------------------------------------
# Default folder for your model conversion tool
# ----------------------------------------------------
WORKDIR /workspace

# ----------------------------------------------------
# Display versions for sanity checks
# ----------------------------------------------------
RUN cog --version
RUN python3 -c "import huggingface_hub; print('hub:', huggingface_hub.__version__)"
RUN python3 -c "import torch; print('torch:', torch.__version__)"
RUN python3 -c "import diffusers; print('diffusers:', diffusers.__version__)"
