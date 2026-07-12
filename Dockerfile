# HuggingFace Spaces Dockerfile
# Base: public PyTorch 2.4 + CUDA 12.1 (no NVIDIA Container Registry auth required)
# Recommended hardware: A10G Small (24 GB VRAM) — set in README.md frontmatter

FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Enable HF queue mode (session timer, max concurrent users)
    HF_MODE=1 \
    # ---- PLACEHOLDER_MODE -----------------------------------------------
    # Set to 1 until your real weights are uploaded to HF.
    # The full UI loads; clicking Generate shows a T-pose (no weights needed).
    # Once your model is on HF, set this to 0 and set CHECKPOINT_DIR or let
    # huggingface_hub download automatically.
    PLACEHOLDER_MODE=1 \
    # Run text encoder on CPU (only matters when PLACEHOLDER_MODE=0)
    TEXT_ENCODER_DEVICE=cpu \
    SERVER_NAME=0.0.0.0 \
    SERVER_PORT=7860

WORKDIR /app

# System build deps
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates cmake build-essential \
    && rm -rf /var/lib/apt/lists/*

# Remove broken cmake shim that some pip installs leave on base images
RUN rm -f /usr/local/bin/cmake || true

# ── Copy only what's needed ──────────────────────────────────────────────────
COPY setup.py pyproject.toml MANIFEST.in ./
COPY kimodo ./kimodo
COPY MotionCorrection ./MotionCorrection

# ── Install all Python dependencies ─────────────────────────────────────────
# torch/torchvision are already in the base image — do NOT reinstall them.
# viser must be the Kimodo fork (nv-tlabs/kimodo-viser).
# py-soma-x is needed for SOMASkeleton30 (used even in placeholder mode for somaskel77).
# llm2vec/accelerate are only needed when PLACEHOLDER_MODE=0 (real weights).
RUN pip install --upgrade pip && \
    pip install \
      "huggingface_hub>=0.23" \
      "hydra-core>=1.3" \
      "omegaconf>=2.3" \
      "numpy>=1.23,<2" \
      "scipy>=1.10,<2" \
      "transformers==5.1.0" \
      "peft>=0.18" \
      "accelerate>=1.0" \
      "einops>=0.7" \
      "tqdm>=4.0" \
      "packaging>=21.0" \
      "pydantic>=2.0" \
      "filelock>=3.20" \
      "trimesh>=3.21.7" \
      "bvhio" \
      "viser @ git+https://github.com/nv-tlabs/kimodo-viser.git" \
      "py-soma-x @ git+https://github.com/NVlabs/SOMA-X.git" && \
    # NOTE: llm2vec is intentionally omitted while PLACEHOLDER_MODE=1.
    # When you set PLACEHOLDER_MODE=0, uncomment the line below:
    # pip install llm2vec && \
    # Install kimodo itself
    SKIP_MOTION_CORRECTION_IN_SETUP=1 pip install -e ".[demo,soma]" && \
    # Build and install the MotionCorrection C++ extension
    pip install ./MotionCorrection

# Ensure cache dirs are writable (HF Spaces runs as uid 1000)
RUN mkdir -p /app/examples /root/.cache/huggingface && \
    chmod -R 777 /app/examples /root/.cache

EXPOSE 7860

CMD ["python", "-m", "kimodo.demo"]
