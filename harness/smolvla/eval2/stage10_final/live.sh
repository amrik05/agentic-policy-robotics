#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=eval2/live-%j.log
#SBATCH --array=0-9%2
#SBATCH --exclude=gpuk009
set -eu
umask 077
: "${OPENAI_API_KEY:?Load OPENAI_API_KEY before submission}"
: "${SLURM_JOB_ID:?Submit through sbatch}"
export PYTHONPATH="$PWD/eval2/overlay:$PWD/RPent"
export LIBERO_TYPE=pro LIBERO_CONFIG_PATH="$PWD/eval2/live-$SLURM_JOB_ID/config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1
export SAM3_CHECKPOINT_PATH="$PWD/RPent/checkpoints/sam3/sam3.pt"
export PATH="$PWD/RPent/.venv-libero/bin:$PATH"
unset OPENAI_BASE_URL OPENAI_API_BASE
srun python eval2/stage10_final/launch.py
