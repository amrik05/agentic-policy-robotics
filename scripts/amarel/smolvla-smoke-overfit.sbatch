#!/usr/bin/env bash
#SBATCH --job-name=smolvla-overfit
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
set -euo pipefail
p="${1:?Pass Amarel project path}"
base="$p/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b"
cd "$p/releases/82b641b323f3e032cbb77ce89aab8ccaf7c5ae33"
export HF_HOME="$base/.cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
out="$p/runs/smolvla-control-overfit"
printf 'job=%s node=%s commit=%s output=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$out"
exec "$base/.venv/bin/python" -m train.finetune_smolvla control \
    --parent "$p/checkpoints/smolvla-huggingfacevla-6721902" --dataset-root "$p/datasets/libero-a1aaacb" \
    --output "$out" --steps 300 --batch 8 --save-every 300 --overfit-one-batch
