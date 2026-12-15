#!/usr/bin/env bash
#SBATCH --job-name=miniwam-train-smoke
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
set -euo pipefail
umask 077
p="${1:?Pass Amarel project path}"
cd "$p/releases/6825cde5fffa5fc1348f5c5c39f1d03d29a113d4"
w="$p/releases/MiniWAM-15bac36"
parent="$p/checkpoints/miniwam-df15bb160e98b384440904d75422627ff2c44087/libero"
data="$p/datasets/libero-fastwam-ee018b9/extracted"
features="$p/datasets/miniwam-smoke-features-$SLURM_JOB_ID"
out="$p/runs/miniwam-control-smoke-$SLURM_JOB_ID"
export MINIWAM_PYTHON="$p/envs/miniwam-15bac36/bin/python"
export HF_HUB_CACHE="$p/private-hf-hub" HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export LIBERO_CONFIG_PATH="$w/.libero" PYTHONPATH="$w:$w/LIBERO"
export MINIWAM_INSTRUCTION_CACHE="$parent/libero_instruction_features.pt" MAX_EPISODES=2
printf 'job=%s node=%s commit=%s output=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$out"
nvidia-smi --query-gpu=name --format=csv,noheader
bash data/extract_miniwam_libero.sh "$w" "$data" "$features"
exec "$MINIWAM_PYTHON" -m train.finetune_miniwam control \
    --upstream "$w" --parent "$parent" \
    --features "$features/libero_object_no_noops_lerobot,$features/libero_spatial_no_noops_lerobot" \
    --output "$out" --steps 2 --batch 8 --save-every 2
