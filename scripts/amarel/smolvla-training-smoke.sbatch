#!/usr/bin/env bash
#SBATCH --job-name=smolvla-train-smoke
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:25:00
set -euo pipefail

cd "${1:?Pass the source release}"
parent="${2:?Pass the released SmolVLA checkpoint}"
dataset="${3:?Pass the pinned LIBERO directory}"
output="${4:?Pass the run directory}"
steps="${5:-2}"
save_every="${6:-2}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
resume=()
if [[ -s "$output/checkpoints/last/pretrained_model/schedule.json" ]]; then
    resume=(--resume "$output/checkpoints/last/pretrained_model")
fi

printf 'job=%s node=%s commit=%s output=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$output"
nvidia-smi -L
exec "${VENV_DIR:?Pass the prepared environment through VENV_DIR}/bin/python" -m train.finetune_smolvla control \
    --parent "$parent" --dataset-root "$dataset" --output "$output" --steps "$steps" \
    --batch "${SMOLVLA_MICROBATCH:-8}" --save-every "$save_every" "${resume[@]}"
