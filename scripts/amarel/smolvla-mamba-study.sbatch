#!/usr/bin/env bash
#SBATCH --job-name=smolvla-mamba-study
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --requeue
set -euo pipefail
umask 077

p="${1:?Pass the Amarel project path}"
cd "${2:?Pass the pinned project source release}"
architecture="${3:?Pass dense or mamba}"
output="${4:?Pass the run directory}"
steps="${5:-200}"
save_every="${6:-100}"
base="$p/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b"
parent="$base/.cache/checkpoint"
dataset="$p/datasets/libero-a1aaacb"
export HF_HOME="$base/.cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_CACHE="$HF_HOME/hub" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

printf 'job=%s node=%s commit=%s architecture=%s output=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$architecture" "$output"
resume=()
last="$output/checkpoints/last/pretrained_model"
if [[ -f "$last/schedule.json" ]]; then
    resume=(--resume "$last")
else
    printf '%s  %s\n' 9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8 \
        "$parent/model.safetensors" | sha256sum -c -
fi
exec "$base/.venv/bin/python" -m train.finetune_smolvla control --mamba-study "$architecture" \
    --parent "$parent" --dataset-root "$dataset" --output "$output" --steps "$steps" \
    --batch 8 --global-batch 64 --save-every "$save_every" "${resume[@]}"
