#!/usr/bin/env bash
# Invoked within an allocated GPU job by plan_amarel.py's generated scripts.
set -euo pipefail
cd "$(dirname "$0")/.."
model="${1:?Pass model}" schedule="${2:?Pass schedule}" output="${3:?Pass output directory}"
printf 'job=%s node=%s GPU=%s output=%s\n' "${SLURM_JOB_ID:-local}" "$(hostname)" "${CUDA_VISIBLE_DEVICES:-unset}" "$output"
nvidia-smi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
resume=()
case "$model" in
    smolvla)
        last="$output/checkpoints/last/pretrained_model"
        if [[ -f "$last/schedule.json" ]]; then resume=(--resume "$last"); fi
        printf 'Model schedule: %s\n' "$schedule"
        exec "${VENV_DIR:-$PWD/.venv}/bin/python" -m train.finetune_smolvla "$schedule" \
            --parent "${SMOLVLA_PARENT:?Set SMOLVLA_PARENT}" --dataset-root "${SMOLVLA_DATASET_ROOT:?Set SMOLVLA_DATASET_ROOT}" \
            --output "$output" --batch "${SMOLVLA_MICROBATCH:-8}" "${resume[@]}"
        ;;
    miniwam)
        if [[ -n "${MINIWAM_HUB_CACHE:-}" ]]; then export HF_HUB_CACHE="$MINIWAM_HUB_CACHE"; fi
        last="$output/latest"
        if [[ -f "$last/config.yaml" ]]; then resume=(--resume "$last"); fi
        exec "${MINIWAM_PYTHON:?Set MINIWAM_PYTHON}" -m train.finetune_miniwam "$schedule" \
            --upstream "${MINIWAM_ROOT:?Set MINIWAM_ROOT}" --parent "${MINIWAM_PARENT:?Set MINIWAM_PARENT}" \
            --features "${MINIWAM_FEATURES:?Set MINIWAM_FEATURES}" --output "$output" \
            --batch "${MINIWAM_MICROBATCH:-8}" "${resume[@]}"
        ;;
    *) printf 'Unknown model: %s\n' "$model" >&2; exit 2 ;;
esac
