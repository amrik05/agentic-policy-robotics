#!/usr/bin/env bash
#SBATCH --job-name=smolvla-check
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
set -euo pipefail

cd "${1:?Pass the absolute release directory}"
mode="${2:?Pass probe or smoke}"
output="${3:-}"
printf 'job=%s node=%s commit=%s mode=%s output=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$mode" "$output"
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi
case "$mode" in
    probe) ;;
    smoke)
        : "${output:?Pass the absolute smoke output directory}"
        export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
        export HF_HUB_OFFLINE=1
        exec bash scripts/smoke_smolvla.sh "$output"
        ;;
    *) printf 'Unknown mode: %s\n' "$mode" >&2; exit 2 ;;
esac
