#!/usr/bin/env bash
#SBATCH --job-name=miniwam-mamba-study
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
set -euo pipefail
umask 077

p="${1:?Pass project path}"
cd "${2:?Pass the pinned project release}"
variant="${3:?Pass dense or mamba}"
output="${4:?Pass run directory}"
steps="${5:-200}"
cadence="${6:-1000}"
upstream="$p/releases/MiniWAM-15bac36"
parent="$p/checkpoints/miniwam-df15bb160e98b384440904d75422627ff2c44087/libero"
features="$p/datasets/miniwam-full-features"
test -f "$features/.complete"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

resume=()
if [[ "${OVERFIT_ONE_BATCH:-0}" == 1 ]]; then
    resume=(--overfit-one-batch)
elif [[ -s "$output/latest/metadata.json" ]]; then
    resume=(--resume "$output/latest")
fi
printf 'job=%s node=%s commit=%s variant=%s output=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$variant" "$output"
exec "$p/envs/miniwam-15bac36/bin/python" -m train.finetune_miniwam control \
    --action-study "$variant" --upstream "$upstream" --parent "$parent" \
    --features "$features/libero_object_no_noops_lerobot,$features/libero_spatial_no_noops_lerobot" \
    --output "$output" --steps "$steps" --batch 8 --global-batch 256 --save-every "$cadence" "${resume[@]}"
