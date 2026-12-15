#!/usr/bin/env bash
#SBATCH --job-name=miniwam-mamba-eval
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --requeue
set -euo pipefail
umask 077

p="${1:?Pass project path}"
cd "${2:?Pass the pinned project release}"
checkpoint="$(realpath "${3:?Pass checkpoint directory}")"
output="$(realpath -m "${4:?Pass eval output directory}")"
test -s "$checkpoint/model.safetensors"
export MINIWAM_CHECKPOINT="$checkpoint" MINIWAM_ROOT="$p/releases/MiniWAM-15bac36"
export MINIWAM_PYTHON="$p/envs/miniwam-15bac36/bin/python"
export MINIWAM_TEXT_FEATURE_CACHE="$p/checkpoints/miniwam-df15bb160e98b384440904d75422627ff2c44087/libero/libero_instruction_features.pt"
export PYTHONPATH="$MINIWAM_ROOT:$MINIWAM_ROOT/LIBERO"
export HF_HUB_CACHE="$p/private-hf-hub" HF_HUB_OFFLINE=1 MUJOCO_GL=egl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
export TASK_IDS="${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}" EVAL_ENV_SEED=0 EVAL_POLICY_SEED=42
export MINIWAM_LOG_ACTIONS=1
trials="${TRIALS:-5}"
read -r -a tasks <<< "$TASK_IDS"
read -r -a horizons <<< "${EVAL_HORIZONS:-5 10 16}"

mkdir -p "$output"
if [[ -e "$output/checkpoint.txt" && "$(cat "$output/checkpoint.txt")" != "$checkpoint" ]]; then
    printf 'Output belongs to a different checkpoint.\n' >&2
    exit 2
fi
printf '%s\n' "$checkpoint" > "$output/checkpoint.txt"
printf 'job=%s node=%s commit=%s checkpoint=%s output=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$checkpoint" "$output"
for horizon in "${horizons[@]}"; do
    subdir="$output/k-$horizon"
    bash scripts/sweep_libero.sh miniwam libero_object 20 "$horizon" none "$trials" "$subdir/steps-20"
    python3 scripts/summarize_quick_eval.py miniwam "$subdir" "$trials" "${tasks[@]}" --execution-steps "$horizon"
done
