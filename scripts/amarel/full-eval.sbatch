#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --requeue
set -euo pipefail
umask 077

p="${1:?Pass the Amarel project directory}"
name="${2:?Pass the trained run name}"
case "$name" in
    smolvla-control|smolvla-shift5|smolvla-shift8|miniwam-control|miniwam-shift8) ;;
    *) printf 'Unknown run %s\n' "$name" >&2; exit 2 ;;
esac
cd "${3:?Pass the pinned eval release}"
model="${name%%-*}"
run="$p/runs/full-high-noise/$name"
output="$p/evals/full-high-noise-object-v1/$name"
base="$p/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}" EVAL_ENV_SEED=0
export TASK_IDS='0 1 2 3 4 5 6 7 8 9' TRIALS=5
if [[ "$model" == smolvla ]]; then
    checkpoint="$run/checkpoints/080000/pretrained_model"
    export VENV_DIR="$base/.venv" HF_HOME="$base/.cache/huggingface"
    export HF_HUB_CACHE="$HF_HOME/hub" LIBERO_CONFIG_PATH="$output/.libero"
    export LIBERO_ASSETS_PATH="$base/.cache/libero-assets"
    export EVAL_POLICY_SEED=0 DENOISE_STEPS='10 5 1'
else
    checkpoint="$run/step_005000"
    export MINIWAM_ROOT="$p/releases/MiniWAM-15bac36"
    export MINIWAM_PYTHON="$p/envs/miniwam-15bac36/bin/python"
    parent="$p/checkpoints/miniwam-df15bb160e98b384440904d75422627ff2c44087/libero"
    export MINIWAM_TEXT_FEATURE_CACHE="$parent/libero_instruction_features.pt"
    export PYTHONPATH="$MINIWAM_ROOT:$MINIWAM_ROOT/LIBERO"
    export HF_HUB_CACHE="$p/private-hf-hub" EVAL_POLICY_SEED=42 DENOISE_STEPS='20 10 5 1'
fi
test -s "$checkpoint/model.safetensors"
printf 'job=%s node=%s eval_commit=%s checkpoint=%s output=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$checkpoint" "$output"
exec bash scripts/eval_quick.sh "$model" "$checkpoint" "$output"
