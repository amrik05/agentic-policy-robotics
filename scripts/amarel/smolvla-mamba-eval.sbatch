#!/usr/bin/env bash
#SBATCH --job-name=smolvla-mamba-eval
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --requeue
set -euo pipefail
umask 077

p="${1:?Pass the Amarel project path}"
cd "${2:?Pass the pinned project source release}"
checkpoint="$(realpath "${3:?Pass the saved pretrained_model directory}")"
output="$(realpath -m "${4:?Pass the evaluation output directory}")"
base="$p/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b"
export VENV_DIR="$base/.venv" HF_HOME="$base/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYTHONUNBUFFERED=1
export LIBERO_CONFIG_PATH="$output/.libero" LIBERO_ASSETS_PATH="$base/.cache/libero-assets"
export SMOLVLA_POLICY_PATH="$checkpoint"
export SMOLVLA_RENAME_MAP='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
export TASK_IDS="${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}" EVAL_ENV_SEED=0 EVAL_POLICY_SEED=0
trials="${TRIALS:-5}"
read -r -a tasks <<< "$TASK_IDS"
read -r -a horizons <<< "${EVAL_HORIZONS:-1 25 50}"

test -s "$checkpoint/model.safetensors"
python3 - "$checkpoint" <<'PY_CHECK'
import json
import sys
from pathlib import Path

checkpoint = Path(sys.argv[1])
settings = json.loads((checkpoint / "schedule.json").read_text())
architecture = settings.get("architecture")
if architecture not in ("dense", "mamba") or (checkpoint / "mamba.json").is_file() != (architecture == "mamba"):
    raise SystemExit("Expected a matched SmolVLA study checkpoint with its model metadata")
PY_CHECK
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
    bash scripts/sweep_libero.sh smolvla libero_object 10 "$horizon" none "$trials" "$subdir/steps-10"
    python3 scripts/summarize_quick_eval.py smolvla "$subdir" "$trials" "${tasks[@]}" --execution-steps "$horizon"
done
