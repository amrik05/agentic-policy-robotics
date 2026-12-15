#!/usr/bin/env bash
#SBATCH --job-name=smolvla-smoke-eval
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
p="${1:?Pass Amarel project path}"
base="$p/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b"
cd "$p/releases/82b641b323f3e032cbb77ce89aab8ccaf7c5ae33"
export VENV_DIR="$base/.venv" HF_HOME="$base/.cache/huggingface"
export LIBERO_ASSETS_PATH="$base/.cache/libero-assets" PYTHONUNBUFFERED=1
checkpoint="$(realpath "$p/runs/smolvla-control-training-smoke/checkpoints/last/pretrained_model")"
python3 - "$checkpoint" <<'PY'
import json
import sys
from pathlib import Path
checkpoint = Path(sys.argv[1])
assert json.loads((checkpoint / "schedule.json").read_text())["step"] == 200
PY
output="$p/runs/smolvla-control-training-smoke/eval-200"
printf 'job=%s node=%s checkpoint=%s output=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$checkpoint" "$output"
export TASK_IDS='0 7' TRIALS=2 DENOISE_STEPS=10
exec bash scripts/eval_quick.sh smolvla "$checkpoint" "$output"
