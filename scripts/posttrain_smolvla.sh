#!/usr/bin/env bash
# Use the same arguments for the dense parent and the narrower initializer.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 2 ]]; then
    printf 'Usage: %s CHECKPOINT OUTPUT_DIR [lerobot-train overrides]\n' "${0##*/}" >&2
    exit 2
fi
checkpoint="$1" output="$2"
shift 2
venv="${VENV_DIR:-$PWD/.venv}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
exec "$venv/bin/lerobot-train" \
    --policy.path="$checkpoint" --output_dir="$output" \
    --dataset.repo_id=lerobot/libero --dataset.revision=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 \
    --dataset.video_backend=pyav --policy.device=cuda --policy.train_expert_only=true \
    --policy.freeze_vision_encoder=true --policy.train_state_proj=false --policy.push_to_hub=false \
    --accelerator.mixed_precision=bf16 --seed=42 --batch_size=8 --steps=200 \
    --log_freq=10 --save_freq=200 --env_eval_freq=0 "$@"
