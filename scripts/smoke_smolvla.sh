#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

exec bash scripts/eval.sh libero_object "${1:-runs/smolvla-smoke}" \
    '--env.task_ids=[0]' --eval.max_episode_steps=12 --policy.n_action_steps=5
