#!/usr/bin/env bash
# Run one named configuration per invocation so cluster jobs can shard cleanly.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -ne 7 ]]; then
    printf 'Usage: %s {smolvla|miniwam} SUITE DENOISE_STEPS EXEC_STEPS {none|int8} TRIALS OUTPUT_DIR\n' "${0##*/}" >&2
    exit 2
fi
policy="$1" suite="$2" steps="$3" k="$4" quant="$5" trials="$6" output="$(realpath -m "$7")"
case "$policy" in smolvla|miniwam) ;; *) exit 2 ;; esac
case "$quant" in none|int8) ;; *) exit 2 ;; esac
for value in "$steps" "$k" "$trials"; do [[ "$value" =~ ^[1-9][0-9]*$ ]] || exit 2; done
[[ "$policy" != miniwam || "$k" -le 16 ]] || exit 2
[[ "$policy" != smolvla || "$k" -le 50 ]] || exit 2
read -r -a tasks <<< "${TASK_IDS:-0 7}"
for task in "${tasks[@]}"; do [[ "$task" =~ ^[0-9]$ ]] || exit 2; done
[[ ${#tasks[@]} -gt 0 ]] || exit 2

env_seed="${EVAL_ENV_SEED:-0}"
if [[ "$policy" == smolvla ]]; then
    policy_seed="${EVAL_POLICY_SEED:-0}"
    if [[ "$env_seed" != "$policy_seed" ]]; then
        printf 'SmolVLA uses one shared seed. Set both seeds to the same value.\n' >&2
        exit 2
    fi
else
    policy_seed="${EVAL_POLICY_SEED:-42}"
fi
for seed in "$env_seed" "$policy_seed"; do [[ "$seed" =~ ^[0-9]+$ ]] || exit 2; done

mkdir -p "$output"
recipe="$policy $suite steps=$steps k=$k quant=$quant trials=$trials tasks=${tasks[*]}"
recorded_recipe="$recipe env_seed=$env_seed policy_seed=$policy_seed"
if [[ -f "$output/recipe.txt" ]]; then
    existing="$(cat "$output/recipe.txt")"
    if [[ "$env_seed" == 0 && "$existing" == "$recipe" &&
          ( ( "$policy" == smolvla && "$policy_seed" == 0 ) ||
            ( "$policy" == miniwam && "$policy_seed" == 42 ) ) ]]; then
        existing="$recorded_recipe"
    fi
else
    existing="$recorded_recipe"
fi
if [[ "$existing" != "$recorded_recipe" ]]; then
    printf 'Output already has a different recipe. Pick a fresh directory.\n' >&2
    exit 2
fi
printf '%s\n' "$recorded_recipe" > "$output/recipe.txt"
export ACTION_FFN_QUANT="$quant"
export MINIWAM_PROFILE=1

for task in "${tasks[@]}"; do
    log="$output/task-$task.log"
    if [[ "$policy" == smolvla ]]; then
        if [[ -s "$output/task-$task/eval_info.json" ]] && grep -q '^SMOLVLA_PROFILE ' "$log"; then
            printf 'Task %s already complete.\n' "$task"
            continue
        fi
        printf 'Running task %s. Log: %s\n' "$task" "$log"
        bash scripts/eval.sh "$suite" "$output/task-$task" \
            "--env.task_ids=[$task]" "--policy.n_action_steps=$k" "--policy.num_steps=$steps" \
            "--eval.n_episodes=$trials" "--seed=$policy_seed" > "$log" 2>&1
    else
        summary="$output/$suite/task_$task/summary.json"
        if [[ -s "$summary" ]] && grep -q '^MINIWAM_PROFILE ' "$log"; then
            printf 'Task %s already complete.\n' "$task"
            continue
        fi
        printf 'Running task %s. Log: %s\n' "$task" "$log"
        bash scripts/miniwam.sh eval "$suite" "$task" "$output" "$trials" \
            --num_inference_steps "$steps" --replan_steps "$k" --seed "$policy_seed" --env_seed "$env_seed" > "$log" 2>&1
        python3 - "$summary" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text())
print(f"Task {data['task_id']}: {data['success_count']}/{data['num_trials']} successful")
PY
    fi
done
