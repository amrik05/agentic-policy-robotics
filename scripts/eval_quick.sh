#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model="${1:?Pass smolvla or miniwam}"
checkpoint="$(realpath "${2:?Pass checkpoint directory}")"
output="$(realpath -m "${3:?Pass output directory}")"
trials="${TRIALS:-5}"
export TASK_IDS="${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}"
case "$model" in
    smolvla)
        export SMOLVLA_POLICY_PATH="$checkpoint" SMOLVLA_RENAME_MAP='{}'
        steps=(10 5 1)
        ;;
    miniwam)
        export MINIWAM_CHECKPOINT="$checkpoint"
        steps=(20 10 5 1)
        ;;
    *) printf 'Unknown model: %s\n' "$model" >&2; exit 2 ;;
esac

mkdir -p "$output"
identity="$model $checkpoint"
if [[ -e "$output/checkpoint.txt" && "$(cat "$output/checkpoint.txt")" != "$identity" ]]; then
    printf 'Output belongs to a different checkpoint. Use a fresh directory.\n' >&2
    exit 2
fi
printf '%s\n' "$identity" > "$output/checkpoint.txt"
read -r -a tasks <<< "$TASK_IDS"
read -r -a denoise <<< "${DENOISE_STEPS:-${steps[*]}}"
for count in "${denoise[@]}"; do
    bash scripts/sweep_libero.sh "$model" libero_object "$count" 10 none "$trials" "$output/steps-$count"
done
python3 scripts/summarize_quick_eval.py "$model" "$output" "$trials" "${tasks[@]}"
