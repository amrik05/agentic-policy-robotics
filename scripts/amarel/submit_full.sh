#!/usr/bin/env bash
# Run on the Amarel login node from the pinned project release.
set -euo pipefail
umask 077

release="$(cd "$(dirname "$0")/../.." && pwd -P)"
p="${1:?Pass the absolute Amarel project path}"
base="$p/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b"
output="$p/runs/full-high-noise"
logs="$p/logs/full-high-noise"
features="$p/datasets/miniwam-full-features"
raw="$p/datasets/libero-fastwam-ee018b9/extracted"
manifest="$logs/jobs.tsv"

export VENV_DIR="$base/.venv" HF_HOME="$base/.cache/huggingface"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export SMOLVLA_PARENT="$p/checkpoints/smolvla-huggingfacevla-6721902"
export SMOLVLA_DATASET_ROOT="$p/datasets/libero-a1aaacb"
export SMOLVLA_MICROBATCH=8 MINIWAM_MICROBATCH=8
export MINIWAM_PYTHON="$p/envs/miniwam-15bac36/bin/python"
export MINIWAM_ROOT="$p/releases/MiniWAM-15bac36"
export MINIWAM_PARENT="$p/checkpoints/miniwam-df15bb160e98b384440904d75422627ff2c44087/libero"
export MINIWAM_INSTRUCTION_CACHE="$MINIWAM_PARENT/libero_instruction_features.pt"
export MINIWAM_HUB_CACHE="$p/private-hf-hub"
export MINIWAM_FEATURES="$features/libero_object_no_noops_lerobot,$features/libero_spatial_no_noops_lerobot"

test -x "$VENV_DIR/bin/python"
test -x "$MINIWAM_PYTHON"
test -s "$SMOLVLA_PARENT/model.safetensors"
test -s "$SMOLVLA_DATASET_ROOT/meta/info.json"
test -s "$MINIWAM_PARENT/model.safetensors"
test -s "$MINIWAM_INSTRUCTION_CACHE"
test -s "$MINIWAM_HUB_CACHE/models--facebook--dinov3-vitb16-pretrain-lvd1689m/snapshots/5931719e67bbdb9737e363e781fb0c67687896bc/model.safetensors"
for suite in object spatial 10 goal; do test -s "$raw/libero_${suite}_no_noops_lerobot/meta/episodes.jsonl"; done

mkdir -p "$logs/jobs"
exec 9>"$logs/submit.lock"
flock -n 9
touch "$manifest"
commit="$(cat "$release/SOURCE_COMMIT")"
if [[ -e "$logs/source_commit" ]]; then
    [[ "$(cat "$logs/source_commit")" == "$commit" ]] || {
        printf 'Existing submission uses a different source commit.\n' >&2
        exit 1
    }
else
    printf '%s\n' "$commit" > "$logs/source_commit"
fi
# Timings from the two successful 198-update resumes include startup and saves.
python3 "$release/train/plan_amarel.py" --release "$release" --outputs "$output" \
    --jobs "$logs/jobs" --smolvla-rate 0.6053 --miniwam-rate 0.1644 > /dev/null

job_id() {
    awk -F '\t' -v name="$1" '$1 == name {print $2; exit}' "$manifest"
}

submit() {
    local name="$1" id
    shift
    id="$(job_id "$name")"
    if [[ -z "$id" ]]; then
        id="$(sbatch --parsable --requeue --output="$logs/%x-%j.log" "$@")"
        id="${id%%;*}"
        printf '%s\t%s\n' "$name" "$id" >> "$manifest"
    fi
    printf '%s %s\n' "$name" "$id"
}

for schedule in control shift5 shift8; do
    name="smolvla-$schedule"
    submit "$name" "$logs/jobs/$name.sbatch"
done

dependency=()
if [[ ! -f "$features/.complete" ]]; then
    submit miniwam-full-features "$release/scripts/amarel/miniwam-features.sbatch" \
        "$release" "$MINIWAM_ROOT" "$raw" "$features"
    dependency=(--dependency="afterok:$(job_id miniwam-full-features)" --kill-on-invalid-dep=yes)
fi
for schedule in control shift8; do
    name="miniwam-$schedule"
    submit "$name" "${dependency[@]}" "$logs/jobs/$name.sbatch"
done
