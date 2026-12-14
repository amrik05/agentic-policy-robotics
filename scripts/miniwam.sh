#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo="$PWD"
source scripts/versions.sh

source_dir="$(realpath -m "${MINIWAM_ROOT:-.cache/MiniWAM-release}")"
checkpoint="$source_dir/checkpoints/libero"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$repo/.cache/miniwam-hub}"
hf="${HF_CLI:-hf}"
if [[ -z "${HF_CLI:-}" && -x "$repo/.venv/bin/hf" ]]; then
    hf="$repo/.venv/bin/hf"
fi

check_code() {
    local revision
    if [[ ! -e "$source_dir/.git" && -f "$source_dir/SOURCE_COMMIT" ]]; then
        revision="$(cat "$source_dir/SOURCE_COMMIT")"
    else
        revision="$(git -C "$source_dir" rev-parse HEAD 2>/dev/null || true)"
    fi
    if [[ "$revision" != "$MINIWAM_COMMIT" ]]; then
        printf 'Expected MiniWAM %s at %s. Run the fetch command.\n' "$MINIWAM_COMMIT" "$source_dir" >&2
        exit 1
    fi
}

case "${1:-}" in
    fetch)
        if [[ ! -e "$source_dir" ]]; then
            mkdir -p "$(dirname "$source_dir")"
            staging="$(mktemp -d "$(dirname "$source_dir")/.miniwam-source.XXXXXX")"
            trap 'rm -rf -- "$staging"' EXIT
            git init -q "$staging"
            git -C "$staging" remote add origin https://github.com/J1dan/MiniWAM-release.git
            git -C "$staging" fetch --depth 1 origin "$MINIWAM_COMMIT"
            git -C "$staging" checkout --detach FETCH_HEAD
            mv -T "$staging" "$source_dir"
            trap - EXIT
        fi
        check_code
        "$hf" download J1dan/MiniWAM \
            libero/config.yaml libero/statistics.json libero/metadata.json \
            libero/libero_instruction_features.pt libero/model.safetensors \
            --revision "$MINIWAM_REVISION" --local-dir "$source_dir/checkpoints"
        printf '%s  %s\n' "$MINIWAM_WEIGHTS_SHA256" "$checkpoint/model.safetensors" \
            "$MINIWAM_TEXT_CACHE_SHA256" "$checkpoint/libero_instruction_features.pt" | sha256sum --check
        ;;
    encoder)
        "$hf" download facebook/dinov3-vitb16-pretrain-lvd1689m \
            --revision "$MINIWAM_DINO_REVISION"
        ;;
    env)
        check_code
        cd "$source_dir"
        exec bash scripts/setup_miniwam_env.sh
        ;;
    eval)
        check_code
        checkpoint="$(realpath -m "${MINIWAM_CHECKPOINT:-$checkpoint}")"
        text_cache="$(realpath -m "${MINIWAM_TEXT_FEATURE_CACHE:-$checkpoint/libero_instruction_features.pt}")"
        shift
        suite="${1:-libero_object}"
        task_id="${2:-0}"
        runs="$(realpath -m "${3:-runs/miniwam-smoke}")"
        trials="${4:-1}"
        if [[ $# -ge 4 ]]; then shift 4; else shift "$#"; fi
        if [[ ! -s "$checkpoint/model.safetensors" || ! -s "$text_cache" ]]; then
            printf 'Missing MiniWAM weights or instruction cache. Run the fetch command.\n' >&2
            exit 1
        fi
        encoder="$HF_HUB_CACHE/models--facebook--dinov3-vitb16-pretrain-lvd1689m/snapshots/$MINIWAM_DINO_REVISION"
        if [[ ! -s "$encoder/config.json" || ! -s "$encoder/model.safetensors" ]]; then
            printf 'Missing pinned DINOv3 encoder. After Hugging Face grants access, run the encoder command.\n' >&2
            exit 1
        fi
        export HF_HUB_OFFLINE=1
        export LIBERO_CONFIG_PATH="$source_dir/.libero"
        export MUJOCO_GL="${MUJOCO_GL:-egl}"
        export PYOPENGL_PLATFORM="$MUJOCO_GL"
        export MINIWAM_ROOT="$source_dir"
        cd "$source_dir"
        if [[ -n "${MINIWAM_PYTHON:-}" ]]; then
            python_cmd=("$MINIWAM_PYTHON")
        else
            python_cmd=(conda run --no-capture-output -n miniwam python)
        fi
        evaluator=scripts/eval/eval_libero_miniwam.py
        if [[ -n "${MINIWAM_CHECKPOINT:-}" || "${MINIWAM_PROFILE:-0}" == 1 || "${ACTION_FFN_QUANT:-none}" != none ]]; then
            evaluator="$repo/scripts/profile_miniwam.py"
        fi
        exec "${python_cmd[@]}" "$evaluator" \
            --checkpoint "$checkpoint" --text_feature_cache "$text_cache" \
            --task_suite_name "$suite" --task_id "$task_id" --num_trials "$trials" --output_dir "$runs" "$@"
        ;;
    *)
        printf 'Usage: %s fetch | encoder | env | eval [suite [task_id [output_dir [trials]]]]\n' "${0##*/}"
        [[ $# -eq 0 ]] || exit 2
        ;;
esac
