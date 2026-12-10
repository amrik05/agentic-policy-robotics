#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/versions.sh

export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export HF_HOME="$PWD/.cache/huggingface"
venv="${VENV_DIR:-$PWD/.venv}"
if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python 3.12 "$venv"
fi
uv pip install --python "$venv/bin/python" \
    "lerobot[libero,smolvla] @ git+https://github.com/huggingface/lerobot.git@$LEROBOT_COMMIT" \
    "hf-libero==0.1.5" "mujoco==3.3.2"
hf="$venv/bin/hf"
"$hf" download "$POLICY_REPO" --revision "$POLICY_REVISION" \
    --include 'config.json' --include 'model.safetensors' --include 'policy_*' --local-dir "$PWD/.cache/checkpoint"
printf '%s  %s\n' "$POLICY_SHA256" "$PWD/.cache/checkpoint/model.safetensors" | sha256sum --check
"$hf" download "$BACKBONE_REPO" --revision "$BACKBONE_REVISION" \
    --include '*.json' --include '*.txt' --include 'model.safetensors' --exclude 'onnx/*'
backbone_cache="$HF_HOME/hub/models--${BACKBONE_REPO//\//--}"
mkdir -p "$backbone_cache/refs"
printf '%s' "$BACKBONE_REVISION" > "$backbone_cache/refs/main"
"$hf" download lerobot/libero-assets --repo-type dataset --revision "$LIBERO_ASSETS_REVISION" \
    --local-dir "$PWD/.cache/libero-assets"
