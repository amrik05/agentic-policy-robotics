#!/usr/bin/env bash
# Stage the exact parent specified for the high-noise experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
destination="$(realpath -m "${1:?Pass the checkpoint output directory}")"
venv="${VENV_DIR:-$PWD/.venv}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
hf="$venv/bin/hf"
"$hf" download HuggingFaceVLA/smolvla_libero --revision 6721902bc4d61e50a3bfdb11dfb4cb626f05d102 \
    --include 'config.json' --include 'model.safetensors' --include 'policy_*' --local-dir "$destination"
printf '%s  %s\n' 71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f \
    "$destination/model.safetensors" | sha256sum --check

backbone=HuggingFaceTB/SmolVLM2-500M-Instruct
revision=4cde9d208e19519c36917aa170fffc7e381aa0ad
"$hf" download "$backbone" --revision "$revision" \
    --include '*.json' --include '*.txt' --include 'model.safetensors' --exclude 'onnx/*'
ref="$HF_HUB_CACHE/models--${backbone//\//--}/refs/main"
mkdir -p "$(dirname "$ref")"
printf '%s\n' "$revision" > "$ref"
