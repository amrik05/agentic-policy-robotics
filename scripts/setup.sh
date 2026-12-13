#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/versions.sh
source scripts/cuda.sh

case "${1:-}" in
    ""|--smoke) ;;
    *) printf 'Usage: %s [--smoke [OUTPUT_DIR]]\n' "${0##*/}" >&2; exit 2 ;;
esac
if ! command -v uv >/dev/null; then
    printf 'Install uv first. See https://docs.astral.sh/uv/getting-started/installation/\n' >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null && [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
    export PATH="/usr/lib/wsl/lib:$PATH"
fi
if ! nvidia-smi -L; then
    printf 'Enable an NVIDIA GPU runtime and verify the host driver before setup.\n' >&2
    exit 1
fi
configure_wsl_cuda

export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
venv="$(realpath -m "${VENV_DIR:-$PWD/.venv}")"
export VENV_DIR="$venv"
if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python 3.12 "$venv"
fi
uv pip install --python "$venv/bin/python" --torch-backend=cu128 -r requirements.txt
"$venv/bin/python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see CUDA. Check the NVIDIA driver and GPU runtime.")
try:
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
except RuntimeError as error:
    raise SystemExit(f"CUDA test failed: {error}") from error
print(f"CUDA ready: {torch.cuda.get_device_name()} | PyTorch {torch.__version__}")
PY

hf="$venv/bin/hf"
"$hf" download "$POLICY_REPO" --revision "$POLICY_REVISION" \
    --include 'config.json' --include 'model.safetensors' --include 'policy_*' --local-dir "$PWD/.cache/checkpoint"
printf '%s  %s\n' "$POLICY_SHA256" "$PWD/.cache/checkpoint/model.safetensors" | sha256sum --check
"$hf" download "$BACKBONE_REPO" --revision "$BACKBONE_REVISION" \
    --include '*.json' --include '*.txt' --include 'model.safetensors' --exclude 'onnx/*'
backbone_cache="$HF_HUB_CACHE/models--${BACKBONE_REPO//\//--}"
mkdir -p "$backbone_cache/refs"
printf '%s' "$BACKBONE_REVISION" > "$backbone_cache/refs/main"
"$hf" download lerobot/libero-assets --repo-type dataset --revision "$LIBERO_ASSETS_REVISION" \
    --local-dir "$PWD/.cache/libero-assets"

if [[ "${1:-}" == --smoke ]]; then
    exec bash scripts/smoke_smolvla.sh "${2:-runs/smolvla-smoke}"
fi
