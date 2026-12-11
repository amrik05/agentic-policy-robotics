#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/versions.sh

venv="$PWD/.cache/miniwam-colab"
export MINIWAM_ROOT="$(realpath -m "${MINIWAM_ROOT:-.cache/MiniWAM-release}")"
export MINIWAM_PYTHON="${MINIWAM_PYTHON:-$venv/bin/python}"
export HF_CLI="${HF_CLI:-$venv/bin/hf}"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export IMAGEIO_FFMPEG_EXE="${IMAGEIO_FFMPEG_EXE:-/usr/bin/ffmpeg}"

check_gpu() {
    "$MINIWAM_PYTHON" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Select a Colab GPU runtime and check nvidia-smi.")
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("This run requires native BF16 support. Select an A100 or another BF16-capable GPU.")
print(f"MiniWAM runtime: {torch.cuda.get_device_name()} | PyTorch {torch.__version__}", flush=True)
PY
}

setup() (
    command -v uv >/dev/null || { printf 'Install uv with python -m pip install uv.\n' >&2; exit 1; }
    nvidia-smi -L
    [[ -x "$IMAGEIO_FFMPEG_EXE" ]] || { printf 'Install ffmpeg before running setup.\n' >&2; exit 1; }
    export HF_HUB_OFFLINE=0
    if [[ ! -x "$venv/bin/python" ]]; then
        mkdir -p "$PWD/.cache"
        uv venv --python 3.10 "$venv"
    fi
    uv pip install --python "$venv/bin/python" 'huggingface-hub==0.36.2'
    bash scripts/miniwam.sh fetch
    bash scripts/miniwam.sh encoder

    local libero="$MINIWAM_ROOT/LIBERO" staged
    if [[ ! -e "$libero" ]]; then
        staged="$(mktemp -d "$MINIWAM_ROOT/.libero-source.XXXXXX")"
        trap 'rm -rf -- "$staged"' EXIT
        git init -q "$staged"
        git -C "$staged" fetch --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$MINIWAM_LIBERO_COMMIT"
        git -C "$staged" checkout --detach FETCH_HEAD
        mv -T "$staged" "$libero"
        trap - EXIT
    fi
    if [[ "$(git -C "$libero" rev-parse --show-toplevel 2>/dev/null)" != "$libero" ]] ||
       [[ "$(git -C "$libero" rev-parse HEAD)" != "$MINIWAM_LIBERO_COMMIT" ]]; then
        printf 'Expected pinned LIBERO checkout at %s.\n' "$libero" >&2
        exit 1
    fi

    uv pip install --python "$venv/bin/python" --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match -e "$MINIWAM_ROOT[libero]" \
        'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128' 'scipy==1.13.1' 'imageio-ffmpeg==0.6.0'
    check_gpu
)

mode="${1:-}"
output="$(realpath -m "${2:-runs/miniwam-colab}")"
case "$mode" in
    setup) setup; exit ;;
    smoke) export TASK_IDS=0; trials=1; steps=(20) ;;
    pilot) export TASK_IDS="${TASK_IDS:-0 7}"; trials="${TRIALS:-1}"; steps=(20 10) ;;
    sweep) export TASK_IDS="${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}"; trials="${TRIALS:-3}"; steps=(20 10) ;;
    *)
        printf 'Usage: %s {setup|smoke|pilot|sweep} [OUTPUT_DIR]\n' "${0##*/}" >&2
        exit 2
        ;;
esac

if [[ ! -x "$MINIWAM_PYTHON" ]]; then
    printf 'Run %s setup first.\n' "${0##*/}" >&2
    exit 1
fi
check_gpu
start=$SECONDS
for count in "${steps[@]}"; do
    printf '\nMiniWAM %s: %s denoising steps, k=10, %s trial(s) per task\n' "$mode" "$count" "$trials"
    bash scripts/sweep_libero.sh miniwam libero_object "$count" 10 none "$trials" "$output/$mode/steps-$count"
    python3 scripts/summarize_miniwam.py "$output/$mode"
done
printf '\n%s finished in %s seconds on this invocation. Results: %s/%s\n' "$mode" "$((SECONDS - start))" "$output" "$mode"
