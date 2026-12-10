#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

suite="${1:-libero_object}"
output="${2:-runs/smoke}"
if [[ $# -ge 2 ]]; then shift 2; elif [[ $# -eq 1 ]]; then shift; fi
venv="${VENV_DIR:-$PWD/.venv}"
checkpoint="${SMOLVLA_POLICY_PATH:-$PWD/.cache/checkpoint}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export LIBERO_CONFIG_PATH="$PWD/.cache/libero-config"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="$MUJOCO_GL"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
"$venv/bin/python" scripts/configure_libero.py "${LIBERO_ASSETS_PATH:-$PWD/.cache/libero-assets}"
if [[ -r /usr/lib/wsl/lib/libcuda.so.1 ]]; then
    shopt -s nullglob
    wsl_compilers=(/usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1)
    if [[ ${#wsl_compilers[@]} == 1 ]]; then
        driver_dir="${wsl_compilers[0]%/*}"
        export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$driver_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi

exec "$venv/bin/python" scripts/profile_smolvla.py \
    --policy.path="$checkpoint" --policy.device=cuda --policy.use_amp=false \
    --policy.n_action_steps=5 --policy.num_steps=10 \
    --env.type=libero --env.task="$suite" --env.control_mode=relative --env.init_states=true \
    --env.observation_height=256 --env.observation_width=256 --env.max_parallel_tasks=1 \
    '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
    --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir="$output" "$@"
