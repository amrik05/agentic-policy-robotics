#!/usr/bin/env bash
set -euo pipefail
umask 077
project=$1
run="$project/runs/rpent-smoke-$SLURM_JOB_ID"
mkdir -p "$run/home" "$run/config" "$run/matplotlib"
venv="$project/envs/rpent-e63e22a"
py="$venv/bin/python"
export HF_HOME="$project/cache/hf-rpent"
export OPENPI_DATA_HOME="$project/cache/openpi-rpent"
export LIBERO_CONFIG_PATH="$run/config" LIBERO_TYPE=pro LIBERO_PERTURBATION=swap
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLCONFIGDIR="$run/matplotlib"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export SAM3_CHECKPOINT_PATH="$project/checkpoints/rpent-e63e22a/sam3/sam3.pt"
export PI05_CHECKPOINT_PATH="$project/checkpoints/rpent-e63e22a/pi05"
printf 'job=%s node=%s run=%s CUDA_VISIBLE_DEVICES=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$run" "$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
cd "$project/releases/RPent-e63e22a"
test -s "$SAM3_CHECKPOINT_PATH"
test -s "$PI05_CHECKPOINT_PATH/model.safetensors"
"$py" - <<'PY'
import sysconfig
from pathlib import Path
macro = Path(sysconfig.get_path("purelib")) / "robosuite" / "macros_private.py"
if macro.parent.is_dir() and not macro.exists():
    macro.write_text("from robosuite import macros as _macros\n_macros.FILE_LOGGING_LEVEL = None\n")
PY
pids=()
cleanup() { if (( ${#pids[@]} )); then kill "${pids[@]}" 2>/dev/null || true; fi; }
trap cleanup EXIT
"$py" -m components.sim.libero.env_server --suite libero_object_swap --task 2 --seed 0 --max-episode-steps 350 --port 0 >"$run/env.log" 2>&1 &
pids+=("$!")
"$py" -m components.models.openpi.server --embodiment libero --port 0 >"$run/pi05.log" 2>&1 &
pids+=("$!")
"$py" -m components.models.sam3.server --port 0 >"$run/sam3.log" 2>&1 &
pids+=("$!")
for attempt in $(seq 1 120); do
  for index in "${!pids[@]}"; do
    if ! kill -0 "${pids[$index]}" 2>/dev/null; then
      cat "$run/"*.log
      exit 1
    fi
  done
  if grep -q 'RPC server listening on' "$run/env.log" && grep -q 'RPC server listening on' "$run/pi05.log" && grep -q 'RPC server listening on' "$run/sam3.log"; then
    awk '/^RPC server listening on/{print FILENAME, $NF}' "$run/env.log" "$run/pi05.log" "$run/sam3.log" | tee "$run/endpoints.txt"
    break
  fi
  sleep 5
done
test -s "$run/endpoints.txt"
wait -n "${pids[@]}"
