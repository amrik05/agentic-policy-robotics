#!/usr/bin/env bash
set -euo pipefail
umask 077
project=$1
variant=$2
steps=$3
last_seed=${4:-5}
suite=${5:-libero_object_swap}
task=${6:-2}

root="$project/runs/rpent-paper-$SLURM_JOB_ID"
source="$project/releases/RPent-e63e22a"
venv="$project/envs/rpent-e63e22a"
py="$venv/bin/python"
models="$project/checkpoints/rpent-e63e22a"
mkdir -p "$root/matplotlib" "$root/config"
cd "$source"
export PYTHONPATH="$source" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export LIBERO_CONFIG_PATH="$root/config"
case "$suite" in
    libero_object_swap) perturbation=swap ;;
    libero_object_task) perturbation=task ;;
    *) echo "Unsupported suite: $suite"; exit 2 ;;
esac
export LIBERO_TYPE=pro LIBERO_PERTURBATION="$perturbation" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MPLCONFIGDIR="$root/matplotlib" HF_HOME="$project/cache/hf-rpent"
export OPENPI_DATA_HOME="$project/cache/openpi-rpent"
export SAM3_CHECKPOINT_PATH="$models/sam3/sam3.pt"
export PI05_CHECKPOINT_PATH="$models/pi05"
printf 'job=%s node=%s commit=%s CUDA_VISIBLE_DEVICES=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
"$py" - <<'PY'
import sysconfig
from pathlib import Path
macro = Path(sysconfig.get_path("purelib")) / "robosuite" / "macros_private.py"
if macro.parent.is_dir() and not macro.exists():
    macro.write_text("from robosuite import macros as _macros\n_macros.FILE_LOGGING_LEVEL = None\n")
PY

env_pid=
vla_pid=
sam_pid=
cleanup() {
  for pid in "$env_pid" "$vla_pid" "$sam_pid"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
  done
}
trap cleanup EXIT

case "$variant" in
    smolvla-*)
        worker_py="$project/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b/.venv/bin/python"
        checkpoint="$project/runs/full-high-noise/$variant/checkpoints/080000/pretrained_model"
        export HF_HOME="$project/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b/.cache/huggingface"
        ;;
    miniwam-*)
        worker_py="$project/envs/miniwam-15bac36/bin/python"
        checkpoint="$project/runs/full-high-noise/$variant/step_005000"
        export HF_HUB_CACHE="$project/private-hf-hub"
        export HF_HUB_OFFLINE=1
        ;;
    *) exit 2 ;;
esac

family="${variant%%-*}"
"$py" "$project/adapters/rpc_bridge.py" "$worker_py" "$project/adapters/${family}_worker.py" "$checkpoint" "$steps" 5 >"$root/pi05.log" 2>&1 &
vla_pid=$!
"$py" -m components.models.sam3.server --port 0 >"$root/sam3.log" 2>&1 &
sam_pid=$!

for ((seed=1; seed<=last_seed; seed++)); do
  episode="$root/seed-$(printf '%02d' "$seed")"
  mkdir "$episode"
  "$py" -m components.sim.libero.env_server --suite "$suite" --task "$task" --seed "$seed"     --max-episode-steps 10000 --port 0 >"$episode/env.log" 2>&1 &
  env_pid=$!
  for poll in {1..180}; do
    if ! kill -0 "$env_pid" "$sam_pid" "$vla_pid" 2>/dev/null; then
      tail -n 45 "$episode/env.log" "$root/pi05.log" "$root/sam3.log"
      exit 1
    fi
    if grep -q '^RPC server listening on' "$episode/env.log" &&
       grep -q '^RPC server listening on' "$root/pi05.log" &&
       grep -q '^RPC server listening on' "$root/sam3.log"; then
      awk '/^RPC server listening on/{print FILENAME, $NF}' "$episode/env.log" "$root/pi05.log" "$root/sam3.log" >"$episode/endpoints.tmp"
      mv "$episode/endpoints.tmp" "$episode/endpoints.txt"
      printf 'seed=%s ready\n' "$seed"
      break
    fi
    sleep 5
  done
  test -s "$episode/endpoints.txt"
  while [[ ! -e "$episode/client-done" ]]; do
    kill -0 "$env_pid" "$sam_pid" "$vla_pid"
    sleep 3
  done
  kill "$env_pid" 2>/dev/null || true
  wait "$env_pid" 2>/dev/null || true
  env_pid=
done
