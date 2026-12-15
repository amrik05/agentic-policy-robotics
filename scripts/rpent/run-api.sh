#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
ctl=$1
job=$2
run=$3
first_seed=${4:-1}
last_seed=${5:-10}
mkdir -p "$run"
run=$(realpath "$run")
project=/scratch/aak301/agentic-policy-robotics
remote_run="$project/runs/rpent-paper-$job"
remote_py="$project/envs/rpent-e63e22a/bin/python"
venv="$root/work/libero-pro-sources/rpent-planner-venv"
memory=$(<work/rpent-paper/astra-memory.txt)
export HF_HUB_OFFLINE=1
unset CODEX_API_KEY CODEX_BASE_URL CODEX_ACCESS_TOKEN CODEX_SERVICE_TIER
export OPENAI_API_KEY="$(cat "$HOME/.config/rpent/openai.key")"

relay=
cleanup() { if [[ -n "$relay" ]]; then kill "$relay" 2>/dev/null || true; fi; }
trap cleanup EXIT
printf 'Local results: %s\n' "$run"
for ((seed=first_seed; seed<=last_seed; seed++)); do
  label=$(printf 'seed-%02d' "$seed")
  episode="$run/$label"
  remote_episode="$remote_run/$label"
  mkdir -p "$episode"
  rm -f "$episode/relay-endpoints.json"
  ssh -T -S "$ctl" -o BatchMode=yes aak301@amarel.rutgers.edu     "for attempt in \$(seq 1 120); do
       if test -s '$remote_episode/endpoints.txt'; then exit 0; fi
       state=\$(sacct -X -n -j '$job' -o State | tr -d '[:space:]')
       case \$state in FAILED*|CANCELLED*|TIMEOUT*|COMPLETED*) exit 1;; esac
       sleep 5
     done; exit 1"
  python3 "$root/work/rpent-smoke/relay.py" laptop "$episode/relay-endpoints.json"     ssh -T -S "$ctl" -o BatchMode=yes aak301@amarel.rutgers.edu     srun --jobid "$job" --overlap --nodes=1 --ntasks=1 --cpus-per-task=1 --exact     "$remote_py" "$project/bin/rpent-relay.py" compute "$remote_episode/endpoints.txt"     >"$episode/relay.log" 2>&1 &
  relay=$!
  for _ in $(seq 1 40); do
    [[ -s "$episode/relay-endpoints.json" ]] && break
    if ! kill -0 "$relay" 2>/dev/null; then cat "$episode/relay.log"; exit 1; fi
    sleep 1
  done
  test -s "$episode/relay-endpoints.json"
  mapfile -t urls < <(python3 -c 'import json,sys; u=json.load(open(sys.argv[1])); print(u["env"],u["pi05"],u["sam3"],sep="\n")' "$episode/relay-endpoints.json")
  printf '%s %s started\n' "$(date -Is)" "$label"
  rc=0
  "$venv/bin/rpent" --robot libero --libero-type pro --suite libero_object_swap --task 2     --seed "$seed" --max-episode-steps 10000 --planner api --model openai:gpt-5.5     --reasoning-effort low  --max-turns 100 --planner-timeout-s 5000     --env-endpoint "${urls[0]}" --am-endpoint "${urls[1]}" --sam3-endpoint "${urls[2]}"     --memory-profile hf --memory-version GPT_6_astra_low --memory-repo "RLinf/RPent-memory@$memory"     --output-dir "$episode" --record-trajectory >"$episode/console.log" 2>&1 || rc=$?
  cleanup
  wait "$relay" 2>/dev/null || true
  relay=
  if python3 - "$episode" "$rc" <<'PY'
import json
from pathlib import Path
import sys
episode = Path(sys.argv[1])
status = int(sys.argv[2])
result_path = episode / "result.json"
result = json.loads(result_path.read_text()) if result_path.exists() else {}
valid = status == 0 and result.get("valid") is True and result.get("environment_result_available") is True
record = {"valid": valid, "stop_reason": result.get("termination_reason"), "exit_code": status}
(episode / "status.json").write_text(json.dumps(record) + "\n")
print(f"{episode.name}: success={result.get('environment_success')} valid={valid} stop={record['stop_reason']}")
raise SystemExit(0 if valid else 1)
PY
  then
    ssh -T -S "$ctl" -o BatchMode=yes aak301@amarel.rutgers.edu "touch '$remote_episode/client-done'"
    python3 "$root/work/rpent-paper/summarize.py" "$run"
  else
    tail -n 35 "$episode/console.log"
    exit 1
  fi
done
