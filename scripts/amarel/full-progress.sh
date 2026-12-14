#!/usr/bin/env bash
set -euo pipefail

p="${1:?Pass the absolute Amarel project path}"
logs="$p/logs/full-high-noise"
manifest="$logs/jobs.tsv"
if [[ ! -s "$manifest" ]]; then
    printf 'Full sweep has no recorded jobs.\n'
    exit 0
fi

date
cat "$manifest"
ids="$(cut -f2 "$manifest" | paste -sd, -)"
squeue -j "$ids" -o '%i %j %t %M %l %R'
sacct -X -j "$ids" -n -P -o JobID,State,ExitCode,Elapsed,NodeList

python3 - "$p" "$manifest" <<'PY'
import json
import sys
from pathlib import Path

project, manifest = map(Path, sys.argv[1:])
for name, job in (line.split() for line in manifest.read_text().splitlines()):
    print(f"\n{name} ({job})")
    metrics = project / "runs/full-high-noise" / name / "training_metrics.jsonl"
    log = manifest.parent / f"{name}-{job}.log"
    update = None
    if metrics.is_file():
        with metrics.open("rb") as f:
            f.seek(max(0, metrics.stat().st_size - 8192))
            for line in reversed(f.read().splitlines()):
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if row.get("event") == "update":
                    update = row
                    break
    if update is not None:
        losses = update["losses"]
        loss = losses.get("total", losses.get("loss_total", "nonfinite"))
        print(f"update={update['step']} loss={loss} LR={update['lr']:.3g} "
              f"peak_reserved={update['peak_reserved_mib']:.0f} MiB")
    elif log.is_file():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 4096))
            for line in f.read().decode("utf-8", "replace").splitlines()[-3:]:
                print(line[:240])
PY
