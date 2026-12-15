"""Stream completed experiment metrics and metadata without copying weights or rollout video."""

import sys
import tarfile
from pathlib import Path

root = Path(sys.argv[1])
train_root = root / "runs/full-high-noise"
eval_root = root / "evals/full-high-noise-object-v1"
training_logs = root / "logs/full-high-noise"
eval_logs = root / "logs/full-high-noise-eval"

with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
    def add(path, name=None):
        if path.is_file():
            archive.add(path, arcname=name or str(path.relative_to(root)), recursive=False)

    for directory in (training_logs, eval_logs):
        for filename in ("jobs.tsv", "initial-jobs.tsv", "source_commit"):
            add(directory / filename)
        for logfile in sorted(directory.glob("*.log")):
            add(logfile)

    names = ("smolvla-control", "smolvla-shift5", "smolvla-shift8", "miniwam-control", "miniwam-shift8")
    for name in names:
        run = train_root / name
        for filename in ("training_metrics.jsonl", "throughput.json"):
            add(run / filename)
        checkpoint = (run / "checkpoints/080000/pretrained_model" if name.startswith("smolvla")
                      else run / "step_005000")
        for filename in ("config.json", "schedule.json", "config.yaml", "metadata.json", "statistics.json"):
            add(checkpoint / filename)

        results = eval_root / name
        for filename in ("episodes.csv", "checkpoint.txt"):
            add(results / filename)
        for pattern in ("steps-*/recipe.txt", "steps-*/task-*.log", "steps-*/task-*/eval_info.json",
                        "steps-*/libero_object/task_*/summary.json"):
            for available in sorted(results.glob(pattern)):
                add(available)
