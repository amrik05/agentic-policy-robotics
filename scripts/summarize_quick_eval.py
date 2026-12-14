"""Write one row per finished episode using the existing pilot CSV schema."""

import csv
import json
import sys
from pathlib import Path

from summarize_miniwam import wilson


def main(model, root, expected, task_ids):
    rows = []
    for config_dir in sorted(root.glob("steps-*")):
        steps = int(config_dir.name.removeprefix("steps-"))
        config_rows = []
        for task in task_ids:
            log = config_dir / f"task-{task}.log"
            lines = log.read_text().splitlines()
            prefix = f"{model.upper()}_PROFILE "
            profile = json.loads(next(line[len(prefix):] for line in lines if line.startswith(prefix)))
            if model == "smolvla":
                summary = json.loads((config_dir / f"task-{task}/eval_info.json").read_text())
                trials = next(case["metrics"]["successes"] for case in summary["per_task"] if case["task_id"] == task)
            else:
                summary = json.loads((config_dir / f"libero_object/task_{task}/summary.json").read_text())
                trials = [trial["success"] for trial in sorted(summary["trials"], key=lambda item: item["trial_idx"])]
            if len(trials) != expected:
                raise ValueError(f"Expected {expected} trials for task {task}, got {len(trials)}")
            for start, success in enumerate(trials):
                episodes = profile.get("episodes", {} if model == "miniwam" else [])
                episode = (episodes.get(str(start)) if model == "miniwam"
                           else episodes[start] if start < len(episodes) else None)
                timing = episode if episode is not None else profile
                config_rows.append({
                    "policy": model, "denoising_steps": steps, "k": 10, "action_ffn_quant": "none",
                    "suite": "libero_object", "task_id": task, "init_state_index": start, "success": int(success),
                    "episode_steps": timing.get("steps"),
                    "episode_wall_seconds": timing.get("wall_seconds"),
                    "prediction_count": timing.get("prediction_count"),
                    "first_prediction_ms": timing.get("first_prediction_ms"),
                    "prediction_median_ms": timing.get("median_prediction_ms_after_first"),
                    "prediction_p95_ms": timing.get("p95_prediction_ms_after_first"),
                    "profile_scope": "episode; peak VRAM is task-level" if episode is not None else "task-level only",
                    "peak_torch_allocated_mib": profile.get("peak_torch_allocated_mib"),
                    "peak_torch_reserved_mib": profile.get("peak_torch_reserved_mib"),
                    "gpu": profile.get("gpu"),
                    "env_seed": start if model == "smolvla" else 0,
                    "policy_seed": 0 if model == "smolvla" else 42,
                })
        rows.extend(config_rows)
        count = len(config_rows)
        successes = sum(row["success"] for row in config_rows)
        low, high = wilson(successes, count)
        print(f"{steps} steps: {successes}/{count} successes, 95% Wilson CI {low:.1%}–{high:.1%}")
    csv_path = root / "episodes.csv"
    temporary = root / "episodes.csv.tmp"
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)


if __name__ == "__main__":
    policy, path, expected, *tasks = sys.argv[1:]
    main(policy, Path(path), int(expected), [int(task) for task in tasks])
