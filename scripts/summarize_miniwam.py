"""Collate completed MiniWAM trials from one Colab run directory."""

import argparse
import csv
import json
import math
from pathlib import Path


def wilson(successes, count):
    z = 1.959963984540054
    p = successes / count
    scale = 1 + z**2 / count
    center = (p + z**2 / (2 * count)) / scale
    radius = z * math.sqrt(p * (1 - p) / count + z**2 / (4 * count**2)) / scale
    return max(0, center - radius), min(1, center + radius)


def summarize(root):
    rows = []
    for path in sorted(root.glob("steps-*/libero_object/task_*/summary.json")):
        summary = json.loads(path.read_text())
        protocol = summary["evaluation_protocol"]
        for trial in summary["trials"]:
            rows.append({
                "denoising_steps": protocol["num_inference_steps"],
                "k": protocol["replan_steps"],
                "suite": summary["task_suite_name"],
                "task": summary["task_id"],
                "init_state_index": trial["trial_idx"],
                "success": int(trial["success"]),
                "policy_seed": protocol["policy_seed"],
                "env_seed": protocol["env_seed"],
            })
    if not rows:
        raise SystemExit(f"No completed task summaries in {root}")
    rows.sort(key=lambda row: (row["denoising_steps"], row["task"], row["init_state_index"]))
    output = root / "episodes.csv"
    temporary = root / "episodes.csv.tmp"
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    for steps in sorted({row["denoising_steps"] for row in rows}, reverse=True):
        group = [row for row in rows if row["denoising_steps"] == steps]
        successes = sum(row["success"] for row in group)
        lower, upper = wilson(successes, len(group))
        print(f"{steps} steps: {successes}/{len(group)} successful, Wilson 95% CI {lower:.1%} to {upper:.1%}")
    print(f"Episode CSV: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)
