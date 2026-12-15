"""Summarize the ten prespecified seeds from RPent's native episode observations."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def row(root, seed):
    episode = root / f"seed-{seed:02d}"
    states = read_json(episode / "states.json").get("steps", [])
    transcript = read_json(episode / f"transcript_object_swap_t2_s{seed}.json")
    status = read_json(episode / "status.json")
    results = read_json(episode / "result.json")
    picks = [step["result"] for step in states
             if (step.get("result") or {}).get("name") in {"pick", "pi0_pick", "pi0_doubled"}]
    valid = bool(states and transcript and status.get("valid") is True)
    trajectories = list((episode / "trajectories").glob("*/actions.jsonl"))
    with_actions = len(trajectories) == 1
    grasped = any(pick.get("success") is True for pick in picks)
    task_success = results.get("environment_success", states[-1].get("terminated")) if valid else None
    releases = sum((step.get("result") or {}).get("name") == "release" for step in states)
    return {
        "suite": "libero_object_swap",
        "task": 2,
        "seed": seed,
        "valid": valid,
        "task_success": task_success,
        "pick_reported_success": grasped if valid else None,
        "reported_pick_success_task_failed": grasped and not task_success if valid else None,
        "release_calls": releases if valid else None,
        "env_actions": len(trajectories[0].read_text().splitlines()) if valid and with_actions else None,
        "pick_calls": len(picks) if valid else None,
        "chunks_used": sum(pick.get("chunks_used", 0) for pick in picks) if valid else None,
        "wall_clock_s": transcript.get("elapsed_s"),
        "planner_tool_calls": transcript.get("stats", {}).get("tool_calls"),
        "input_tokens": transcript.get("stats", {}).get("total_input_tokens"),
        "cached_input_tokens": transcript.get("stats", {}).get("total_cached_input_tokens"),
        "output_tokens": transcript.get("stats", {}).get("total_output_tokens"),
        "stop_reason": status.get("stop_reason"),
    }


def wilson(successes, n):
    proportion = successes / n
    z = 1.959963984540054
    scale = 1 + z**2 / n
    center = (proportion + z**2 / (2 * n)) / scale
    radius = z * math.sqrt(proportion * (1 - proportion) / n + z**2 / (4 * n**2)) / scale
    return max(center - radius, 0), min(center + radius, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = [row(args.run, seed) for seed in range(1, 11)]
    with (args.run / "summary.csv").open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=rows[0])
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    valid = [row for row in rows if row["valid"]]
    print(f"Valid episodes: {len(valid)}/10")
    if valid:
        for key in ("task_success", "pick_reported_success"):
            successes = sum(row[key] is True for row in valid)
            lo, hi = wilson(successes, len(valid))
            print(f"{key}: {successes}/{len(valid)} (95% Wilson {lo:.1%} to {hi:.1%})")


if __name__ == "__main__":
    main()
