"""Summarize only starts available for every schedule at a given denoising count."""

import argparse
import csv
import json
from collections import defaultdict
from math import sqrt
from pathlib import PurePosixPath
import tarfile


def wilson(successes, trials):
    z = 1.95996398454005
    fraction = successes / trials
    scale = 1 + z**2 / trials
    center = (fraction + z**2 / (2 * trials)) / scale
    half = z * sqrt(fraction * (1 - fraction) / trials + z**2 / (4 * trials**2)) / scale
    return max(0.0, center - half), min(1.0, center + half)


def collect(archive_path):
    trials = defaultdict(dict)
    with tarfile.open(archive_path) as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if parts[:2] != ("evals", "full-high-noise-object-v1"):
                continue
            run, steps = parts[2:4]
            if parts[-1] == "eval_info.json":
                payload = json.load(archive.extractfile(member))
                case, = payload["per_task"]
                outcomes = enumerate(case["metrics"]["successes"])
                task = case["task_id"]
            elif parts[-1] == "summary.json":
                payload = json.load(archive.extractfile(member))
                outcomes = ((item["trial_idx"], item["success"]) for item in payload["trials"])
                task = payload["task_id"]
            else:
                continue
            outcomes = dict(outcomes)
            # A resumed task can leave a summary while some starts are still pending.
            if set(outcomes) != set(range(5)):
                continue
            key = (run, int(steps.removeprefix("steps-")))
            trials[key].update({(task, start): bool(success) for start, success in outcomes.items()})
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("csv")
    args = parser.parse_args()
    trials = collect(args.archive)
    with open(args.csv, "w", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(("run", "denoising_steps", "status", "matched_starts", "successes", "wilson95_low", "wilson95_high"))
        for model, schedules, levels in (
            ("smolvla", ("control", "shift5", "shift8"), (10, 5, 1)),
            ("miniwam", ("control", "shift8"), (20, 10, 5, 1)),
        ):
            for steps in levels:
                runs = [f"{model}-{schedule}" for schedule in schedules]
                common = set.intersection(*(set(trials[name, steps]) for name in runs))
                if common:
                    status = "complete" if len(common) == 50 else "partial"
                    for name in runs:
                        successes = sum(trials[name, steps][start] for start in common)
                        low, high = wilson(successes, len(common))
                        table.writerow((name, steps, status, len(common), successes, f"{low:.4f}", f"{high:.4f}"))


if __name__ == "__main__":
    main()
