"""Write five Slurm job files from measured optimizer updates per second."""

import argparse
import math
import shlex
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True, help="Absolute source checkout path on Amarel")
    parser.add_argument("--outputs", type=Path, required=True, help="Absolute run output root on Amarel")
    parser.add_argument("--jobs", type=Path, required=True, help="Local directory for rendered jobs")
    parser.add_argument("--smolvla-rate", type=float, required=True)
    parser.add_argument("--miniwam-rate", type=float, required=True)
    args = parser.parse_args()
    if not args.release.is_absolute() or not args.outputs.is_absolute():
        parser.error("--release and --outputs must be absolute")
    rates = {"smolvla": args.smolvla_rate, "miniwam": args.miniwam_rate}
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates.values()):
        parser.error("Provide finite, positive measured update rates")
    args.jobs.mkdir(parents=True, exist_ok=True)
    for model, steps, schedules in (
        ("smolvla", 10000, ("control", "shift5", "shift8")),
        ("miniwam", 5000, ("control", "shift8")),
    ):
        minutes = math.ceil(1.5 * steps / rates[model] / 60)
        hours, minutes = divmod(minutes, 60)
        for schedule in schedules:
            name = f"{model}-{schedule}"
            path = args.jobs / f"{name}.sbatch"
            path.write_text(
                "#!/usr/bin/env bash\n"
                f"#SBATCH --job-name={name}\n"
                "#SBATCH --partition=gpu\n"
                "#SBATCH --constraint=adalovelace\n"
                "#SBATCH --gres=gpu:1\n"
                "#SBATCH --cpus-per-task=8\n"
                "#SBATCH --mem=48G\n"
                f"#SBATCH --time={hours:02}:{minutes:02}:00\n"
                "set -euo pipefail\n"
                f"cd {shlex.quote(str(args.release))}\n"
                f"exec bash train/amarel_posttrain.sh {model} {schedule} "
                f"{shlex.quote(str(args.outputs / name))}\n"
            )
            print(path)


if __name__ == "__main__":
    main()
