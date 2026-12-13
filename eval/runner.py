"""Run a YAML sweep with the existing policy environments and shell evaluator."""

import argparse
import os
import re
import shlex
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sweep = yaml.safe_load(args.sweep.read_text())
    protocol = yaml.safe_load((ROOT / "eval/protocol.yaml").read_text())
    if sweep["protocol"] != protocol["version"]:
        parser.error("Sweep protocol version does not match eval/protocol.yaml")
    output = (args.output or ROOT / "runs" / args.sweep.stem).resolve()
    env = {**os.environ, "TASK_IDS": " ".join(map(str, protocol["task_ids"])),
           "EVAL_ENV_SEED": str(protocol["seeds"]["env"]),
           "EVAL_POLICY_SEED": str(protocol["seeds"][sweep["policy"]])}
    used = set()
    for case in sweep["configurations"]:
        name = case["name"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name in used:
            parser.error(f"Invalid or duplicate configuration name: {name}")
        used.add(name)
        cmd = ["bash", "scripts/sweep_libero.sh", sweep["policy"], protocol["suite"],
               str(case["denoising_steps"]), str(protocol["k"]), case["quant"],
               str(protocol["trials"]), str(output / name)]
        print(f"TASK_IDS={shlex.quote(env['TASK_IDS'])} EVAL_ENV_SEED={env['EVAL_ENV_SEED']} "
              f"EVAL_POLICY_SEED={env['EVAL_POLICY_SEED']} {shlex.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
