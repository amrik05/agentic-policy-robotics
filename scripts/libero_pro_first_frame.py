"""Save the first RLinf LIBERO-Pro observation for an explicit benchmark cell."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

CELLS = {"Object-T": "task", "Object-S": "swap"}
PERTURBATIONS = ("lan", "object", "swap", "task")
SUITE = "libero_object"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=[SUITE])
    parser.add_argument("--cell", required=True, choices=CELLS)
    parser.add_argument("--perturbation", required=True, choices=PERTURBATIONS)
    parser.add_argument("--task-id", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--trial-id", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if CELLS[args.cell] != args.perturbation:
        parser.error(f"{args.cell} requires perturbation {CELLS[args.cell]}")
    if args.seed < 0 or args.trial_id < 0:
        parser.error("Use nonnegative seeds and trial IDs")

    os.environ["LIBERO_TYPE"] = "pro"
    os.environ["LIBERO_PERTURBATION"] = args.perturbation
    os.environ.pop("LIBERO_SUFFIX", None)

    import torch
    from liberopro.liberopro import get_libero_path
    from omegaconf import OmegaConf
    from PIL import Image
    from rlinf.utils import logging as rlinf_logging

    logging.basicConfig(level=logging.INFO)
    # RLinf's default logger imports its Ray worker even for one standalone env.
    with patch.object(rlinf_logging, "get_logger", lambda: logging.getLogger("rlinf.libero")):
        from rlinf.envs.sim.libero.libero_env import LiberoEnv, _read_bddl_language_and_goal
        from rlinf.envs.sim.libero.utils import get_benchmark_overridden

    suite = get_benchmark_overridden(args.suite)()
    if not 0 <= args.task_id < suite.get_num_tasks():
        parser.error(f"Use a task ID from 0 to {suite.get_num_tasks() - 1}")
    task = suite.get_task(args.task_id)
    trial_counts = [len(suite.get_task_init_states(index)) for index in range(suite.get_num_tasks())]
    if args.trial_id >= trial_counts[args.task_id]:
        parser.error(f"Trial {args.trial_id} exceeds the base task's reset states")
    reset_id = sum(trial_counts[:args.task_id]) + args.trial_id
    cfg = OmegaConf.create({
        "task_suite_name": args.suite,
        "seed": args.seed,
        "group_size": 1,
        "specific_reset_id": reset_id,
        "use_fixed_reset_state_ids": True,
        "use_ordered_reset_state_ids": True,
        "is_eval": True,
        "auto_reset": False,
        "ignore_terminations": False,
        "use_rel_reward": True,
        "reward_coef": 1.0,
        "reset_gripper_open": True,
        "max_episode_steps": 240,
        "video_cfg": {"save_video": False},
        "init_params": {"camera_heights": 256, "camera_widths": 256},
    })
    env = LiberoEnv(cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)
    try:
        params, = env.get_env_fn_params()
        actual = Path(params["bddl_file_name"])
        expected_folder = f"{args.suite}_{args.perturbation}"
        if actual.parent.name != expected_folder:
            raise RuntimeError(f"RLinf selected {actual.parent.name}, expected {expected_folder}")
        init = Path(get_libero_path("init_states")) / expected_folder / task.init_states_file
        count = len(torch.load(init, weights_only=False))
        if args.trial_id >= count:
            raise ValueError(f"Perturbed trial {args.trial_id} exceeds {count} resets in {init}")
        obs, _ = env.reset()
        if (int(env.task_ids[0]), int(env.trial_ids[0])) != (args.task_id, args.trial_id):
            raise RuntimeError("RLinf reset differs from the requested task and trial")
        instruction, = obs["task_descriptions"]
        base = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        base_instruction, _ = _read_bddl_language_and_goal(base)
        perturbed_instruction, goal = _read_bddl_language_and_goal(actual)
        if not instruction or instruction != perturbed_instruction or not base_instruction:
            raise RuntimeError("Expected the selected BDDL instruction")
        same = " ".join(instruction.lower().split()) == " ".join(base_instruction.lower().split())
        if same != (args.cell == "Object-S"):
            raise RuntimeError(f"Unexpected instruction for {args.cell}: {instruction!r}")

        args.output.mkdir(parents=True, exist_ok=True)
        for name, key in (("scene", "main_images"), ("wrist", "wrist_images")):
            rgb = obs[key][0].cpu().numpy()
            if rgb.shape != (256, 256, 3) or str(rgb.dtype) != "uint8":
                raise RuntimeError(f"Unexpected {name} image {rgb.shape}, {rgb.dtype}")
            Image.fromarray(rgb).save(args.output / f"{name}.png")
        record = {
            "suite": args.suite, "cell": args.cell, "perturbation": args.perturbation,
            "task_id": args.task_id, "seed": args.seed, "trial_id": args.trial_id,
            "task_name": task.name, "instruction": instruction, "base_instruction": base_instruction, "goal": goal,
            "bddl": actual.name, "bddl_sha256": hashlib.sha256(actual.read_bytes()).hexdigest(),
            "initial_states": init.name, "init_sha256": hashlib.sha256(init.read_bytes()).hexdigest(),
            "perturbation_folder": expected_folder, "episode_limit": cfg.max_episode_steps,
            "camera_orientation": "RLinf observation (already rotated)",
        }
        (args.output / "first-frame.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    finally:
        env.env.close()


if __name__ == "__main__":
    main()
