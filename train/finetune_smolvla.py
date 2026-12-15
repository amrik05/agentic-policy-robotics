"""Warm-start LeRobot SmolVLA with a repo-local training-time schedule patch."""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from train.finetune_miniwam import code_revision
from train.metrics import TrainingMetrics
from train.schedule_shift import smolvla_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", choices=("control", "shift5", "shift8"))
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--mamba-study", choices=("dense", "mamba"),
                        help="Use the matched 16-layer, stock-noise Mamba study recipe")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--global-batch", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--resume", type=Path, help="Path to a checkpoint's pretrained_model directory")
    parser.add_argument("--overfit-one-batch", action="store_true")
    args = parser.parse_args()
    study = args.mamba_study is not None
    planned_updates, warmup, learning_rate = (30000, 1000, 1e-4) if study else (10000, 500, 3e-5)
    if args.steps is None:
        args.steps = planned_updates
    if study and (args.schedule != "control" or args.global_batch != 64):
        parser.error("The Mamba study uses the stock Beta schedule and global batch 64")
    if study:
        config = json.loads((args.parent / "config.json").read_text())
        if config["num_vlm_layers"] != 16 or tuple(config["resize_imgs_with_padding"]) != (512, 512):
            parser.error("The Mamba study requires the released 16-layer SmolVLA with 512px preprocessing")
        if (args.parent / "mamba.json").exists():
            parser.error("Pass the dense released parent and specify trained weights with --resume")
    if min(args.steps, args.batch, args.global_batch, args.save_every) <= 0 or args.global_batch % args.batch:
        parser.error("Use positive counts and a microbatch that divides the global batch")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This launcher is for single-GPU jobs")
    if args.overfit_one_batch and args.resume:
        parser.error("Use the normal data stream for the resume smoke")

    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
    from lerobot.scripts import lerobot_train

    schedule = smolvla_schedule(args.schedule)
    grad_accum = args.global_batch // args.batch
    record = {
        **asdict(schedule), "schedule": args.schedule,
        "parent": ("lerobot/smolvla_libero@1611e7bf8e0769ca05e39c7604fdee32a96dd82d" if study else
                   "HuggingFaceVLA/smolvla_libero@6721902bc4d61e50a3bfdb11dfb4cb626f05d102"),
        "git_commit": code_revision(), "learning_rate": learning_rate,
        "overfit_one_batch": args.overfit_one_batch,
        "microbatch": args.batch, "global_batch": args.global_batch,
        "gradient_accumulation": grad_accum,
    }
    policy_factory = nullcontext()
    if study:
        record.update(architecture=args.mamba_study, planned_updates=planned_updates, warmup_updates=warmup)
    if args.mamba_study == "mamba":
        from train.mamba_smolvla import use_mamba_policy

        policy_factory = use_mamba_policy()
    original_save = lerobot_train.save_checkpoint
    original_update = lerobot_train.update_policy
    original_optimizer = lerobot_train.make_optimizer_and_scheduler
    batch_cache = None

    def save_checkpoint(**kwargs):
        original_save(**kwargs)
        destination = kwargs["checkpoint_dir"] / "pretrained_model" / "schedule.json"
        microstep = kwargs["step"]
        destination.write_text(json.dumps({
            **record, "step": microstep // grad_accum, "microstep": microstep,
        }, indent=2) + "\n")

    def make_optimizer_and_scheduler(config, policy):
        # LeRobot counts data-loader microsteps. LR advances on optimizer updates.
        scheduler_config = copy(config)
        scheduler_config.steps = planned_updates
        return original_optimizer(scheduler_config, policy)

    def update_policy(metrics, policy, batch, *positional, **kwargs):
        nonlocal batch_cache
        if args.overfit_one_batch:
            if batch_cache is None:
                batch_cache = batch
            batch = batch_cache
        optimizer = positional[0]
        # LeRobot advances its scheduler on microbatches by default. Match the
        # experiment's warmup and decay units to accumulated optimizer updates.
        kwargs["lr_scheduler"].step_with_optimizer = True
        lr = optimizer.param_groups[0]["lr"]
        tracker, details = original_update(metrics, policy, batch, *positional, **kwargs)
        losses = {"total": tracker.loss.val}
        losses.update({key: value for key, value in (details or {}).items()
                       if key != "total" and "loss" in key and isinstance(value, (float, int))})
        run_metrics.observe(losses)
        if kwargs["accelerator"].sync_gradients:
            run_metrics.log_update(lr=lr, grad_norm=tracker.grad_norm.val)
        return tracker, details

    start_step = 0
    if args.resume:
        saved = json.loads((args.resume / "schedule.json").read_text())
        start_step = saved.pop("step")
        microstep = saved.pop("microstep")
        state_dir = args.resume.parent / "training_state"
        trainer_step = json.loads((state_dir / "training_step.json").read_text())["step"]
        scheduler_step = json.loads((state_dir / "scheduler_state.json").read_text())["last_epoch"]
        if trainer_step != microstep or microstep != start_step * grad_accum or scheduler_step != start_step:
            parser.error("Checkpoint trainer, scheduler, and optimizer update counts disagree")
        if saved != record:
            parser.error("Resume requires the same schedule, architecture, and source commit")
        if (args.resume / "mamba.json").is_file() != (args.mamba_study == "mamba"):
            parser.error("Checkpoint mixer metadata disagrees with the selected architecture")
        flags = [f"--config_path={args.resume / 'train_config.json'}", "--resume=true",
                 f"--output_dir={args.output}", f"--steps={args.steps * grad_accum}",
                 f"--save_freq={args.save_every * grad_accum}"]
    else:
        if not (args.parent / "model.safetensors").is_file():
            parser.error("Expected the released HuggingFaceVLA SmolVLA checkpoint directory")
        flags = [
            f"--policy.path={args.parent}", f"--output_dir={args.output}",
            "--dataset.repo_id=lerobot/libero",
            "--dataset.revision=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4",
            "--dataset.video_backend=pyav", "--policy.device=cuda",
            "--policy.freeze_vision_encoder=true", "--policy.train_expert_only=true",
            f"--policy.train_state_proj={str(not study).lower()}", "--policy.push_to_hub=false",
            f"--policy.optimizer_lr={learning_rate}", f"--policy.scheduler_warmup_steps={warmup}",
            f"--policy.scheduler_decay_steps={planned_updates}", "--accelerator.mixed_precision=bf16",
            f"--batch_size={args.batch}",
            f"--accelerator.gradient_accumulation.steps={grad_accum}",
            "--seed=42", f"--steps={args.steps * grad_accum}", f"--log_freq={10 * grad_accum}",
            f"--save_freq={args.save_every * grad_accum}", "--env_eval_freq=0",
        ]
        if study:
            flags.extend([
                "--policy.optimizer_betas=[0.9,0.95]", "--policy.scheduler_decay_lr=2.5e-6",
                '--rename_map={"observation.images.image":"observation.images.camera1",'
                '"observation.images.image2":"observation.images.camera2"}',
            ])
        if args.dataset_root:
            flags.append(f"--dataset.root={args.dataset_root}")

    run_metrics = TrainingMetrics(args.output, start_step, "smolvla", record)
    started = perf_counter()
    with (policy_factory, patch.object(sys, "argv", [sys.argv[0], *flags]),
          patch.object(VLAFlowMatching, "sample_time", schedule.smolvla_sampler()),
          patch.object(lerobot_train, "make_optimizer_and_scheduler", make_optimizer_and_scheduler),
          patch.object(lerobot_train, "save_checkpoint", save_checkpoint),
          patch.object(lerobot_train, "update_policy", update_policy)):
        lerobot_train.main()
    final_checkpoint = args.output / "checkpoints/last/pretrained_model/schedule.json"
    end_step = json.loads(final_checkpoint.read_text())["step"]
    seconds = perf_counter() - started
    timing = {"start_update": start_step, "end_update": end_step, "wall_seconds": seconds,
              "updates_per_second": (end_step - start_step) / seconds}
    (args.output / "throughput.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
