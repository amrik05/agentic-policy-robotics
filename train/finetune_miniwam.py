"""Warm-start MiniWAM Stage 2 with an action-only training shift."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

from train.metrics import TrainingMetrics
from train.schedule_shift import configure_miniwam_inference, miniwam_train_shift


def code_revision():
    root = Path(__file__).resolve().parents[1]
    marker = root / "SOURCE_COMMIT"
    if marker.is_file():
        return marker.read_text().strip()
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", choices=("control", "shift8"))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--features", required=True, help="Comma-separated Object and Spatial feature folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--action-study", choices=("dense", "mamba"),
                        help="Freeze everything except the action expert in both study arms")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--overfit-one-batch", action="store_true")
    args = parser.parse_args()
    if args.save_every is None:
        args.save_every = 1000 if args.action_study else 2000
    if args.action_study and (args.schedule != "control" or args.global_batch != 256):
        parser.error("The action study uses native shift 5 and global batch 256")
    if min(args.steps, args.batch, args.global_batch, args.save_every) <= 0 or args.global_batch % args.batch:
        parser.error("Use positive counts and a microbatch that divides the global batch")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This launcher is for single-GPU jobs")
    if args.overfit_one_batch and args.resume:
        parser.error("Use the normal data stream for the resume smoke")

    sys.path.insert(0, str(args.upstream.resolve()))
    from miniwam.checkpointing import _statistics_from_json
    from miniwam.protocol import resolve_miniwam_protocol
    from miniwam.statistics import load_statistics_mapping

    spec = importlib.util.spec_from_file_location("miniwam_upstream_train", args.upstream / "scripts/train.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    parent = yaml.safe_load((args.parent / "config.yaml").read_text())
    if parent["stage"] != 2:
        parser.error("Expected a released Stage-2 LIBERO checkpoint")
    released_stats = _statistics_from_json(json.loads((args.parent / "statistics.json").read_text()))
    normalization_fields = {
        "action": ("normalization", "min", "max", "constant_mask"),
        "proprio": ("normalization", "min", "max", "constant_mask", "clip", "representation", "coordinate_frame"),
    }
    for root in args.features.split(","):
        extracted_stats = load_statistics_mapping(Path(root.strip()) / "dataset_statistics.pkl")
        for dataset, stats in extracted_stats.items():
            expected = released_stats[dataset]
            if stats["absolute_action_mask"] != expected["absolute_action_mask"]:
                parser.error(f"Action convention for {dataset} must match the released parent")
            for branch, fields in normalization_fields.items():
                for field in fields:
                    if not np.array_equal(stats[branch][field], expected[branch][field]):
                        parser.error(f"{dataset} {branch}.{field} must match the released parent")

    config, runtime = resolve_miniwam_protocol(parent)
    action = config["model"]["action_scheduler"]
    world = config["model"]["world_scheduler"]
    if action["train_shift"] != 5 or world["train_shift"] != 5:
        parser.error("Expected a native shift-5 parent for both schedulers")
    action.update(train_shift=miniwam_train_shift(args.schedule), inference_shift=5.0)
    config["checkpoint"]["stage1_path"] = str(args.parent.resolve())
    config["data"]["features_root"] = args.features
    config["post_training"] = {
        "parent": "J1dan/MiniWAM@df15bb160e98b384440904d75422627ff2c44087",
        "schedule": args.schedule,
        "git_commit": code_revision(),
        "overfit_one_batch": args.overfit_one_batch,
    }
    if args.action_study:
        config["post_training"]["action_study"] = args.action_study
        config["post_training"]["trainable_scope"] = "action_expert"
        from policies.miniwam_mamba import ADAPTER_CONFIG, freeze_for_action_training, install_action_adapter

        if args.action_study == "mamba":
            config["model"]["action_mamba_adapter"] = dict(ADAPTER_CONFIG)
    schedule_updates = 5000
    config["training"].update(
        output_dir=str(args.output.resolve()), max_steps=args.steps,
        per_device_batch_size=args.batch, global_batch_size=args.global_batch,
        gradient_accumulation_steps=args.global_batch // args.batch, learning_rate=5e-5,
        warmup_ratio=250 / schedule_updates, lr_scheduler_type="cosine", seed=42, mixed_precision="bf16",
        save_interval=args.save_every,
    )
    config.setdefault("logging", {})["use_wandb"] = False
    start_step = 0
    if args.resume:
        resume_metadata = json.loads((args.resume / "metadata.json").read_text())
        start_step = resume_metadata["global_step"]
        saved = yaml.safe_load((args.resume / "config.yaml").read_text())
        # Smoke runs can extend the stop point and save cadence. The learning
        # rate still follows the same full-run schedule after the restart.
        resumed_training = saved["training"] | {
            "max_steps": args.steps, "save_interval": args.save_every,
        }
        if (saved["model"]["action_scheduler"] != action
                or saved["model"].get("action_mamba_adapter") != config["model"].get("action_mamba_adapter")
                or saved.get("post_training") != config["post_training"]
                or saved["data"]["features_root"] != args.features
                or resumed_training != config["training"]):
            parser.error("Resume requires the same schedule, source commit, and training settings")

    run_metrics = TrainingMetrics(args.output, start_step, "miniwam", {
        **config["post_training"], "training": config["training"], "action_scheduler": action,
    })
    grad_norm = None
    original_clip = torch.nn.utils.clip_grad_norm_
    original_lr_scheduler = trainer.get_lr_scheduler

    def observe_losses(_model, _inputs, result):
        _, losses = result
        run_metrics.observe(losses)

    def clip_grad_norm(*clip_args, **kwargs):
        nonlocal grad_norm
        grad_norm = original_clip(*clip_args, **kwargs)
        return grad_norm

    def record_update(optimizer, _args, _kwargs):
        run_metrics.log_update(lr=optimizer.param_groups[0]["lr"], grad_norm=grad_norm)

    def make_lr_scheduler(optimizer, _total_steps, cfg):
        scheduler = original_lr_scheduler(optimizer, schedule_updates, cfg)
        optimizer.register_step_post_hook(record_update)
        return scheduler

    def load_stage2(model, checkpoint, _policy_init, _protocol):
        if checkpoint.config["stage"] != 2:
            raise ValueError("Expected Stage-2 warm-start weights")
        model.load_state_dict(checkpoint.state_dict, strict=True)
        model.set_stage(2)
        if args.action_study:
            if args.action_study == "mamba":
                install_action_adapter(model, config["model"]["action_mamba_adapter"])
            freeze_for_action_training(model)
        configure_miniwam_inference(model, config)
        model.register_forward_hook(observe_losses)

    def save_checkpoint(*save_args, **kwargs):
        saved = original_save(*save_args, **kwargs)
        # Reuse the released cache without copying it into each checkpoint.
        cache = saved / "libero_instruction_features.pt"
        if not cache.exists():
            cache.symlink_to(args.parent.resolve() / cache.name)
        return saved

    original_save = trainer.save_checkpoint
    original_loader = trainer.DataLoader
    if args.overfit_one_batch:
        config["data"]["num_workers"] = 0

    def make_loader(*loader_args, **kwargs):
        if args.overfit_one_batch:
            collate = kwargs["collate_fn"]
            batch = None

            def first_batch(samples):
                nonlocal batch
                if batch is None:
                    batch = collate(samples)
                return batch

            kwargs["collate_fn"] = first_batch
        return original_loader(*loader_args, **kwargs)

    trainer_args = SimpleNamespace(features_root=args.features, resume=args.resume, fsdp=False,
                                   wandb=False, wandb_run_name=None, wandb_project=None)
    started = perf_counter()
    with (patch.object(trainer, "initialize_stage2", load_stage2),
          patch.object(trainer, "DataLoader", make_loader),
          patch.object(trainer, "get_lr_scheduler", make_lr_scheduler),
          patch.object(torch.nn.utils, "clip_grad_norm_", clip_grad_norm),
          patch.object(trainer, "save_checkpoint", save_checkpoint)):
        trainer.train(trainer_args, config, runtime)
    metadata = json.loads((args.output / "latest/metadata.json").read_text())
    end_step = metadata["global_step"]
    seconds = perf_counter() - started
    timing = {"start_update": start_step, "end_update": end_step, "wall_seconds": seconds,
              "updates_per_second": (end_step - start_step) / seconds}
    (args.output / "throughput.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
