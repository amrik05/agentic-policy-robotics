"""Upload final and interval checkpoints from a verified run to a private HF repository."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from huggingface_hub import HfApi


def checkpoints(root, model):
    if model == "smolvla":
        for folder in (root / "checkpoints").glob("[0-9]*/pretrained_model"):
            metadata = json.loads((folder / "schedule.json").read_text())
            yield metadata["step"], folder, metadata
    else:
        for folder in root.glob("step_*"):
            config = yaml.safe_load((folder / "config.yaml").read_text())
            saved = json.loads((folder / "metadata.json").read_text())
            yield saved["global_step"], folder, {
                **config["post_training"], "learning_rate": config["training"]["learning_rate"],
                "action_scheduler": config["model"]["action_scheduler"],
                "world_scheduler": config["model"]["world_scheduler"],
                **({"action_mamba_adapter": config["model"]["action_mamba_adapter"]}
                   if "action_mamba_adapter" in config["model"] else {}),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smolvla", "miniwam"))
    parser.add_argument("schedule", choices=("control", "shift5", "shift8", "mamba"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--namespace", required=True, help="Your private Hub namespace")
    args = parser.parse_args()
    mamba = args.schedule == "mamba"
    if mamba and args.model != "miniwam":
        parser.error("The mamba upload preset is for the MiniWAM action adapter")
    items = sorted(checkpoints(args.run, args.model))
    if not items:
        parser.error("No trained checkpoints found")
    expected_final = 10000 if args.model == "smolvla" else 5000
    if items[-1][0] != expected_final:
        parser.error(f"Expected the final step {expected_final} before publishing")
    cadence = 1000 if mamba else 2000
    selected = [item for item in items if item[0] % cadence == 0 or item[0] == expected_final]
    expected_schedule = "control" if mamba else args.schedule
    if any(metadata["schedule"] != expected_schedule for _, _, metadata in selected):
        parser.error("Checkpoint schedules do not match the requested repository")
    if mamba and any(
        metadata.get("action_study") != "mamba" or not metadata.get("action_mamba_adapter")
        for _, _, metadata in selected
    ):
        parser.error("Expected MiniWAM Mamba action-adapter checkpoints")
    if not mamba and any(metadata.get("action_study") for _, _, metadata in selected):
        parser.error("The action-study checkpoints require a distinct model repository")
    if any(metadata.get("overfit_one_batch") for _, _, metadata in selected):
        parser.error("Use a normal training run for publication")
    repo = f"{args.namespace}/{args.model}-libero-{args.schedule}"
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    if api.repo_info(repo).private is not True:
        raise SystemExit(f"Refusing to upload to a public repository: {repo}")

    filenames = {"config.json", "config.yaml", "model.safetensors", "statistics.json", "metadata.json", "schedule.json"}
    for step, source, metadata in selected:
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for item in source.iterdir():
                if item.is_file() and (item.name in filenames or item.name.startswith("policy_")):
                    shutil.copyfile(item, folder / item.name)
            card = json.dumps({**metadata, "step": step}, indent=2)
            dataset = ("lerobot/libero@a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4" if args.model == "smolvla"
                       else "yuanty/LIBERO-fastwam@ee018b997c430bb12b5bf3c892d744798c5a2f91 (Object and Spatial)")
            (folder / "README.md").write_text(
                f"# {args.model} {args.schedule}\n\nTraining data: {dataset}\n\n"
                "Evaluation protocol: libero-object-v1.\n\n"
                f"```json\n{card}\n```\n"
            )
            result = api.upload_folder(repo_id=repo, folder_path=folder, commit_message=f"Checkpoint at step {step}")
            api.create_tag(repo, tag=f"step-{step}", revision=result.oid)
            print(f"{repo}@{result.oid}")


if __name__ == "__main__":
    main()
