"""Create a smaller expert warm-start from the pinned dense SmolVLA checkpoint."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def prepare(parent, output, width):
    config = SmolVLAConfig.from_pretrained(parent, device="cpu", local_files_only=True)
    parent_width = config.expert_width_multiplier
    if not 0 < width < parent_width:
        raise ValueError(f"Width must be positive and smaller than the parent ({parent_width})")
    config.expert_width_multiplier = width
    config.load_vlm_weights = False  # the checkpoint already contains the VLM
    config.train_expert_only = True
    config.freeze_vision_encoder = True
    config.train_state_proj = False
    config.push_to_hub = False
    with torch.device("meta"):
        model = SmolVLAPolicy(config)
    shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    resized = []
    weights = {}
    with safe_open(parent / "model.safetensors", framework="pt", device="cpu") as source:
        time_key = "model.action_time_mlp_in.weight"
        old_width = source.get_slice(time_key).get_shape()[0]
        new_width = shapes[time_key][0]
        for name in source.keys():
            key = name.replace("vision_tower.vision_model.", "vision_tower.")
            target_shape = shapes.pop(key)
            tensor = source.get_tensor(name)
            if tensor.shape != target_shape:
                if not key.startswith(("model.vlm_with_expert.lm_expert.", "model.action_")):
                    raise ValueError(f"Unexpected shape change outside the expert: {key}")
                if len(tensor.shape) != len(target_shape) or any(
                    new > old for new, old in zip(target_shape, tensor.shape, strict=True)
                ):
                    raise ValueError(f"Cannot narrow {key} from {tuple(tensor.shape)} to {target_shape}")
                if key == time_key:
                    # The input concatenates action and time embeddings.
                    tensor = torch.cat(
                        (tensor[:new_width, :new_width], tensor[:new_width, old_width:old_width + new_width]),
                        dim=1,
                    )
                else:
                    tensor = tensor[tuple(slice(size) for size in target_shape)].contiguous()
                resized.append(key)
            if tensor.shape != target_shape:
                raise ValueError(f"Incorrect sliced shape for {key}")
            weights[key] = tensor
    # The published file omits tied copies of the VLM token embedding.
    for missing, size in shapes.items():
        if not missing.endswith("vlm.lm_head.weight") or not any(
            key.endswith("vlm.model.text_model.embed_tokens.weight") and value.shape == size
            for key, value in weights.items()
        ):
            raise ValueError(f"Unexpected missing checkpoint weight: {missing}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "checkpoint"
        staged.mkdir()
        config.save_pretrained(staged)
        save_file(weights, staged / "model.safetensors", metadata={"format": "pt"})
        for path in parent.glob("policy_*"):
            if path.is_file():
                shutil.copyfile(path, staged / path.name)
        provenance = {
            "parent": str(parent.resolve()),
            "parent_revision": (parent / "revision.txt").read_text().strip() if (parent / "revision.txt").is_file() else None,
            "parent_width_multiplier": parent_width,
            "width_multiplier": width,
            "initialization": "prefix slice of each reduced axis, preserving both time projection inputs",
            "resized_tensors": len(resized),
        }
        (staged / "narrow_expert.json").write_text(json.dumps(provenance, indent=2) + "\n")
        staged.rename(output)
    print(json.dumps(provenance))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=float, default=0.5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    prepare(args.parent, args.output, args.width)
