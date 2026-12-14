"""Compare released predictions before and after changing training time sampling."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from train.schedule_shift import configure_miniwam_inference, smolvla_schedule


def distribution(upstream):
    sys.path.insert(0, str(upstream))
    from miniwam.models.scheduler import FlowMatchScheduler

    cases = {}
    for name in ("control", "shift5", "shift8"):
        torch.manual_seed(42)
        time = smolvla_schedule(name).smolvla_sampler()(None, 10_000, "cpu")
        cases[f"smolvla-{name}"] = time
    for shift in (5, 8):
        torch.manual_seed(42)
        scheduler = FlowMatchScheduler(shift=shift)
        time = scheduler.sample_training_t(10_000, torch.device("cpu"), torch.float32)
        cases[f"miniwam-shift{shift}"] = time / scheduler.num_train_timesteps
    bins = torch.linspace(0, 1, 11)
    return {
        "bin_edges": bins.tolist(),
        "schedules": {
            name: {"median": values.median().item(), "counts": torch.histogram(values, bins=bins).hist.to(torch.int).tolist()}
            for name, values in cases.items()
        },
    }


def smolvla(parent, device):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

    config = PreTrainedConfig.from_pretrained(parent, cli_overrides=[f"--device={device}"])
    policy = SmolVLAPolicy.from_pretrained(parent, config=config, strict=True)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    prompt = tokenizer("pick up the milk and place it in the basket", return_tensors="pt")
    batch = {name: torch.rand(1, *feature.shape, device=device) for name, feature in config.image_features.items()}
    batch[OBS_STATE] = torch.zeros(1, config.robot_state_feature.shape[0], device=device)
    batch[OBS_LANGUAGE_TOKENS] = prompt.input_ids.to(device)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = prompt.attention_mask.to(device=device, dtype=torch.bool)
    noise = torch.randn(1, config.chunk_size, config.max_action_dim, device=device)
    reference = policy.predict_action_chunk(batch.copy(), noise=noise.clone())
    result = {}
    for name in ("control", "shift5", "shift8"):
        policy.reset()
        with patch.object(VLAFlowMatching, "sample_time", smolvla_schedule(name).smolvla_sampler()):
            actions = policy.predict_action_chunk(batch.copy(), noise=noise.clone())
        torch.testing.assert_close(reference, actions, rtol=0, atol=0)
        result[name] = {"identical": True, "shape": list(actions.shape)}
    return result


def miniwam(parent, upstream, device):
    sys.path.insert(0, str(upstream))
    from miniwam.checkpointing import load_policy
    from miniwam.models.scheduler import FlowMatchScheduler
    from miniwam.prompting import load_cached_instruction_features

    loaded = load_policy(parent, device=device, dtype=torch.bfloat16)
    model = loaded.model
    context, mask = load_cached_instruction_features(
        parent / "libero_instruction_features.pt", "libero_object_no_noops_lerobot",
        "pick up the milk and place it in the basket", 128, 4096,
    )
    batch = {
        "z_t_main": torch.randn(1, 1, 196, 768, device=device, dtype=torch.bfloat16),
        "z_t_wrist": torch.randn(1, 1, 196, 768, device=device, dtype=torch.bfloat16),
        "main_present": torch.ones(1, 1, device=device, dtype=torch.bool),
        "wrist_present": torch.ones(1, 1, device=device, dtype=torch.bool),
        "text_embeds": context.unsqueeze(0).to(device=device, dtype=torch.bfloat16),
        "text_mask": mask.unsqueeze(0).to(device=device),
        "proprio": torch.zeros(1, 8, device=device, dtype=torch.bfloat16),
        "action_horizon": 16, "num_inference_steps": 20, "seed": 42,
    }
    with torch.inference_mode():
        reference = model.infer(**batch)
        result = {}
        for shift in (5.0, 8.0):
            model.action_scheduler = FlowMatchScheduler(shift=shift)
            loaded.config["model"]["action_scheduler"].update(train_shift=shift, inference_shift=5.0)
            configure_miniwam_inference(model, loaded.config)
            actions = model.infer(**batch)
            torch.testing.assert_close(reference, actions, rtol=0, atol=0)
            result[f"shift{int(shift)}"] = {"identical": True, "shape": list(actions.shape)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("distribution", "smolvla", "miniwam"))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.model != "smolvla" and args.upstream is None:
        parser.error("--upstream is required")
    if args.model != "distribution" and args.parent is None:
        parser.error("--parent is required")
    torch.manual_seed(42)
    if args.model == "distribution":
        result = distribution(args.upstream)
    elif args.model == "smolvla":
        result = smolvla(args.parent, args.device)
    else:
        result = miniwam(args.parent, args.upstream, args.device)
    print(json.dumps(result, indent=2))
