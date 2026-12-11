"""Run synthetic action-head checks before spending compute on training."""

import argparse
import json

import torch


def smoke_narrow(checkpoint, device):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    prompt = tokenizer("pick up the milk and place it in the basket", return_tensors="pt")
    batch = {name: torch.rand(1, *feature.shape, device=device) for name, feature in config.image_features.items()}
    batch[OBS_STATE] = torch.zeros(1, config.robot_state_feature.shape[0], device=device)
    batch[OBS_LANGUAGE_TOKENS] = prompt.input_ids.to(device)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = prompt.attention_mask.to(device=device, dtype=torch.bool)
    batch[ACTION] = torch.zeros(1, config.chunk_size, config.action_feature.shape[0], device=device)

    # A short synthetic run checks tensor contracts and gradients.
    config.num_steps = 2
    chunk = policy.predict_action_chunk(batch.copy())
    assert chunk.shape == batch[ACTION].shape and torch.isfinite(chunk).all()
    policy.train()
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=1e-4)
    loss, _ = policy.forward(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in trainable)
    optimizer.step()
    return {
        "width_multiplier": config.expert_width_multiplier,
        "chunk_shape": list(chunk.shape),
        "synthetic_loss": loss.item(),
        "total_parameters": sum(parameter.numel() for parameter in policy.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
    }


def smoke_mamba(device):
    from transformers import MambaConfig
    from transformers.models.mamba.modeling_mamba import MambaMixer

    config = MambaConfig(hidden_size=720, expand=1, state_size=16, conv_kernel=4, num_hidden_layers=1)
    mixer = MambaMixer(config, layer_idx=0).to(device)
    actions = torch.randn(1, 50, config.hidden_size, device=device, requires_grad=True)
    mixed = mixer(actions)
    assert mixed.shape == actions.shape and torch.isfinite(mixed).all()
    mixed.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in mixer.parameters())
    with torch.no_grad():
        changed = actions.clone()
        changed[:, 25:] += 1
        torch.testing.assert_close(mixed[:, :25], mixer(changed)[:, :25])
    return {"block_shape": list(mixed.shape), "block_parameters": sum(p.numel() for p in mixer.parameters())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("narrow", "mamba-block"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(42)
    if args.variant == "narrow":
        if not args.checkpoint:
            parser.error("narrow requires --checkpoint")
        result = smoke_narrow(args.checkpoint, args.device)
    else:
        result = smoke_mamba(args.device)
    print(json.dumps(result), flush=True)
