"""Check the integrated Mamba-1 policy with a released checkpoint and synthetic observations."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies import factory
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from train.mamba_smolvla import MAMBA_SIDECAR, MambaSmolVLAPolicy, MambaTemporalMixer, use_mamba_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(42)
    config = PreTrainedConfig.from_pretrained(args.parent, cli_overrides=[f"--device={args.device}"])
    config.resize_imgs_with_padding = (128, 128)
    config.num_steps = 2
    config.freeze_vision_encoder = True
    config.train_expert_only = True
    config.train_state_proj = False

    # Use the same class dispatch as the LeRobot trainer and evaluator.
    with use_mamba_policy():
        policy_class = factory.get_policy_class("smolvla")
    assert policy_class is MambaSmolVLAPolicy
    policy = policy_class.from_pretrained(args.parent, config=config)
    expert = policy.model.vlm_with_expert
    sites = [i for i, layer in enumerate(expert.lm_expert.layers) if isinstance(layer.self_attn, MambaTemporalMixer)]
    assert sites == list(range(0, 16, 2))
    assert not any(p.requires_grad for p in expert.vlm.parameters())
    tokens = expert.processor.tokenizer("pick up the milk and place it in the basket", return_tensors="pt")
    batch = {name: torch.rand(1, 3, 128, 128, device=args.device) for name in config.image_features}
    batch[OBS_STATE] = torch.zeros(1, config.robot_state_feature.shape[0], device=args.device)
    batch[OBS_LANGUAGE_TOKENS] = tokens.input_ids.to(args.device)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = tokens.attention_mask.to(args.device, dtype=torch.bool)
    batch[ACTION] = torch.zeros(1, config.chunk_size, config.action_feature.shape[0], device=args.device)
    noise = torch.randn(1, config.chunk_size, config.max_action_dim, device=args.device)
    chunk = policy.predict_action_chunk(batch.copy(), noise=noise)
    assert chunk.shape == batch[ACTION].shape and torch.isfinite(chunk).all()
    changed = noise.clone()
    changed[:, 25:] += 1
    changed_chunk = policy.predict_action_chunk(batch.copy(), noise=changed)
    torch.testing.assert_close(chunk[:, :25], changed_chunk[:, :25])
    assert not torch.equal(chunk[:, 25:], changed_chunk[:, 25:])

    policy.train()
    optimizer = torch.optim.SGD((p for p in policy.parameters() if p.requires_grad), lr=1e-4)
    loss, _ = policy(batch.copy())
    assert torch.isfinite(loss)
    loss.backward()
    for i in sites:
        for p in expert.lm_expert.layers[i].self_attn.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
    optimizer.step()
    expected = policy.predict_action_chunk(batch.copy(), noise=noise)
    params = sum(p.numel() for p in policy.parameters())
    with TemporaryDirectory(prefix="smolvla-mamba-") as directory:
        policy.save_pretrained(directory)
        assert (Path(directory) / MAMBA_SIDECAR).is_file()
        del optimizer, expert, policy
        reloaded = policy_class.from_pretrained(directory, config=config)
        torch.testing.assert_close(reloaded.predict_action_chunk(batch.copy(), noise=noise), expected)
    print(json.dumps({"mamba_layers": sites, "chunk_shape": list(chunk.shape), "params": params,
                      "loss": loss.detach().item(), "causality": True, "round_trip": True}))


if __name__ == "__main__":
    main()
