"""Check released-policy parity, action-only gradients, and strict adapter reload."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))

    from miniwam.checkpointing import build_model_protocol, save_checkpoint
    from miniwam.prompting import load_cached_instruction_features
    from policies.miniwam_mamba import ADAPTER_CONFIG, freeze_for_action_training, install_action_adapter, load_miniwam_policy

    torch.manual_seed(42)
    dtype = torch.bfloat16
    device = args.device
    policy = load_miniwam_policy(args.parent, device=device, dtype=dtype)
    model = policy.model
    initial_params = sum(p.numel() for p in model.parameters())
    context, mask = load_cached_instruction_features(
        args.parent / "libero_instruction_features.pt", "libero_object_no_noops_lerobot",
        "pick up the milk and place it in the basket", 128, 4096,
    )
    batch = {
        "z_t_main": torch.randn(1, 1, 196, 768, device=device, dtype=dtype),
        "z_t_wrist": torch.randn(1, 1, 196, 768, device=device, dtype=dtype),
        "main_present": torch.ones(1, 1, device=device, dtype=torch.bool),
        "wrist_present": torch.ones(1, 1, device=device, dtype=torch.bool),
        "text_embeds": context.unsqueeze(0).to(device=device, dtype=dtype),
        "text_mask": mask.unsqueeze(0).to(device),
        "proprio": torch.zeros(1, 8, device=device, dtype=dtype),
    }
    inference = {"action_horizon": 16, "num_inference_steps": args.steps, "seed": 42}
    with torch.no_grad():
        reference = model.infer(**batch, **inference)
        install_action_adapter(model, ADAPTER_CONFIG)
        policy.config["model"]["action_mamba_adapter"] = ADAPTER_CONFIG
        predicted = model.infer(**batch, **inference)
    torch.testing.assert_close(reference, predicted, rtol=0, atol=1e-5)
    assert reference.shape == (1, 16, 7) and torch.isfinite(reference).all()
    assert not any(hasattr(block, "mamba_adapter") for block in model.world_dit.blocks)

    freeze_for_action_training(model)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == len(list(model.action_dit.parameters()))
    optimizer = torch.optim.SGD(trainable, lr=1e-3)
    print(f"Initial action parity passed over {args.steps} denoising steps", flush=True)
    with torch.autocast(device_type=torch.device(device).type, dtype=dtype):
        loss, _ = model(
            **batch, actions=torch.randn_like(reference),
            z_fwd_main=torch.randn(1, 1, 16, 196, 768, device=device, dtype=dtype),
            z_fwd_wrist=torch.randn(1, 1, 16, 196, 768, device=device, dtype=dtype),
        )
    assert torch.isfinite(loss)
    loss.backward()
    for block in model.action_dit.blocks:
        grad = block.mamba_adapter.out_proj.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
    assert not any(p.grad is not None for p in model.world_dit.parameters())
    optimizer.step()

    with torch.no_grad():
        updated = model.infer(**batch, **inference)
    params = sum(p.numel() for p in model.parameters())
    with TemporaryDirectory(prefix="miniwam-mamba-") as staging:
        checkpoint = save_checkpoint(
            Path(staging) / "checkpoint", state_dict=model.state_dict(), config=policy.config,
            statistics=policy.statistics, global_step=1,
            model_protocol=build_model_protocol(model, policy.runtime),
        )
        del optimizer, trainable, block, model, policy, loss
        reloaded = load_miniwam_policy(checkpoint, device=device, dtype=dtype)
        with torch.no_grad():
            replay = reloaded.model.infer(**batch, **inference)
        torch.testing.assert_close(updated, replay, rtol=0, atol=1e-5)

    print(json.dumps({"shape": list(reference.shape), "added_parameters": params - initial_params, "parameters": params,
                      "initial_max_abs_diff": (reference - predicted).abs().max().item(),
                      "reload_max_abs_diff": (updated - replay).abs().max().item(), "action_only_gradients": True}))


if __name__ == "__main__":
    main()
