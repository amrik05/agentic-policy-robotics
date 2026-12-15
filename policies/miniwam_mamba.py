"""MiniWAM action-only Mamba adapter for the pinned upstream checkout."""

from unittest.mock import patch

import torch
from torch import nn
from transformers import MambaConfig

from miniwam import factory
from miniwam.checkpointing import load_policy
from miniwam.models.mot import MoT, modulate

from policies.mamba_reference import ReferenceMambaMixer
from train.schedule_shift import configure_miniwam_inference

ADAPTER_CONFIG = {
    "version": 1, "input_width": 768, "width": 256, "state_size": 16,
    "expand": 2, "conv_kernel": 4, "layers": 12, "shared_bidirectional": True,
}


class MambaActionAdapter(nn.Module):
    def __init__(self, settings):
        super().__init__()
        width = settings["width"]
        self.norm = nn.LayerNorm(settings["input_width"])
        self.in_proj = nn.Linear(settings["input_width"], width)
        config = MambaConfig(hidden_size=width, expand=settings["expand"],
                             state_size=settings["state_size"], conv_kernel=settings["conv_kernel"],
                             num_hidden_layers=1)
        self.scan = ReferenceMambaMixer(config, layer_idx=0)
        self.out_proj = nn.Linear(width, settings["input_width"])
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, action):
        features = self.in_proj(self.norm(action))
        both = torch.cat((features, features.flip(1)), dim=0)
        forward, backward = self.scan(both).chunk(2, dim=0)
        return self.out_proj(forward + backward.flip(1))


class ActionMambaMoT(MoT):
    @staticmethod
    def _apply_expert_post_block(
        block, residual_x, mixed_attn_out, gate_msa, shift_mlp, scale_mlp, gate_mlp, context_payload,
    ):
        adapter = getattr(block, "mamba_adapter", None)
        if adapter is None:
            return MoT._apply_expert_post_block(
                block, residual_x, mixed_attn_out, gate_msa, shift_mlp, scale_mlp, gate_mlp, context_payload,
            )

        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
        x = x + adapter(x)
        # Follow the pinned MoT order after the added action-token residual.
        if context_payload is not None and context_payload.get("context") is not None:
            context_mask = context_payload.get("mask")
            if context_mask is not None and context_mask.dim() == 3:
                context_mask = context_mask.unsqueeze(1)
            x = x + block.cross_attn(block.norm3(x), context_payload["context"], ctx_mask=context_mask)
        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        return block.gate(x, gate_mlp, block.ffn(mlp_input))


def install_action_adapter(model, settings):
    blocks = model.action_dit.blocks
    if (settings != ADAPTER_CONFIG or len(blocks) != settings["layers"]
            or model.action_dit.hidden_dim != settings["input_width"]):
        raise ValueError("Unsupported MiniWAM action adapter configuration or action expert layout")
    if any(hasattr(block, "mamba_adapter") for block in blocks):
        raise ValueError("MiniWAM action adapters are already installed")
    with torch.random.fork_rng(devices=[]):
        # The released parent is built on CPU; preserve the training RNG stream
        # so the adapter and matched action-only control start from the same seed.
        for block in blocks:
            weight = next(block.parameters())
            block.mamba_adapter = MambaActionAdapter(settings).to(device=weight.device, dtype=weight.dtype)
    mot = model.mot
    model.mot = ActionMambaMoT(mot.mixtures, mot_checkpoint_mixed_attn=mot.mot_checkpoint_mixed_attn)
    model.mot.train(mot.training)


def freeze_for_action_training(model):
    model.requires_grad_(False)
    model.action_dit.requires_grad_(True)


def load_miniwam_policy(directory, device="cpu", dtype=torch.float32):
    """Load stock or adapter checkpoints through the upstream strict loader."""
    build = factory.build_miniwam_model

    def build_with_adapter(model_config, runtime):
        model = build(model_config, runtime)
        settings = model_config.get("action_mamba_adapter")
        if settings is not None:
            install_action_adapter(model, settings)
        return model

    with patch.object(factory, "build_miniwam_model", build_with_adapter):
        policy = load_policy(directory, device=device, dtype=dtype)
    configure_miniwam_inference(policy.model, policy.config)
    return policy
