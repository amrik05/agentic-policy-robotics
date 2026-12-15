"""SmolVLA Mamba-1 temporal mixers for the pinned LeRobot model."""

import json
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from torch import nn
from transformers import MambaConfig
from policies.mamba_reference import ReferenceMambaMixer

from lerobot.policies import factory
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel


# Mohsen et al. specify Mamba-1 and the replacement sites. These mixer sizes
# are the project's explicit choices; the paper does not report them.
MAMBA_SETTINGS = {"architecture": "mamba-1", "expand": 1, "state_size": 16, "conv_kernel": 4}
MAMBA_SIDECAR = "mamba.json"


class MambaTemporalMixer(ReferenceMambaMixer):
    def __init__(self, config, layer_idx, projection_weight):
        super().__init__(config, layer_idx=layer_idx)
        self.to(device=projection_weight.device, dtype=projection_weight.dtype)
        # Mamba has its own output projection. LeRobot's residual path expects
        # a separate o_proj with a weight dtype; route that call through identity.
        self.o_proj = nn.Identity()
        self.o_proj.register_buffer("weight", projection_weight.new_empty(()), persistent=False)


def temporal_attention(
    expert, model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, batch_size,
    head_dim, use_cache=True, past_key_values=None,
):
    prefix, suffix = inputs_embeds
    if suffix is None:
        return SmolVLMWithExpertModel.forward_attn_layer(
            expert, model_layers, inputs_embeds, layer_idx, position_ids, attention_mask,
            batch_size, head_dim, use_cache=use_cache, past_key_values=past_key_values,
        )

    prefix_output = None
    if prefix is not None:
        length = prefix.shape[1]
        [prefix_output], past_key_values = SmolVLMWithExpertModel.forward_attn_layer(
            expert, model_layers, [prefix, None], layer_idx, position_ids[:, :length],
            attention_mask[:, :length, :length], batch_size, head_dim,
            use_cache=use_cache, past_key_values=past_key_values,
        )

    layer = model_layers[1][layer_idx]
    mixer = layer.self_attn
    # No state is carried between chunks or denoising calls. The existing
    # cross-attention layers provide the VLM context.
    values = layer.input_layernorm(suffix).to(mixer.in_proj.weight.dtype)
    return [prefix_output, mixer(values)], past_key_values


def install_mamba(policy):
    expert = policy.model.vlm_with_expert
    layout = (expert.num_vlm_layers, expert.num_expert_layers, expert.self_attn_every_n_layers)
    if layout != (16, 16, 2) or expert.attention_mode != "cross_attn" or not policy.config.use_cache:
        raise ValueError(f"Mamba-1 requires the 16-layer alternating SmolVLA layout and prefix cache, got {layout}")

    options = {key: MAMBA_SETTINGS[key] for key in ("expand", "state_size", "conv_kernel")}
    config = MambaConfig(hidden_size=expert.expert_hidden_size, num_hidden_layers=8, **options)
    for index in range(0, 16, 2):
        layer = expert.lm_expert.layers[index]
        weight = layer.self_attn.q_proj.weight
        layer.self_attn = MambaTemporalMixer(config, layer_idx=index // 2, projection_weight=weight)
    expert.forward_attn_layer = MethodType(temporal_attention, expert)


class MambaSmolVLAPolicy(SmolVLAPolicy):
    @classmethod
    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        marker = Path(model_file).with_name(MAMBA_SIDECAR)
        if marker.is_file():
            if json.loads(marker.read_text()) != MAMBA_SETTINGS:
                raise ValueError(f"Unsupported Mamba mixer settings in {marker}")
            install_mamba(model)
            return super()._load_as_safetensor(model, model_file, map_location, strict=True)

        # Warm-start all unchanged tensors exactly. Only the eight replaced
        # temporal operators start from their Mamba initializer.
        model = super()._load_as_safetensor(model, model_file, map_location, strict=True)
        install_mamba(model)
        return model

    def _save_pretrained(self, save_directory):
        super()._save_pretrained(save_directory)
        (Path(save_directory) / MAMBA_SIDECAR).write_text(json.dumps(MAMBA_SETTINGS, indent=2) + "\n")


def use_mamba_policy():
    get_policy_class = factory.get_policy_class

    def resolve(name):
        return MambaSmolVLAPolicy if name == "smolvla" else get_policy_class(name)

    return patch.object(factory, "get_policy_class", resolve)
