"""PyTorch Mamba-1 mixer shared by both action policies."""

import math

import torch
from torch.nn import functional as F
from transformers.models.mamba.modeling_mamba import MambaMixer


class ReferenceMambaMixer(MambaMixer):
    """Mamba-1 without fused extensions or persistent sequence state."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx=layer_idx)
        if not hasattr(self, "init_mamba_weights"):
            # Transformers 4 initializes the time projection in its enclosing
            # MambaModel; these mixers are instantiated directly.
            with torch.no_grad():
                radius = self.time_step_rank ** -0.5 * config.time_step_scale
                self.dt_proj.weight.uniform_(-radius, radius)
                dt = torch.empty_like(self.dt_proj.bias).uniform_(
                    math.log(config.time_step_min), math.log(config.time_step_max),
                ).exp().clamp_min(config.time_step_floor)
                self.dt_proj.bias.copy_(dt + (-torch.expm1(-dt)).log())

    def forward(self, hidden_states):
        signal, gate = self.in_proj(hidden_states).transpose(1, 2).chunk(2, dim=1)
        length = signal.shape[-1]
        signal = self.act(self.conv1d(signal)[..., :length]).transpose(1, 2)
        time, b, c = self.x_proj(signal).split(
            [self.time_step_rank, self.ssm_state_size, self.ssm_state_size], dim=-1,
        )
        delta = F.softplus(self.dt_proj(time).float())
        transition = -self.A_log.float().exp()
        state = signal.new_zeros((signal.shape[0], self.intermediate_size, self.ssm_state_size), dtype=torch.float32)
        outputs = []
        for step in range(length):
            dt = delta[:, step, :, None]
            decay = (dt * transition).exp()
            update = dt * b[:, step, None, :].float() * signal[:, step, :, None].float()
            state = decay * state + update
            outputs.append((state * c[:, step, None, :].float()).sum(dim=-1))
        mixed = torch.stack(outputs, dim=1) + signal.float() * self.D.float()
        return self.out_proj((mixed * self.act(gate.transpose(1, 2)).float()).to(signal.dtype))
