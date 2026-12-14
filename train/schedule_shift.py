"""Train-only flow schedules for the released LIBERO policies."""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class TimeSchedule:
    time_sampling: str
    time_shift: float | None = None

    def __post_init__(self):
        if self.time_sampling not in ("beta", "shift"):
            raise ValueError("time_sampling must be beta or shift")
        if self.time_sampling == "shift":
            if self.time_shift is None or not isfinite(self.time_shift) or self.time_shift <= 0:
                raise ValueError("A finite, positive time_shift is required")
        elif self.time_shift is not None:
            raise ValueError("Beta sampling does not take a shift")

    def smolvla_sampler(self):
        from lerobot.policies.common.flow_matching import sample_time_beta

        def sample_time(_model, bsize, device):
            if self.time_sampling == "beta":
                return sample_time_beta(bsize, device, alpha=1.5, beta=1.0, scale=0.999, offset=0.001)
            u = torch.rand(bsize, device=device, dtype=torch.float32)
            shift = self.time_shift
            return shift * u / (1 + (shift - 1) * u)

        return sample_time


def smolvla_schedule(name):
    return TimeSchedule("beta") if name == "control" else TimeSchedule("shift", float(name.removeprefix("shift")))


def miniwam_train_shift(name):
    return {"control": 5.0, "shift8": 8.0}[name]


def configure_miniwam_inference(model, config):
    settings = config["model"]["action_scheduler"]
    if "inference_shift" not in settings:
        return
    scheduler = model.action_scheduler
    native_inference = scheduler.build_inference_schedule
    inference_shift = float(settings["inference_shift"])
    if not isfinite(inference_shift) or inference_shift <= 0:
        raise ValueError("inference_shift must be finite and positive")

    def build_inference_schedule(num_inference_steps, device, dtype, shift_override=None):
        return native_inference(
            num_inference_steps, device, dtype,
            shift_override=inference_shift if shift_override is None else shift_override,
        )

    scheduler.build_inference_schedule = build_inference_schedule
