"""Run LeRobot eval with synchronized SmolVLA chunk timing.

Pass the normal lerobot-eval flags. Metrics are printed as one JSON line.
Designed for serial CUDA evaluation with one environment at a time.
"""

import json
import os
import sys
from contextlib import nullcontext
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from lerobot.configs.parser import parse_arg
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts import lerobot_eval
from action_ffn_quant import quantize_action_ffns
from eval_metrics import prediction_metrics


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check GPU access in your WSL shell.")

    durations_ms = []
    episodes = []
    quantization = None
    get_chunk = SmolVLAPolicy._get_action_chunk

    @wraps(get_chunk)
    def timed_get_chunk(policy, *args, **kwargs):
        nonlocal quantization
        device = torch.device(policy.config.device)
        if device.type != "cuda":
            raise ValueError("Pass --policy.device=cuda for this profiler.")
        if quantization is None:
            quantization = quantize_action_ffns(policy.model.vlm_with_expert.lm_expert, "mlp")
        torch.cuda.synchronize(device)
        start = perf_counter()
        actions = get_chunk(policy, *args, **kwargs)
        torch.cuda.synchronize(device)
        durations_ms.append((perf_counter() - start) * 1000)
        return actions

    rollout = lerobot_eval.rollout

    @wraps(rollout)
    def timed_rollout(*args, **kwargs):
        first = len(durations_ms)
        started = perf_counter()
        result = rollout(*args, **kwargs)
        if result["done"].shape[0] == 1:
            done = result["done"][0].nonzero()
            episodes.append({
                "steps": int(done[0].item()) + 1 if len(done) else result["done"].shape[1],
                "wall_seconds": perf_counter() - started,
                **prediction_metrics(durations_ms[first:]),
            })
        return result

    policy_factory = nullcontext()
    model_path = parse_arg("policy.path")
    if model_path and (Path(model_path) / "mamba.json").is_file():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from train.mamba_smolvla import use_mamba_policy

        policy_factory = use_mamba_policy()

    with (policy_factory, patch.object(SmolVLAPolicy, "_get_action_chunk", timed_get_chunk),
          patch.object(lerobot_eval, "rollout", timed_rollout)):
        lerobot_eval.main()

    metrics = {
        "argv": sys.argv[1:],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "quantization": quantization,
        "episodes": episodes,
        **prediction_metrics(durations_ms),
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    print("SMOLVLA_PROFILE " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
