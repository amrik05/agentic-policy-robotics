"""Run LeRobot eval with synchronized SmolVLA chunk timing.

Pass the normal lerobot-eval flags. Metrics are printed as one JSON line.
Designed for serial CUDA evaluation with one environment at a time.
"""

import json
import os
import statistics
import sys
from functools import wraps
from time import perf_counter
from unittest.mock import patch

import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_eval import main as run_eval
from action_ffn_quant import quantize_action_ffns


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check GPU access in your WSL shell.")

    durations_ms = []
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

    with patch.object(SmolVLAPolicy, "_get_action_chunk", timed_get_chunk):
        run_eval()

    metrics = {
        "argv": sys.argv[1:],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "quantization": quantization,
        "prediction_count": len(durations_ms),
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    if durations_ms:
        metrics["first_prediction_ms"] = durations_ms[0]
        steady_state = durations_ms[1:]
        if steady_state:
            metrics["median_prediction_ms_after_first"] = statistics.median(steady_state)
    print("SMOLVLA_PROFILE " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
