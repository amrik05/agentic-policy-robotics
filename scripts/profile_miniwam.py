"""Run the pinned MiniWAM evaluator with per-prediction CUDA timing."""

import json
import os
import statistics
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from action_ffn_quant import quantize_action_ffns


def main():
    root = Path(os.environ["MINIWAM_ROOT"])
    sys.path.insert(0, str(root / "scripts" / "eval"))
    import eval_libero_miniwam as evaluator

    original_load = evaluator.load_policy
    original_process = evaluator.process_observation
    original_infer = evaluator.MiniWAM.infer
    quantization = None
    start = None
    durations = []

    def load_policy(*args, **kwargs):
        nonlocal quantization
        policy = original_load(*args, **kwargs)
        quantization = quantize_action_ffns(policy.model.action_dit, "ffn")
        return policy

    def process_observation(obs, device, dtype):
        nonlocal start
        torch.cuda.synchronize(device)
        start = perf_counter()
        return original_process(obs, device, dtype)

    def infer(model, **kwargs):
        actions = original_infer(model, **kwargs)
        torch.cuda.synchronize(kwargs["z_t_main"].device)
        durations.append((perf_counter() - start) * 1000)
        return actions

    with (
        patch.object(evaluator, "load_policy", load_policy),
        patch.object(evaluator, "process_observation", process_observation),
        patch.object(evaluator.MiniWAM, "infer", infer),
    ):
        evaluator.main()

    metrics = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "quantization": quantization,
        "prediction_count": len(durations),
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "first_prediction_ms": durations[0] if durations else None,
        "median_prediction_ms_after_first": statistics.median(durations[1:]) if len(durations) > 1 else None,
    }
    print("MINIWAM_PROFILE " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
