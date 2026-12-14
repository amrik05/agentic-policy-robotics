"""Run the pinned MiniWAM evaluator with per-prediction CUDA timing."""

import json
import os
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch

from action_ffn_quant import quantize_action_ffns


def save_rollout_atomically(save_video, rollout_dir, *args, **kwargs):
    """Expose the recovery filename only after the video writer closes."""
    videos = Path(rollout_dir)
    with TemporaryDirectory(prefix=".writing-", dir=videos) as staging:
        staged_video = Path(save_video(staging, *args, **kwargs))
        final = staged_video.replace(videos / staged_video.name)
    print(f"Published rollout MP4 at {final}", flush=True)
    return str(final)


def main():
    root = Path(os.environ["MINIWAM_ROOT"])
    sys.path.insert(0, str(root / "scripts" / "eval"))
    import eval_libero_miniwam as evaluator

    original_load = evaluator.load_policy
    original_process = evaluator.process_observation
    original_infer = evaluator.MiniWAM.infer
    original_save = evaluator.save_rollout_video
    quantization = None
    start = None
    durations = []

    def load_policy(*args, **kwargs):
        nonlocal quantization
        policy = original_load(*args, **kwargs)
        if "inference_shift" in policy.config["model"]["action_scheduler"]:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from train.schedule_shift import configure_miniwam_inference

            configure_miniwam_inference(policy.model, policy.config)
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

    def save_video(rollout_dir, *args, **kwargs):
        return save_rollout_atomically(original_save, rollout_dir, *args, **kwargs)

    with (
        patch.object(evaluator, "load_policy", load_policy),
        patch.object(evaluator, "process_observation", process_observation),
        patch.object(evaluator.MiniWAM, "infer", infer),
        patch.object(evaluator, "save_rollout_video", save_video),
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
