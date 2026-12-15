"""Run the pinned MiniWAM evaluator with per-prediction CUDA timing."""

import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch

from action_ffn_quant import quantize_action_ffns
from action_metrics import MotionTrace, motion_metrics
from eval_metrics import prediction_metrics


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

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from policies.miniwam_mamba import load_miniwam_policy
    original_process = evaluator.process_observation
    original_infer = evaluator.MiniWAM.infer
    original_save = evaluator.save_rollout_video
    original_episode = evaluator.run_single_episode
    quantization = None
    start = None
    durations = []
    episodes = {}
    trace = None
    record_motion = os.environ.get("MINIWAM_LOG_ACTIONS") == "1"

    def load_policy(*args, **kwargs):
        nonlocal quantization
        policy = load_miniwam_policy(*args, **kwargs)
        quantization = quantize_action_ffns(policy.model.action_dit, "ffn")
        return policy

    def process_observation(obs, device, dtype):
        nonlocal start
        torch.cuda.synchronize(device)
        start = perf_counter()
        return original_process(obs, device, dtype)

    def infer(model, **kwargs):
        if trace is not None:
            trace.chunk_starts.append(len(trace.actions))
        actions = original_infer(model, **kwargs)
        torch.cuda.synchronize(kwargs["z_t_main"].device)
        durations.append((perf_counter() - start) * 1000)
        return actions

    def save_video(rollout_dir, *args, **kwargs):
        return save_rollout_atomically(original_save, rollout_dir, *args, **kwargs)

    def timed_episode(**kwargs):
        nonlocal trace
        first = len(durations)
        started = perf_counter()
        recording = MotionTrace(kwargs["env"]) if record_motion else None
        if recording is not None:
            kwargs["env"] = recording
        trace = recording
        try:
            success, frames = original_episode(**kwargs)
        finally:
            trace = None
        episode = {
            "steps": len(frames) if recording is None else len(recording.actions),
            "wall_seconds": perf_counter() - started,
            **prediction_metrics(durations[first:]),
        }
        index = kwargs["episode_idx"]
        if recording is not None:
            args = kwargs["args"]
            output = Path(args.output_dir) / args.task_suite_name / f"task_{args.task_id}" / "actions"
            output.mkdir(parents=True, exist_ok=True)
            destination = output / f"episode_{index}.json"
            with NamedTemporaryFile(mode="w", dir=output, delete=False) as temporary:
                json.dump({"actions": recording.actions, "chunk_starts": recording.chunk_starts}, temporary)
            Path(temporary.name).replace(destination)
            episode.update(motion_metrics(recording.actions, recording.chunk_starts))
        episodes[index] = episode
        return success, frames

    with (
        patch.object(evaluator, "load_policy", load_policy),
        patch.object(evaluator, "process_observation", process_observation),
        patch.object(evaluator.MiniWAM, "infer", infer),
        patch.object(evaluator, "save_rollout_video", save_video),
        patch.object(evaluator, "run_single_episode", timed_episode),
    ):
        evaluator.main()

    metrics = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "quantization": quantization,
        "episodes": episodes,
        **prediction_metrics(durations),
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    print("MINIWAM_PROFILE " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
