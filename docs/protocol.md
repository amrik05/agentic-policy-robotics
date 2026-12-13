# Evaluation protocol

[Protocol defaults](../eval/protocol.yaml) and [sweep configurations](../sweeps/) define the tasks, initial states, seeds, execution horizon, and episode counts. To run a config from the repository root after installing the policy environment:

```bash
uv run --no-project --with PyYAML==6.0.3 python eval/runner.py sweeps/miniwam-object.yaml
```

Add `--dry-run` to inspect commands. The underlying evaluator resumes completed tasks using the same output directory and settings. Start with [the MiniWAM Colab smoke](miniwam.md) before the full sweep.

- Within each sweep, hold task IDs, starting-state indices, seeds, simulator and model revision, hardware, and `k` fixed. The evaluator uses the first N starts in order.
- `k` counts executed actions before replanning. Denoising steps count solver updates within one prediction. Record both.
- Log per-episode success and the checkpoint/code revisions. Use Wilson 95% intervals with counts and check which matched starts flipped outcomes. Keep profiling scope and GPU type with latency and memory measurements.
- For RPent, record whether the run uses a fixed replay or a live planner. Hold the executed-action budget fixed and trim the final chunk if needed. Record planner turns, tool calls, retries, and wall time.
