# SmolVLA on Amarel

Keep releases, environments, weights, and outputs in `/scratch/$USER/agentic-policy-robotics`. Ship a private source archive from WSL so cluster jobs can start from an exact commit with no GitHub credentials. Save the output of `git rev-parse HEAD` as `SOURCE_COMMIT` in the unpacked release.

## Smoke sequence

Run these from the Amarel login node after transferring a release. Put the `uv` executable on PATH before submitting setup.

```bash
project="/scratch/$USER/agentic-policy-robotics"
release="$project/releases/COMMIT"
mkdir -p "$project/logs" "$project/runs"

sbatch --time=00:05:00 --output="$project/logs/%x-%j.log" \
    "$release/scripts/amarel/gpu.sbatch" "$release" probe

sbatch --output="$project/logs/%x-%j.log" \
    "$release/scripts/amarel/prepare.sbatch" "$release"
```

The GPU probe prints the node, visible GPU, and NVIDIA driver. The CPU job builds the pinned Python 3.12 and PyTorch environment. After setup completes, download the public checkpoint and LIBERO assets from the login node:

```bash
cd "$release"
bash scripts/setup.sh --assets
sbatch --output="$project/logs/%x-%j.log" \
    "$release/scripts/amarel/gpu.sbatch" "$release" smoke "$project/runs/smolvla-smoke"
```

Check `squeue -u "$USER"` while jobs run. Use `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,NodeList` afterward. A completed smoke should produce `eval_info.json` and a CUDA profile with three action predictions. The short episode checks the runtime and rendering. Use a fresh output directory if rerunning with different settings.

Stage training data in scratch after the training recipe is known. Use the same dataset revision, update budget, and random seeds for the stock control and candidate post-training jobs. Submit them after the smoke and review their first batch before scaling up.

See the [high-noise training recipe](high-noise.md) for the two policy launchers and the five-job generator.

## Check access and capacity before scaling

From the login node, run `bash scripts/amarel/status.sh` in the release. It queries GPU nodes, your jobs and Slurm associations, the shared GPU QoS, and scratch filesystem capacity. Filesystem capacity is distinct from an individual quota. The shared `gpu` QoS is documented as one GPU in use per user. Verify account-specific limits before planning concurrency.

Start with one L40S per job and measure the 200-update runs. Use gradient accumulation to hold effective batch size fixed. If your allocation permits concurrency, parallelize independent schedule runs after the smoke passes. Keep each job's logs and output directory separate.
