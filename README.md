# Agentic Policy Robotics

ECE 472 project on whether faster manipulation policies can preserve task success when RPent calls them in a loop.

## Quick start with SmolVLA

Use Linux, WSL2, or a Colab GPU runtime with an NVIDIA driver that supports CUDA 12.8. Check `nvidia-smi` and install [uv](https://docs.astral.sh/uv/getting-started/installation/). On Ubuntu or Colab, install the system dependencies once.

```bash
sudo apt-get update -qq
sudo apt-get install -y git ffmpeg libegl1 libgl1 libosmesa6
git clone https://github.com/amrik05/agentic-policy-robotics.git
cd agentic-policy-robotics
bash scripts/setup.sh --smoke
```

In Colab, select **Runtime → Change runtime type → GPU** and run the shell commands in a `%%bash` cell. The setup creates a Python 3.12 environment from [requirements.txt](requirements.txt), checks that PyTorch can execute on the GPU, and downloads pinned SmolVLA and LIBERO assets into `.cache/`. PyTorch provides the CUDA runtime. SmolVLA setup uses public model files.

The smoke test runs 12 simulator steps on the alphabet-soup task with a five-action execution horizon. Check the CUDA profile and rollout files in `runs/smolvla-smoke/`. The short run verifies model loading, rendering, and action prediction.

```bash
bash scripts/smoke_smolvla.sh                                      # Repeat with the existing setup
bash scripts/eval.sh libero_object runs/object-task0 '--env.task_ids=[0]'  # Run the full episode
```

If EGL fails, rerun with `MUJOCO_GL=osmesa` to render on the CPU while running the policy on CUDA. Use [the sweep protocol](docs/protocol.md) for comparisons.

## Laptop pilot

Two matched LIBERO-Object starts at `k=10` on an RTX 3050 Ti. Times are median prediction latencies.

| Policy | Stock | Half-step |
| --- | --- | --- |
| SmolVLA | 1/2, 440 ms | 2/2, 264 ms |
| MiniWAM | 2/2, 1,255 ms | 2/2, 715 ms |

[Episode CSV](results/laptop-object-pilot.csv) · [MiniWAM Colab setup](docs/miniwam.md) · [Sweeps and training](docs/sweeps.md) · [Team ownership](docs/team.md) · [Upstream pins](THIRD_PARTY.md)

The [harness folder](harness/) is reserved for the RPent integration. See the [policy contract](docs/contract.md).
