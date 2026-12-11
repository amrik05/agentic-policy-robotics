# LIBERO + SmolVLA

Headless simulation and evaluation for an ECE 472 robotics project. The runner evaluates the public 16-layer `lerobot/smolvla_libero` checkpoint.

## Headless setup on Linux or Colab

Select a GPU runtime in Colab and confirm the GPU is visible with `nvidia-smi`. Run these commands from the repository checkout:

```bash
python -m pip install uv
sudo apt-get update -qq
sudo apt-get install -y libegl1 libgl1 libosmesa6 ffmpeg
bash scripts/setup.sh
```

For a private Colab clone, add a GitHub token with read access to this repository to Colab Secrets as `GH_TOKEN` and grant the notebook access. Run this in a Python cell:

```python
import base64
import os
import subprocess

from google.colab import userdata

auth = base64.b64encode(f"x-access-token:{userdata.get('GH_TOKEN')}".encode()).decode()
git_env = {
    **os.environ,
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
    "GIT_CONFIG_VALUE_0": f"Authorization: Basic {auth}",
}
subprocess.run(
    ["git", "clone", "https://github.com/amrik05/libero-smolvla.git", "/content/libero-smolvla"],
    env=git_env,
    check=True,
)
```

Then run `%cd /content/libero-smolvla` in a Python cell. Use `%%bash` for the shell commands. Keep credentials out of notebook output and repository files.

Setup uses Python 3.12 and caches the pinned checkpoint, backbone, and simulator assets under `.cache/`. Evaluation can then run offline. The default PyTorch wheel comes from the LeRobot dependencies and must be compatible with the host NVIDIA driver.

## Run one pick-and-place task

```bash
bash scripts/eval.sh libero_object runs/object-task0 '--env.task_ids=[0]'
```

Object task 0 asks the robot to place an alphabet soup can in a basket. LeRobot writes the video and `eval_info.json` under the run directory. The command prints synchronized prediction timing and peak PyTorch VRAM as `SMOLVLA_PROFILE` JSON. EGL is the default. Use `MUJOCO_GL=osmesa` for a CPU renderer when EGL is unavailable and record the backend with your results.

The default `k=5` executes five actions per prediction. Pass `--policy.n_action_steps=1` for the main paper's replanning setting. Use `--eval.n_episodes=2 --eval.batch_size=2` to check two initial states in parallel. Pin hardware, simulator version, checkpoint, random seed, camera size, batch size, and initial states across model comparisons.

## MiniWAM quick start on Colab

Download the [MiniWAM Colab notebook](notebooks/miniwam_colab.ipynb) and upload it in Colab. Select an A100, grant the notebook access to the `GH_TOKEN` and `HF_TOKEN` secrets, then run setup and the smoke test. The full sweep compares 20 vs. 10 denoising steps on 30 matched starting states per setting and saves results to Drive.

See [MiniWAM on LIBERO](docs/miniwam.md) for the shell commands, resuming after a runtime reset, and the instruction cache.

See [Policy sweeps and training checks](docs/sweeps.md) for reduced denoising, weight-only INT8, and SmolVLA variant preparation.

## Agent harness integration

A future `harness/` directory can hold the RPent adapter. Its model-facing contract is two RGB cameras, an 8-dimensional robot state, and a language instruction. Use the checkpoint's saved processors for state normalization and action unnormalization. LIBERO requires a single 180-degree camera rotation. If the harness already rotates the images, pass those frames through. The policy outputs 7-dimensional relative end-effector and gripper actions.

Upstream projects and model assets retain their licenses. See [LeRobot](https://github.com/huggingface/lerobot), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and the [released checkpoint](https://huggingface.co/lerobot/smolvla_libero).
