# MiniWAM on LIBERO

## Colab quick start

1. Download the [MiniWAM notebook](../notebooks/miniwam_colab.ipynb) from GitHub and upload it in Colab. Select **Runtime → Change runtime type → A100 GPU**.
2. Under **Secrets**, add `HF_TOKEN` from the Hugging Face account approved for [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). Enable notebook access for the secret.
3. Run the setup cells, then run the **smoke** cell for one stock alphabet-soup episode. Run the **pilot** to time alphabet soup and milk at both settings before running the full sweep.

The notebook mounts Drive and uses `MyDrive/ece472/miniwam-runs` for outputs. The code, weights, and environment live on the Colab VM. Results on Drive include per-task logs, simulator videos, trial progress, and an `episodes.csv` with the denoising settings and outcomes.

### Shell runner

From a checkout with `HF_TOKEN` in the environment, install `uv`, `ffmpeg`, `libegl1`, `libgl1`, and `libosmesa6`. The setup command installs the authors' Python 3.10 CUDA 12.8 runtime in an isolated venv and downloads the pinned models and simulator assets. A Colab run needs a GPU with native BF16 support.

```bash
bash scripts/miniwam_colab.sh setup
RUNS=/content/drive/MyDrive/ece472/miniwam-runs
bash scripts/miniwam_colab.sh smoke "$RUNS"
bash scripts/miniwam_colab.sh pilot "$RUNS"
bash scripts/miniwam_colab.sh sweep "$RUNS"
```

The full sweep uses **20 vs. 10 denoising steps**, **10 executed actions per prediction**, and **10 Object tasks × 3 starting states per setting**. Both settings use the same state indices and seeds. `TASK_IDS="0 7" TRIALS=2` overrides the task set and trial count for a smaller run. Pick a fresh output directory when changing the recipe.

If EGL fails to initialize, try `MUJOCO_GL=osmesa bash scripts/miniwam_colab.sh smoke "$RUNS"`. OSMesa renders on the CPU while MiniWAM runs inference on CUDA.

### Runtime and resuming

- The 60-episode sweep has no measured A100 time yet. Budget **30–60 minutes after setup** provisionally. The laptop took roughly 30–46 seconds per episode on the two pilot tasks, excluding model setup. The A100 will change GPU inference time, while simulator rendering and Drive I/O still contribute. Time the four-episode pilot and use roughly `15 × pilot time` to plan the full sweep.
- With **Colab Pro**, keep the notebook connected during a run. Ordinary Colab sessions can expire. **Pro+** offers background execution with sufficient compute units, for up to 24 hours. For an unattended scheduled batch job, use Amarel Slurm or Colab Enterprise. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html#how-long-can-notebooks-run-in-colab) · [Colab Enterprise scheduling](https://docs.cloud.google.com/colab/docs/schedule-notebook-run)
- After a VM reset, rerun setup at the same checkout path and rerun the same command against the same Drive folder. Completed tasks are skipped, and the evaluator resumes recorded trials within the active task. Work in an episode that had yet to finish can be lost. Keep one writer per output directory.

## Linux with Conda

With the [authors' system dependencies](https://github.com/J1dan/MiniWAM-release/blob/15bac366d200a2bda4374dd7a9f9640a0ac6b35a/docs/install.md) and Conda installed, use `hf auth login` with a token authorized for DINOv3.

```bash
bash scripts/miniwam.sh fetch
bash scripts/miniwam.sh env
bash scripts/miniwam.sh encoder
bash scripts/miniwam.sh eval libero_object 0 runs/miniwam-object 1
```

The wrapper defaults to the authors' release settings: 16 predicted actions, 10 actions between replans, 20 denoising steps and BF16 policy inference. Task 0 picks up the alphabet soup can and puts it in a basket. The upstream evaluator saves an MP4 and summary under the run directory. For smoke testing, use one episode before scaling up. The authors also provide a [milk pick-and-place replay](https://j1dan.github.io/MiniWAM/assets/plus-light.mp4).

## Text and images for an RPent adapter

- Each standard LIBERO task has a cached UMT5-XXL embedding of shape `[128, 4096]` and a Boolean attention mask of shape `[128]`. The upstream lookup requires the **exact** instruction and the correct suite key, such as `libero_object_no_noops_lerobot`. Use the simulator's canonical task text for the first integration check.
- RPent can emit new instructions. For those strings, encode them once with the authors' pinned tokenizer, UMT5-XXL weights, and prompt template, then cache the result. The cached-feature evaluation path can otherwise run without loading the 11 GB text encoder. The DINOv3 image encoder still processes both current cameras at every policy call.
- Match MiniWAM's own preprocessing and action units. The release rotates raw LIBERO cameras once and resizes them to 224×224, uses eight proprioceptive values, and denormalizes seven action values with its saved statistics and gripper convention. Check chunk values on the same inputs and fixed policy noise before testing closed-loop behavior. The SmolVLA processors use their own checkpoint statistics and camera contract.

The wrapper runs the standalone evaluator. The adapter can reuse the upstream policy loader and these contracts when the project adds RPent.

## Action-only Mamba study

The 12 action blocks each add a zero-initialized residual adapter after the mixed-attention residual and before cross-attention. Each adapter projects 768 channels to 256 and runs a shared Mamba-1 scan in both directions over the 16 action tokens. The two directions are summed before the output projection. The implementation uses the same PyTorch mixer as the SmolVLA study.

The completed high-noise MiniWAM control updates the world and context branches too. The architecture study uses a separate dense control that freezes those branches in both arms. Both start independently from the released Stage-2 LIBERO checkpoint and use the cached Object and Spatial data, native action shift 5, LR `5e-5`, 250 warmup updates, effective batch 256, and seed 42. Full runs target 5,000 updates with a save every 1,000.

For a local integration check from this project's root, use the MiniWAM Python environment:

```bash
python -m scripts.smoke_miniwam_mamba MINIWAM_ROOT RELEASED_LIBERO_CHECKPOINT
```

Use [the training job](../scripts/amarel/miniwam-mamba-study.sbatch) with arguments `PROJECT RELEASE {dense|mamba} RUN_DIR [UPDATES] [SAVE_EVERY]`. To test resume, first use `2 2`, then use `200 100` with the same run directory. Set `OVERFIT_ONE_BATCH=1` for a separate 300-update smoke. Check optimizer continuity and use the 200-update throughput to budget the 5,000-update runs.

Use [the eval job](../scripts/amarel/miniwam-mamba-eval.sbatch) with arguments `PROJECT RELEASE CHECKPOINT OUTPUT`. Set `TASK_IDS="0 7" TRIALS=2 EVAL_HORIZONS=10` for the short rollout check and use an `afterok` dependency on the corresponding training job. The default sweep uses all 10 Object tasks, five starts per task, 20 denoising steps, and `k=5,10,16`.

The eval saves executed controller actions and chunk boundaries per episode. Command jerk is the RMS magnitude of the second difference of the delta commands, in per-step units. Boundary jump is the mean magnitude of the first difference across chunk boundaries. Translation and rotation are reported separately and exclude gripper commands.

For RPent's MiniWAM server, load either checkpoint through `policies.miniwam_mamba.load_miniwam_policy` with the repo and pinned MiniWAM checkout on the import path. The checkpoint's `config.yaml` carries the adapter metadata. Keep the existing camera, text-cache, and environment action adapters.

After the full adapter run and verification, `python scripts/push_ckpt.py miniwam mamba RUN_DIR --namespace PRIVATE_NAMESPACE` uploads the 1,000-update saves and final checkpoint to `miniwam-libero-mamba` in that private namespace.
