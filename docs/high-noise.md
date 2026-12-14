# High-noise post-training sweep

The pinned SmolVLA parent for this experiment is [HuggingFaceVLA/smolvla_libero](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102), the full text-depth checkpoint. The existing quick start uses a separate 16-layer policy. MiniWAM starts from the [released Stage-2 LIBERO checkpoint](https://huggingface.co/J1dan/MiniWAM/tree/df15bb160e98b384440904d75422627ff2c44087).

For both models, normalized time 1 is pure noise. Use the native SmolVLA Beta distribution (including its endpoint offset), or sample uniform time and apply the specified shift. MiniWAM uses native shift 5 in both branches. The shift-8 variant changes only the action training scheduler. Its native training-weight normalization also follows that scheduler. World training and both inference grids use shift 5. SmolVLA keeps its original inference solver and saved processors.

| Policy | Schedules | LR | Warmup | Optimizer updates | Global batch | Seed |
| --- | --- | --- | --- | --- | --- | --- |
| SmolVLA | Beta control, 5, 8 | 3e-5 | 500 | 10,000 | 64 | 42 |
| MiniWAM | Native 5 control, 8 | 5e-5 | 250 | 5,000 | 256 | 42 |

Both launchers use BF16 autocast. SmolVLA keeps the released freeze flags, including a trainable state projection. The repo-local time config is saved as `schedule.json` beside the stock-compatible policy config. LeRobot names checkpoint directories by microstep, so use the sidecar's optimizer-update `step` when comparing with MiniWAM. MiniWAM records the action training and inference shifts in `config.yaml` and strict-loads the Stage-2 parent before starting a fresh optimizer.

## Stage the inputs

- Prepare a SmolVLA environment, then run `bash train/fetch_smolvla_parent.sh /path/to/smolvla-parent`. Cache `lerobot/libero@a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4` in the dataset root used for training.
- Download `libero_object_no_noops_lerobot.tar.gz` and `libero_spatial_no_noops_lerobot.tar.gz` from `yuanty/LIBERO-fastwam@ee018b997c430bb12b5bf3c892d744798c5a2f91`. Verify them against the checksums in the [pinned MiniWAM data guide](https://github.com/J1dan/MiniWAM-release/blob/15bac366d200a2bda4374dd7a9f9640a0ac6b35a/docs/data.md), then extract them under the same root. Use `bash data/extract_miniwam_libero.sh MINIWAM_ROOT DATA_ROOT FEATURES_ROOT` on a GPU with MiniWAM's data dependencies. Stage the Goal and Long (`libero_10`) archives' `data` and `meta` directories as well to recover the released normalization across all four suites. The extractor embeds images from Object and Spatial only. Set `MINIWAM_INSTRUCTION_CACHE` to the released `libero_instruction_features.pt` to reuse the exact cached prompts during extraction and evaluation. The trainer checks the extracted normalization against the parent before training.
- Keep prepared inputs on Amarel scratch and use the login node for downloads. GPU evaluation works offline after assets are ready.

## Smoke checklist

1. From the repo root, run `python -m train.smoke_schedule distribution --upstream MINIWAM_ROOT` and the `smolvla` and `miniwam` parity modes with `--parent` pointing at the pinned releases. The fixed observations are synthetic. MiniWAM uses its released text cache and fixed visual features.
2. Run each training launcher with `--overfit-one-batch --steps 300` on a real prepared batch. Use the same microbatch for a model's schedules. Observe the loss curve.
3. Time a separate normal 200-update run with `--steps 200 --save-every 100`. Read optimizer updates per second from `throughput.json`. Resume from the step-100 checkpoint with the same run settings. Compare restored optimizer and training-step state before letting it continue.
4. Run `TASK_IDS="0 7" TRIALS=2 DENOISE_STEPS=10 bash scripts/eval_quick.sh smolvla CHECKPOINT OUTPUT` on the 200-update SmolVLA policy. For MiniWAM use `DENOISE_STEPS=20` and the MiniWAM environment. Set `MINIWAM_TEXT_FEATURE_CACHE` to the released cache if evaluating a downloaded checkpoint without that file.
5. Review the smoke results before any long submission. The default quick-eval recipe is all 10 Object tasks × 5 starts at the sweep's denoising step counts.

Generate the five Amarel scripts with `python train/plan_amarel.py --release CLUSTER_RELEASE --outputs CLUSTER_OUTPUTS --jobs jobs --smolvla-rate RATE --miniwam-rate RATE`. Supply measured optimizer updates per second from the 200-update runs. Each script requests one GPU and 1.5× estimated wall time, rounded up to the next minute. The launchers look for the latest saved checkpoint on rerun.

After approval and completion of the full training jobs, `python scripts/push_ckpt.py MODEL SCHEDULE RUN_DIR --namespace YOUR_HF_NAMESPACE` publishes the 2,000-update checkpoints and final checkpoint as version tags in a private model repository. Model cards include data and checkpoint provenance. The upload selects the model and inference metadata. Keep optimizer state and the upstream prompt cache in your run storage.

## Metrics to keep

- `training_metrics.jsonl` records per-optimizer-update loss, loss components, learning rate, gradient norm, elapsed time, and peak PyTorch VRAM. Each restart appends a new attempt ID and its starting update. Use the attempt IDs to distinguish work replayed from an older checkpoint.
- `throughput.json` records completed optimizer updates and end-to-end updates per second. Use the 200-update run for the Slurm budget and retain the Slurm job ID, GPU type, code commit, and checkpoint metadata.
- Quick eval writes per-start success, episode steps and wall time, prediction count, first/median/p95 prediction latency, and task-level peak VRAM to CSV. It prints Wilson 95% intervals. Recovered trials without an episode profile use the available task-level metrics.
