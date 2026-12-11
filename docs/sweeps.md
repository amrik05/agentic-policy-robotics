# Policy sweep and training checks

Run a small headless check on WSL, then scale the same run definitions on Colab or Amarel. Use one worker per GPU initially. Record GPU type, simulator version, driver, and renderer. Compare latency on the same hardware.

## Standalone

See the root README for SmolVLA setup and [the MiniWAM instructions](miniwam.md) for its separate environment. For the INT8 case, install `torchao==0.18.0` in the environment running that policy and check that a CUDA prediction succeeds. Our WSL compatibility install uses PyTorch 2.15. The authors' separate MiniWAM PyTorch environment needs its own compatibility check.

```bash
export TASK_IDS="0 7"
bash scripts/sweep_libero.sh smolvla libero_object 10 10 none 1 runs/smol-stock
bash scripts/sweep_libero.sh smolvla libero_object 8 10 none 1 runs/smol-8
bash scripts/sweep_libero.sh smolvla libero_object 5 10 none 1 runs/smol-5
bash scripts/sweep_libero.sh smolvla libero_object 10 10 int8 1 runs/smol-ffn-int8
bash scripts/sweep_libero.sh miniwam libero_object 20 10 none 1 runs/mini-stock
bash scripts/sweep_libero.sh miniwam libero_object 18 10 none 1 runs/mini-18
bash scripts/sweep_libero.sh miniwam libero_object 10 10 none 1 runs/mini-10
bash scripts/sweep_libero.sh miniwam libero_object 20 10 int8 1 runs/mini-ffn-int8
```

INT8 stores action expert feed-forward weights and per-row scales compactly. The tested TorchAO eager path casts the weights for floating-point matrix multiplication, so compare actual latency and peak VRAM before drawing any speed conclusions. MiniWAM's world expert and visual encoder are outside the INT8 filter. Both runners keep the saved language and action preprocessing.

For a larger pilot, select all ten Object tasks with `TASK_IDS="0 1 2 3 4 5 6 7 8 9"` and use three trials per task. Write a fresh output directory for each configuration. The two evaluators retain their native seeding conventions. Within each policy the starting-state order and seeds are fixed across settings. Check simulator assets and reset conventions before treating the result as a cross-policy comparison.

## Trained SmolVLA variants

```bash
export HF_HOME="$PWD/.cache/huggingface"
HF_HUB_OFFLINE=1 .venv/bin/python scripts/prepare_narrow_smolvla.py .cache/checkpoint runs/narrow-init --width 0.5
.venv/bin/python scripts/smoke_smolvla_variants.py narrow --checkpoint runs/narrow-init
.venv/bin/python scripts/smoke_smolvla_variants.py mamba-block
bash scripts/posttrain_smolvla.sh .cache/checkpoint runs/dense-posttrain-200
bash scripts/posttrain_smolvla.sh runs/narrow-init runs/narrow-posttrain-200
```

The narrower checkpoint slices the stock expert weights, keeps the VLM and processors, and freezes the VLM for expert post-training. Post-train this initializer and the dense parent with identical data, seeds, update count, batch sizes, and trainable module choices. The synthetic smoke verifies load, action shape, and gradients. The 200-step commands are training bring-up runs for a GPU runtime. Verify the first real batch and checkpoint resume there before increasing the budget.

The Mamba smoke exercises a causal action-token mixer and checks its gradients. A policy variant still needs the mixer wired into the expert self-attention blocks, with the VLM and expert cross-attention retained, and the new mixer weights post-trained. The PyTorch reference implementation can verify the block locally. Benchmark the optimized CUDA implementation on the target GPU after integration.
