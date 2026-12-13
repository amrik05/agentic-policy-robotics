# Policy adapter contract

The shared [Python protocol](../policies/contract.py) specifies the planned adapter API. Existing standalone evaluators still use the upstream policy loaders.

- `load(checkpoint, **knobs)` loads weights and their preprocessing. Supported knob names are `denoising_steps`, `k`, `dtype`, and `seed`.
- `predict(obs, prompt)` receives scene RGB, wrist RGB, and the eight-dimensional LIBERO proprioceptive state. The caller sends upright HWC uint8 images. Both sides agree on the 180-degree camera rotation upstream of this boundary.
- Return an unnormalized, finite `[k, 7]` array in the environment's relative end-effector and gripper convention. Use the checkpoint's saved statistics and return the first `k` actions of the prediction.
- `info()` reports model revision, total/active/encoder parameter counts when measured, denoising steps, chunk length, `k`, dtype, and seed.

MiniWAM's stock instruction cache is keyed by the canonical prompt. New prompts need an offline cache built with the pinned upstream encoder and prompt template. See [MiniWAM setup](miniwam.md).
