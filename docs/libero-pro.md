# LIBERO-Pro standalone

The frame smoke uses RLinf `release/v0.4` at `2348ece3df113874671478be1360ae3115b346e3`, `rlinf-liberopro==0.1.3`, and the [official Pro assets](https://huggingface.co/datasets/RLinf/LIBERO-PRO-assets/tree/e4b10c9adc5735c9c8776917527178e693ef10b3) at `e4b10c9adc5735c9c8776917527178e693ef10b3`. Use `RLinf` on the import path and point `LIBERO_CONFIG_PATH` to a Pro-specific config directory. Place the downloaded assets under the installed `liberopro/liberopro/assets` directory.

The [Harness VLA paper](https://arxiv.org/html/2607.08448v5#A3.SS2) defines the Object-T and Object-S cells. RLinf v0.4 accepts four Pro perturbations.

| Selector | Perturbation | Cell |
| --- | --- | --- |
| `lan` | Language variation | |
| `object` | Object attributes | |
| `swap` | Object positions | Object-S |
| `task` | Instruction or target redirection | Object-T |

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python scripts/libero_pro_first_frame.py \
  --suite libero_object --cell Object-T --perturbation task \
  --task-id 0 --seed 1 --trial-id 1 --output runs/pro-frames/Object-T/task-0
```

The runner saves scene and wrist images from RLinf's first observation after its reset settling period. Its JSON records the selected BDDL instruction, base instruction, task, seed, reset trial, asset checksums, and episode limit. The seed selects the perturbation instance in RLinf, and the trial selects the cached reset state. The policy contract consumes RLinf's already oriented images.
