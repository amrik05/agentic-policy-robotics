# MiniWAM on LIBERO

MiniWAM runs in the authors' Python 3.10 Conda environment. SmolVLA uses a separate Python 3.12 environment in this repo. See the [MiniWAM release instructions](https://github.com/J1dan/MiniWAM-release/blob/15bac366d200a2bda4374dd7a9f9640a0ac6b35a/docs/install.md) for the Conda and Linux system dependencies.

## Run a pick-and-place episode

Request access to the exact [DINOv3 ViT-B/16 encoder](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). Once granted, use `hf auth login` with a read token from that account. On Colab, add `HF_TOKEN` to notebook secrets, grant the notebook access, and export it to child processes with `os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")` after importing `os` and `from google.colab import userdata`. Keep credentials out of the repository.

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
