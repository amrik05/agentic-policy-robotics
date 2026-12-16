"""One worker per episode. stdout is reserved for numerical data."""

import io
import os
import sys
import struct
import time
from pathlib import Path

import numpy as np


# These two functions allow server.py and worker.py to exchange data.
# The first 4 bytes tell the receiver how much data to read.
def send(stream, **fields):
    buf = io.BytesIO()
    np.savez(buf, **fields)
    stream.write(struct.pack("!I", buf.tell()))
    stream.write(buf.getbuffer())
    stream.flush()


def receive(stream):
    header = stream.read(4)

    if not header:
        raise EOFError

    size, = struct.unpack("!I", header)

    if size > 8_000_000:
        raise ValueError("Oversized message")

    with np.load(io.BytesIO(stream.read(size)), allow_pickle=False) as data:
        return dict(data)


def inputs(obs):
    batch = {}

    for key, name in [('main_images', 'image'), ('wrist_images', 'image2')]:
        image = obs[key]

        if image.shape != (1, 256, 256, 3) or image.dtype != np.uint8:
            raise ValueError(key)

        # Here we change the image dimensions and scale the pixel values
        # to match the input format expected by SmolVLA.
        batch['observation.images.' + name] = (
            image.transpose(0, 3, 1, 2).astype('float32') / 255
        )

    state = obs['states']

    if state.shape != (1, 8) or not np.isfinite(state).all():
        raise ValueError("Invalid state")

    batch['observation.state'] = state.astype('float32')

    return batch


def main():
    # This allows us to Keep stdout for sending data and use stderr for printed messages.
    out = sys.stdout.buffer
    sys.stdout = sys.stderr

    seed, k = map(int, sys.argv[1:3])
    fake = '--synthetic' in sys.argv

    if not fake:
        # Here we had to make sure the model is running inside an allocated Slurm step on Amarel.
        if not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURM_STEP_ID"):
            raise RuntimeError("Launch within a GPU Slurm step")

        import torch

        # This bypasses torch.compile to maintain compatibility with
        # the Torch and LeRobot versions used in the standalone setup.
        def no_compile(model=None, *args, **kwargs):
            if model is None:
                return lambda fn: fn
            return model

        torch.compile = no_compile

        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        # Here we load the pretrained LIBERO checkpoint onto the GPU.
        path = 'HuggingFaceVLA/smolvla_libero'
        policy = SmolVLAPolicy.from_pretrained(path).to('cuda').eval()

        pre, post = make_pre_post_processors(
            policy.config,
            pretrained_path=path
        )

        policy.reset()
        torch.manual_seed(seed)

        params = sum(p.numel() for p in policy.parameters())

        print(
            "METRIC model_parameters=", params,
            sep="", file=sys.stderr, flush=True
        )

        print(
            "METRIC gpu_name=",
            torch.cuda.get_device_name(0),
            sep="", file=sys.stderr, flush=True
        )

        torch.cuda.reset_peak_memory_stats()

    send(out, ready=True)

    while True:
        try:
            obs = receive(sys.stdin.buffer)
        except EOFError:
            return

        start = time.perf_counter()

        batch = inputs(obs)
        task = obs['task_descriptions'].tolist()

        if len(task) != 1 or not task[0].strip():
            raise ValueError("One instruction required")

        # Synthetic actions let us test the connection without loading SmolVLA.
        if fake:
            actions = np.zeros((1, 50, 7), dtype=np.float32)
            actions[:, :, 0] = batch['observation.images.image'][0, 0, 0, 0]
            actions[:, :, 1] = batch['observation.images.image2'][0, 1, 0, 0]
            actions[:, :, 2] = np.arange(50) / 50

        else:
            with torch.inference_mode():
                x = {
                    key: torch.from_numpy(value)
                    for key, value in batch.items()
                }

                x['task'] = task

                # Here the model predicts the actions, which are then
                # converted back into the format needed by the harness.
                pred = policy.predict_action_chunk(pre(x))
                actions = post(pred.flatten(0, 1))
                actions = actions.reshape(pred.shape).float().cpu().numpy()

        if actions.shape != (1, 50, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Unexpected predictions {actions.shape}")

        elapsed = time.perf_counter() - start

        # These measurements are recorded to compare GPU memory usage
        # between SmolVLA and the other models.
        if not fake:
            print(
                "METRIC peak_allocated_mb=",
                round(torch.cuda.max_memory_allocated() / 1024**2, 2),
                sep="", file=sys.stderr, flush=True
            )

            print(
                "METRIC peak_reserved_mb=",
                round(torch.cuda.max_memory_reserved() / 1024**2, 2),
                sep="", file=sys.stderr, flush=True
            )

        # SmolVLA predicts 50 actions, but we only return the first k
        # so the robot can make another prediction as the scene changes.
        send(out, actions=actions[:, :k], seconds=elapsed)


if __name__ == '__main__':
    main()