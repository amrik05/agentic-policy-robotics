"""One worker per episode. stdout is reserved for framed numerical data."""
import io, os, sys, struct, time
from pathlib import Path
import numpy as np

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
    for key, name in [('main_images','image'), ('wrist_images','image2')]:
        image = obs[key]
        if image.shape != (1,256,256,3) or image.dtype != np.uint8:
            raise ValueError(key)
        # RLinf already rotated both views into training orientation.
        batch['observation.images.'+name] = image.transpose(0,3,1,2).astype('float32') / 255
    state = obs['states']
    if state.shape != (1,8) or not np.isfinite(state).all():
        raise ValueError("Invalid state")
    batch['observation.state'] = state.astype('float32')
    return batch

def main():
    out = sys.stdout.buffer
    sys.stdout = sys.stderr
    seed, k = map(int, sys.argv[1:3])
    fake = '--synthetic' in sys.argv
    if not fake:
        if not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURM_STEP_ID"):
            raise RuntimeError("Launch within a GPU Slurm step")
        import torch
        # Match the working standalone launcher for this torch/LeRobot pair.
        def no_compile(model=None, *args, **kwargs):
            return (lambda fn: fn) if model is None else model
        torch.compile = no_compile
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        path = 'HuggingFaceVLA/smolvla_libero'
        policy = SmolVLAPolicy.from_pretrained(path).to('cuda').eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
        policy.reset()
        torch.manual_seed(seed)

        params = sum(p.numel() for p in policy.parameters())

        print("METRIC model_parameters=", params,
              sep="", file=sys.stderr, flush=True)

        print("METRIC gpu_name=",
              torch.cuda.get_device_name(0),
              sep="", file=sys.stderr, flush=True)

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
        if len(task)!=1 or not task[0].strip():
            raise ValueError("One instruction required")
        if fake:
            actions = np.zeros((1,50,7), dtype=np.float32)
            actions[:,:,0] = batch['observation.images.image'][0,0,0,0]
            actions[:,:,1] = batch['observation.images.image2'][0,1,0,0]
            actions[:,:,2] = np.arange(50)/50
        else:
            with torch.inference_mode():
                x = {key:torch.from_numpy(value) for key,value in batch.items()}
                x['task'] = task
                pred = policy.predict_action_chunk(pre(x))
                actions = post(pred.flatten(0,1)).reshape(pred.shape).float().cpu().numpy()
        if actions.shape != (1,50,7) or not np.isfinite(actions).all():
            raise ValueError(f"Unexpected predictions {actions.shape}")
        elapsed = time.perf_counter()-start

        if not fake:
            print(
                "METRIC peak_allocated_mb=",
                round(torch.cuda.max_memory_allocated()/1024**2,2),
                sep="", file=sys.stderr, flush=True
            )

            print(
                "METRIC peak_reserved_mb=",
                round(torch.cuda.max_memory_reserved()/1024**2,2),
                sep="", file=sys.stderr, flush=True
            )

        send(out, actions=actions[:,:k], seconds=elapsed)

if __name__ == '__main__':
    main()
