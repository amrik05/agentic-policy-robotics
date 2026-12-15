import sys
import pickle
import struct
import numpy as np

# Keep stdout reserved for the worker protocol.
wire = sys.stdout.buffer
sys.stdout = sys.stderr

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from torch.nn.functional import interpolate

checkpoint = sys.argv[1]
steps = int(sys.argv[2])
k = int(sys.argv[3])

cfg = PreTrainedConfig.from_pretrained(
    checkpoint, cli_overrides=["--device=cuda"]
)
cfg.num_steps = steps
cfg.n_action_steps = k

policy = SmolVLAPolicy.from_pretrained(
    checkpoint, config=cfg
).cuda().eval()

pre, post = make_pre_post_processors(
    cfg, pretrained_path=checkpoint
)

keys = list(cfg.image_features)
assert len(keys) == 2, keys
assert all(x in keys for x in (
    "observation.images.image",
    "observation.images.image2"
)), keys

print("Loaded:", checkpoint, file=sys.stderr)
print("Parameters:", sum(p.numel() for p in policy.parameters()),
      file=sys.stderr)

def send(value):
    data = pickle.dumps(value)
    wire.write(struct.pack("!Q", len(data)))
    wire.write(data)
    wire.flush()

send("ready")

while True:
    header = sys.stdin.buffer.read(8)
    if not header:
        break

    obs = pickle.loads(
        sys.stdin.buffer.read(struct.unpack("!Q", header)[0])
    )

    try:
        batch = {
            "task": obs["task_descriptions"],
            "observation.state": torch.as_tensor(
                obs["states"], dtype=torch.float32
            )
        }

        for source, target in [
            ("main_images", "observation.images.image"),
            ("wrist_images", "observation.images.image2")
        ]:
            image = torch.from_numpy(
                np.ascontiguousarray(obs[source])
            ).float().permute(0, 3, 1, 2) / 255.0

            batch[target] = interpolate(
                image, size=(256, 256),
                mode="bilinear", align_corners=False
            )

        with torch.inference_mode():
            policy.reset()
            inputs = pre(batch)
            chunk = policy.predict_action_chunk(inputs)
            actions = torch.stack([
                post(chunk[:, i, :])
                for i in range(k)
            ], dim=1)

        result = actions.float().cpu().numpy()
        assert result.shape == (1, k, 7), result.shape
        assert np.isfinite(result).all()
        send(result)

    except Exception:
        import traceback
        send({"error": traceback.format_exc()})
