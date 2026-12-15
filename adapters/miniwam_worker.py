import sys
import pickle
import struct
import os
from pathlib import Path
from functools import lru_cache

wire = sys.stdout.buffer
sys.stdout = sys.stderr

import numpy as np
import torch
import torch.nn.functional as F

P = Path("/scratch/aak301/agentic-policy-robotics")
ROOT = P / "releases/MiniWAM-15bac36"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "LIBERO"))
sys.path.insert(0, str(ROOT / "scripts/eval"))

import eval_libero_miniwam as ev

checkpoint = sys.argv[1]
steps = int(sys.argv[2])
k = int(sys.argv[3])

device = torch.device("cuda:0")
dtype = torch.bfloat16

policy = ev.load_policy(
    checkpoint, device=device, dtype=dtype
)
model = policy.model
cfg = policy.config
model_cfg = cfg["model"]

horizon = int(cfg["data"]["action_horizon"])
assert k <= horizon

# Use the original visual encoder.
visual = model_cfg["visual_encoder"]

encoder = ev.DINOv3FrameEncoder(
    architecture=visual.get("architecture", "vitb16"),
    pretraining=visual.get("pretraining", "lvd1689m"),
    model_id=visual["model_id"],
    revision=visual.get("revision"),
    input_size=visual.get("input_size", 224),
    frozen=True
).to(device=device, dtype=torch.float32).eval()

# Reuse LIBERO-Object training statistics for Pro.
dataset = "libero_object_no_noops_lerobot"

stats = ev.select_statistics(
    policy.statistics, dataset, policy.path
)

lo, hi, constant, mode = ev.get_action_bounds(
    stats, policy.path
)

lo = torch.tensor(lo, device=device, dtype=torch.float32)
hi = torch.tensor(hi, device=device, dtype=torch.float32)
constant = torch.tensor(
    constant, device=device, dtype=torch.bool
)

proprio_stats = stats["proprio"]

# Arbitrary RPent instructions, using the original
# MiniWAM prompt template and UMT5 implementation.
text_encoder, tokenizer = ev.load_text_encoder_model(
    str(P / "checkpoints/umt5/models_t5_umt5-xxl-enc-bf16.pth"),
    str(P / "checkpoints/umt5/tokenizer"),
    128,
    device,
    dtype
)

@lru_cache(maxsize=256)
def text_features(prompt):
    context, mask = ev.encode_text(
        text_encoder, tokenizer, prompt, device, dtype
    )
    return (
        context.unsqueeze(0).to(device=device, dtype=dtype),
        mask.unsqueeze(0).to(device=device, dtype=torch.bool)
    )

def encode_image(image):
    image = torch.from_numpy(
        np.ascontiguousarray(image)
    ).permute(0, 3, 1, 2).float() / 255.0

    image = F.interpolate(
        image,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    image = image.to(device) * 2.0 - 1.0

    return encoder.encode_for_miniwam(image).unsqueeze(1)

@torch.inference_mode()
def predict(obs):
    prompt = obs["task_descriptions"][0]

    text, mask = text_features(prompt)

    main = encode_image(obs["main_images"])
    wrist = encode_image(obs["wrist_images"])

    present = torch.ones(
        (1, 1), dtype=torch.bool, device=device
    )

    state = np.asarray(
        obs["states"][0], dtype=np.float32
    )
    assert state.shape == (8,), state.shape

    state = ev.normalize_proprio(state, proprio_stats)

    state = torch.from_numpy(state).unsqueeze(0).to(
        device=device, dtype=dtype
    )

    actions = model.infer(
        z_t_main=main,
        main_present=present,
        z_t_wrist=wrist,
        wrist_present=present,
        text_embeds=text,
        text_mask=mask,
        proprio=state,
        action_horizon=horizon,
        num_inference_steps=steps,
        seed=42
    )

    actions = ev.denormalize_clipped_actions(
        actions.squeeze(0).to(device=device, dtype=dtype),
        lo, hi, constant
    ).float().cpu().numpy()

    # Exact gripper conversion from standalone eval.
    actions[..., -1] = actions[..., -1] * 2.0 - 1.0
    actions = ev.invert_gripper_action(actions)
    actions[..., -1] = np.sign(actions[..., -1])

    result = actions[None, :k].astype(np.float32)

    assert result.shape == (1, k, 7), result.shape
    assert np.isfinite(result).all()

    return result

def send(value):
    data = pickle.dumps(value)
    wire.write(struct.pack("!Q", len(data)))
    wire.write(data)
    wire.flush()

print("MiniWAM loaded:", checkpoint, file=sys.stderr)
print("Parameters:", sum(p.numel() for p in model.parameters()),
      file=sys.stderr)

send("ready")

while True:
    header = sys.stdin.buffer.read(8)
    if not header:
        break

    obs = pickle.loads(
        sys.stdin.buffer.read(struct.unpack("!Q", header)[0])
    )

    try:
        send(predict(obs))
    except Exception:
        import traceback
        send({"error": traceback.format_exc()})
