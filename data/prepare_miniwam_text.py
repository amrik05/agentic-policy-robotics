"""Map released LIBERO prompt tensors to MiniWAM's per-episode extraction input."""

import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--max-episodes", type=int, default=-1)
    args = parser.parse_args()

    from miniwam.prompting import load_cached_instruction_features

    payload = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
    for dataset in args.datasets:
        provenance, = payload["source_provenance"][dataset]["declared_provenance"]
        metadata = args.data / dataset / "meta/episodes.jsonl"
        episodes = [json.loads(line) for line in metadata.read_text().splitlines()]
        if args.max_episodes > 0:
            episodes = episodes[:args.max_episodes]

        suite = args.output / dataset
        tensors = suite / "prompts"
        tensors.mkdir(parents=True, exist_ok=True)
        paths = {}
        for episode in episodes:
            instruction, = episode["tasks"]
            if instruction not in paths:
                context, mask = load_cached_instruction_features(args.cache, dataset, instruction, 128, 4096)
                if context.dtype != torch.bfloat16:
                    raise ValueError(f"Expected released BF16 context for {instruction!r}")
                tensor_path = tensors / f"{len(paths):02d}.pt"
                # Clone to keep each file's tensor storage limited to this one prompt.
                torch.save({"context": context.clone(), "mask": mask.clone()}, tensor_path)
                paths[instruction] = tensor_path.resolve()

            destination = suite / f"episode_{episode['episode_index']:06d}"
            destination.mkdir(exist_ok=True)
            link = destination / "text_embed.pt"
            if link.is_symlink():
                link.unlink()
            link.symlink_to(paths[instruction])
            (destination / "metadata.json").write_text(json.dumps({
                "dataset_name": dataset,
                "language_instruction": instruction,
                "text_provenance": provenance,
            }) + "\n")
        print(f"{dataset}: {len(paths)} released prompts for {len(episodes)} episodes")


if __name__ == "__main__":
    main()
