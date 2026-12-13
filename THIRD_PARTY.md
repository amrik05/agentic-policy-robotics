# Third-party dependencies

The runners download upstream artifacts. [requirements.txt](requirements.txt) pins the SmolVLA Python dependencies. [versions.sh](scripts/versions.sh) pins the downloaded assets and their checkpoint digests.

| Dependency | Revision used |
| --- | --- |
| [LeRobot](https://github.com/huggingface/lerobot/tree/410c095eacc0011d998a73383eb94abed2715af0) | `410c095eacc0011d998a73383eb94abed2715af0` |
| [LIBERO for MiniWAM](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) | `8f1084e3132a39270c3a13ebe37270a43ece2a01` |
| [LIBERO assets for LeRobot](https://huggingface.co/datasets/lerobot/libero-assets/tree/0b3ea86be5fe169d0fd036ae63d1070ec09e90f6) | `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6` |
| [SmolVLA LIBERO](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d) | `1611e7bf8e0769ca05e39c7604fdee32a96dd82d` |
| [MiniWAM](https://github.com/J1dan/MiniWAM-release/tree/15bac366d200a2bda4374dd7a9f9640a0ac6b35a) | `15bac366d200a2bda4374dd7a9f9640a0ac6b35a` |
| [MiniWAM checkpoint](https://huggingface.co/J1dan/MiniWAM/tree/df15bb160e98b384440904d75422627ff2c44087) | `df15bb160e98b384440904d75422627ff2c44087` |
| [DINOv3](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/tree/5931719e67bbdb9737e363e781fb0c67687896bc) | `5931719e67bbdb9737e363e781fb0c67687896bc`, gated |
| [RPent](https://github.com/RLinf/RPent) | Integration pin pending a verified adapter run |

Each teammate requests DINOv3 access separately. The released MiniWAM cache handles standard LIBERO prompts without a live UMT5-XXL model. Link to the upstream assets and check their applicable terms before sharing any derived checkpoints or prompt caches.
