# SmolVLA Integration with RPent

This directory contains the SmolVLA integration used
for the LIBERO-Pro experiments on Rutgers Amarel.

## Implementation

- SmolVLA RPC policy worker and server
- SAM3-assisted object localization
- Blended XY grasp guidance
- Native policy fallback
- Grasp verification and recovery
- GPU memory and inference latency measurements
- Slurm evaluation scripts

## Live evaluation results

- Total episodes: 10
- Successful episodes: 4
- Overall success rate: 40%
- Obj-S success rate: 2/5 (40%)
- Obj-T success rate: 2/5 (40%)
- Estimated API cost: $3.12
- GPU: NVIDIA L40S
- Measured policy parameters: 604,934,176
- Peak allocated policy memory: 1226.17 MiB
- Typical warm inference latency: approximately 224 ms

Results and four successful Flash recipes are stored
in results/smolvla-live/.

## Environment

The experiments used separate Python environments
for RPent and the SmolVLA policy worker.

The launch scripts expect RPent and eval2 to be
sibling directories in the Amarel project folder.
LIBERO-Pro, its runtime overlay, SAM3 checkpoints
and cached model weights must be provisioned separately.

API credentials, virtual environments and model
checkpoints are not included in this repository.

Four Flash plans were generated. Replay attempts exited with execution errors and were excluded from the evaluation results.
