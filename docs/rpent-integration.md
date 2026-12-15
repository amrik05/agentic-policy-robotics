# RPent Integration

## Policy adapters

- adapters/rpc_bridge.py: RPent-compatible RPC facade.
- adapters/smolvla_worker.py: SmolVLA inference worker.
- adapters/miniwam_worker.py: MiniWAM inference worker.

## Cluster execution

- scripts/amarel/: Amarel Slurm jobs and evaluation utilities.
- scripts/rpent/: Local planner launchers, relay, and summaries.

## Harness configurations

- Original RPent with Pi0.5.
- SmolVLA and MiniWAM replacements, k=5.
- Experimental k=10 execution configuration.
- Experimental SAM3-assisted grasping patch.

## Validation status

Both smaller policy adapters successfully execute inference
inside RPent. Standard LIBERO compression evaluation is complete.

LIBERO-Pro grasp reliability remains unresolved.
Increasing execution chunk size did not resolve the issue.
SAM3 assistance is implemented but has not been validated
because the online planner reached its API spending limit.

Cluster scripts may contain deployment-specific absolute paths.
Model weights, credentials, datasets and environments are
intentionally excluded from Git.
