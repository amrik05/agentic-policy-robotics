"""Local metrics for a single-GPU training attempt."""

import json
import math
import os
import socket
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import torch


class TrainingMetrics:
    def __init__(self, output: Path, start_update: int, model: str, config: dict):
        self.output = output
        self.update = start_update
        self.totals = defaultdict(float)
        self.count = 0
        self.started = self.previous_update = time.perf_counter()
        self.attempt = uuid4().hex
        self.provenance = {
            "event": "start", "attempt": self.attempt, "model": model, "start_update": start_update,
            "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "config": config,
        }

    def _write(self, row):
        # LeRobot validates the path at startup but may create it only at the first save.
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / "training_metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")

    def observe(self, losses):
        self.count += 1
        for name, value in losses.items():
            self.totals[name] += float(value)

    def log_update(self, *, lr, grad_norm=None):
        if self.count == 0:
            raise RuntimeError("An optimizer update was recorded without a training batch")
        if self.previous_update == self.started:
            self.provenance["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
            self._write(self.provenance)
        self.update += 1
        now = time.perf_counter()
        losses = {name: total / self.count for name, total in self.totals.items()}
        invalid_losses = sorted(name for name, value in losses.items() if not math.isfinite(value))
        self._write({
            "event": "update", "attempt": self.attempt, "step": self.update,
            "losses": {name: value for name, value in losses.items() if math.isfinite(value)},
            "nonfinite_losses": invalid_losses, "lr": float(lr),
            "grad_norm": float(grad_norm) if grad_norm is not None and math.isfinite(grad_norm) else None,
            "microbatches": self.count, "wall_seconds": now - self.started,
            "update_seconds": now - self.previous_update,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else None,
        })
        self.previous_update = now
        self.count = 0
        self.totals.clear()
