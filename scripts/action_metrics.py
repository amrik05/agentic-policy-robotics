"""Compute motion metrics on executed controller commands."""

import numpy as np

MOTION_FIELDS = (
    "translation_jerk_rms", "rotation_jerk_rms",
    "translation_boundary_jump_mean", "rotation_boundary_jump_mean",
)


def motion_metrics(actions, chunk_starts):
    values = np.asarray(actions, dtype=np.float64).reshape(-1, 7)
    boundaries = [start - 1 for start in chunk_starts if 0 < start < len(values)]
    jumps = np.diff(values, axis=0)[boundaries]
    second_differences = np.diff(values, n=2, axis=0)
    result = {}
    for label, dimensions in (("translation", slice(0, 3)), ("rotation", slice(3, 6))):
        jerk = np.linalg.norm(second_differences[:, dimensions], axis=1)
        jump = np.linalg.norm(jumps[:, dimensions], axis=1)
        result[f"{label}_jerk_rms"] = float(np.sqrt(np.mean(jerk**2))) if jerk.size else None
        result[f"{label}_boundary_jump_mean"] = float(jump.mean()) if jump.size else None
    return result


class MotionTrace:
    def __init__(self, env):
        self.env = env
        self.actions = []
        self.chunk_starts = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        if self.chunk_starts:
            self.actions.append(np.asarray(action, dtype=float).tolist())
        return self.env.step(action)
