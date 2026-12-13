"""Shared policy API for standalone and RPent adapters."""

from typing import Protocol, Self, TypedDict

import numpy as np
from numpy.typing import NDArray


class Observation(TypedDict):
    scene_rgb: NDArray[np.uint8]
    wrist_rgb: NDArray[np.uint8]
    proprio: NDArray[np.float32]


class PolicyInfo(TypedDict):
    revision: str
    total_params: int | None
    active_params: int | None
    encoder_params: int | None
    denoising_steps: int
    chunk_size: int
    k: int
    dtype: str
    seed: int


class Policy(Protocol):
    @classmethod
    def load(cls, checkpoint: str, **knobs: str | int) -> Self: ...

    def predict(self, obs: Observation, prompt: str) -> NDArray[np.float32]: ...

    def info(self) -> PolicyInfo: ...
