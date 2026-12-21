"""Structured hand landmark representation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HandLandmarks:
    """Landmark measurements for one detected hand."""

    image: np.ndarray
    world: np.ndarray
    handedness: str
    handedness_score: float
    width: int
    height: int
