"""L2 measurements on unmirrored 3D world landmarks, right-hand convention."""
from dataclasses import dataclass
from math import atan2, degrees, hypot

import numpy as np

from .local_geometry import extract_local

FINGERS = ("index", "middle", "ring", "little")
BASES = (5, 9, 13, 17)
# Same normalized minimum segment length as articulation.extract.
MIN_BONE = 0.015


@dataclass(frozen=True)
class Configuration:
    """Each tuple follows FINGERS order. Angles describe the proximal bone."""
    elevation: tuple[float, ...]
    lateral: tuple[float | None, ...]
    compactness: tuple[float, ...]


def extract_configuration(points, handedness: str) -> Configuration | None:
    """Use the physical side of the hand. Unknown side or invalid hand returns None.

    Elevation is signed relative to the right-hand local normal. Lateral is
    measured from palm +Y towards +X (little finger). It is undefined for a
    proximal bone perpendicular to the palm. Compactness is 1 - chord/path.
    """
    if handedness not in ("Left", "Right"):
        return None
    local = extract_local(points)
    if local is None:
        return None

    sign = -1 if handedness == "Left" else 1
    elevation, lateral, compactness = [], [], []
    for base in BASES:
        finger = local.coordinates[base:base + 4]
        bones = np.diff(finger, axis=0)
        lengths = np.linalg.norm(bones, axis=1)
        if not np.isfinite(lengths).all() or lengths.min() < MIN_BONE:
            return None
        x, y, z = bones[0]
        planar = hypot(x, y)
        elevation.append(degrees(atan2(sign * z, planar)))
        # Numerical singularity guard, not an experimentally tuned cutoff.
        lateral.append(None if planar <= 1e-6 * lengths[0]
                       else degrees(atan2(x, y)))
        chord = np.linalg.norm(finger[-1] - finger[0])
        compactness.append(float(np.clip(1 - chord / lengths.sum(), 0, 1)))

    return Configuration(tuple(elevation), tuple(lateral), tuple(compactness))
