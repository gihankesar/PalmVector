"""PalmVector v1. Unmirrored world landmarks and physical handedness in, 31 floats out."""
import numpy as np

from .articulation import extract
from .configuration import BASES, FINGERS, extract_configuration
from .local_geometry import extract_local

SCHEMA = "anatomical31-v1"
FEATURE_NAMES = (
    *(f"{finger}_dir_{axis}" for finger in FINGERS for axis in "xyz"),
    *(f"{finger}_compactness" for finger in FINGERS),
    *(f"{finger}_pip_deg" for finger in FINGERS),
    *(f"{finger}_dip_deg" for finger in FINGERS),
    "thumb_mcp_deg", "thumb_ip_deg", "thumb_direction_deg",
    "thumb_reference_angle_deg", "thumb_index_gap", "thumb_palm_gap", "spread",
)


def anatomical_vector(points, handedness: str) -> np.ndarray | None:
    """Return a flat float64 vector or None for unusable geometry or unknown side.

    Finger order is index, middle, ring, little. Distances are in palm widths.
    Both training and live inference must use this function and schema.
    """
    config = extract_configuration(points, handedness)
    if config is None:
        return None
    local = extract_local(points)
    features = extract(points)
    if local is None or features is None or features.articulation is None:
        return None

    # Subtraction creates a new array, leaving read-only local coordinates intact.
    bases = np.asarray(BASES)
    bones = local.coordinates[bases + 1] - local.coordinates[bases]
    lengths = np.linalg.norm(bones, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-9):
        return None
    directions = bones / lengths
    if handedness == "Left":
        directions[:, 2] *= -1

    thumb = features.articulation
    values = np.array([
        *directions.ravel(), *config.compactness, *features.pip, *features.dip,
        thumb.thumb_mcp, thumb.thumb_ip, features.thumb_direction,
        features.thumb_reference_angle, features.thumb_index_gap,
        features.thumb_palm_gap, features.spread,
    ], dtype=np.float64)
    if values.shape != (31,) or not np.isfinite(values).all():
        return None
    return values
