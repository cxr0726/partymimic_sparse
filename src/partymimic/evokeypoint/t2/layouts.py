"""Balanced T2 starts in the source table's coordinate frame (+Y is left)."""

import numpy as np

from ..ik import rotation
from ..walking import _yaw
from .plan import heading

LATERAL_BINS = 6
HALF_SPAN_M = 0.36
DEPTH_M = (-0.210, -0.145)
SPAWN_LIMITS = (0.10, 0.14, 8.0)  # table X, table Y, relative heading in degrees


def moderate_layout(skill, seed, index):
    """One draw per lateral bin in each consecutive block of six indices.

    The stream for a case is independent of scheduling, successes and retries.
    Preserve the demonstrated poses of both tables and the destination box.
    """
    if index < 0 or seed < 0:
        raise ValueError("Expected nonnegative layout seed and index")
    anchors = {k: np.array(v, dtype=float) for k, v in skill["anchors"].items()}
    spawn = np.array(skill["root_pose"], dtype=float)
    table = anchors["source_table"]
    frame = heading(_yaw(table))
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    bin_id = index % LATERAL_BINS
    width = 2 * HALF_SPAN_M / LATERAL_BINS
    y = -HALF_SPAN_M + width * (bin_id + rng.uniform())
    x = rng.uniform(*DEPTH_M)
    anchors["bottle"][:2] = table[:2] + frame.apply([x, y, 0])[:2]
    limits = np.asarray(SPAWN_LIMITS)
    dx, dy, angle = rng.uniform(-limits, limits)
    spawn[:2] += frame.apply([dx, dy, 0])[:2]
    spawn[3:] = (heading(np.deg2rad(angle)) * rotation(spawn[3:])).as_quat(
        scalar_first=True
    )
    return (
        anchors,
        spawn,
        {
            "profile": "moderate",
            "index": index,
            "seed": seed,
            "lateral_bin": bin_id,
            "bottle_table_xy_m": [float(x), float(y)],
            "spawn_table_delta_xy_m": [float(dx), float(dy)],
            "spawn_delta_yaw_deg": float(angle),
        },
    )
