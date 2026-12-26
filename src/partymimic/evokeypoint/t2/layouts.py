"""Balanced T2 starts in the source table's coordinate frame (+Y is left)."""

import numpy as np

from ..ik import rotation
from ..walking import _yaw
from . import BATCH_PROFILES, EXTENDED_SLOTS
from .plan import heading

LATERAL_BINS = 6
HALF_SPAN_M = 0.36
DEPTH_M = (-0.210, -0.145)
SPAWN_LIMITS = (0.10, 0.14, 8.0)  # table X, table Y, relative heading in degrees
PROFILES = ("moderate", *BATCH_PROFILES)


def moderate_layout(skill, seed, index, *, profile="moderate"):
    """One draw per lateral bin in each consecutive block of six indices.

    The stream for a case is independent of scheduling, successes and retries.
    Preserve the demonstrated poses of both tables and the destination box.
    """
    if index < 0 or seed < 0:
        raise ValueError("Expected nonnegative layout seed and index")
    if profile not in PROFILES:
        raise ValueError(f"Unknown layout profile: {profile}")
    anchors = {k: np.array(v, dtype=float) for k, v in skill["anchors"].items()}
    spawn = np.array(skill["root_pose"], dtype=float)
    table = anchors["source_table"]
    frame = heading(_yaw(table))
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    bin_id = index % LATERAL_BINS
    width = 2 * HALF_SPAN_M / LATERAL_BINS
    metadata = {}
    if profile in BATCH_PROFILES:
        # One successful example per 6 mm strip. Retrying index + 120
        # redraws every variable inside the same strip. Permute within each
        # bin so successive groups of six also cover the full table.
        count = EXTENDED_SLOTS // LATERAL_BINS
        order = np.random.default_rng([seed, bin_id, EXTENDED_SLOTS]).permutation(count)
        strip = bin_id * count + int(order[(index % EXTENDED_SLOTS) // LATERAL_BINS])
        y = -HALF_SPAN_M + (strip + rng.uniform()) * (2 * HALF_SPAN_M / EXTENDED_SLOTS)
        metadata = {"lateral_strip": strip, "slot": index % EXTENDED_SLOTS}
    else:
        y = -HALF_SPAN_M + width * (bin_id + rng.uniform())
    x = rng.uniform(*DEPTH_M)
    anchors["bottle"][:2] = table[:2] + frame.apply([x, y, 0])[:2]
    if profile in BATCH_PROFILES:
        dx, dy, angle = rng.uniform([-0.40, -0.14, -12.0], [0.10, 0.14, 12.0])
    else:
        limits = np.asarray(SPAWN_LIMITS)
        dx, dy, angle = rng.uniform(-limits, limits)
    if profile == "centered":
        # Shift only the lateral origin. Keep the exact same strip, bottle,
        # range, heading and random draws as the corresponding extended case.
        lateral = frame.inv().apply(spawn[:3] - table[:3])[1]
        spawn[:2] -= frame.apply([0, lateral, 0])[:2]
    spawn[:2] += frame.apply([dx, dy, 0])[:2]
    spawn[3:] = (heading(np.deg2rad(angle)) * rotation(spawn[3:])).as_quat(
        scalar_first=True
    )
    return (
        anchors,
        spawn,
        {
            "profile": profile,
            **metadata,
            "index": index,
            "seed": seed,
            "lateral_bin": bin_id,
            "bottle_table_xy_m": [float(x), float(y)],
            "spawn_table_delta_xy_m": [float(dx), float(dy)],
            "spawn_delta_yaw_deg": float(angle),
        },
    )
