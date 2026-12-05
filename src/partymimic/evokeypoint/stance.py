"""Make a single measured lateral placement before a deep A-3 reach."""

import numpy as np

from .ik import rotation
from .release import SPEED_LIMITS
from .stabilize import _smooth

NARROW_STANCE_M = 0.15
REACH_WIDTH_M = 0.25
MIN_CORRECTED_WIDTH_M = 0.20
MAX_CORRECTED_WIDTH_M = 0.30


def lateral_axis(poses):
    forward = rotation(poses[0, 3:]).as_matrix()[:2, 0]
    return np.array([-forward[1], forward[0]]) / np.linalg.norm(forward)


def ankle_width(poses):
    return float((poses[4, :2] - poses[5, :2]) @ lateral_axis(poses))


def widening_step(poses, station_xy, xy_tolerance):
    """Step the more inward ankle out, preserving the planted foot's measured pose."""
    width = ankle_width(poses)
    lateral = lateral_axis(poses)
    offsets = (poses[4:, :2] - poses[0, :2]) @ lateral
    swing = int(offsets[0] > -offsets[1])
    outward = (1 - 2 * swing) * lateral
    delta = (REACH_WIDTH_M - width) * outward
    ticks = np.arange(80)
    # At 50 Hz, transfer weight for 0.36 s, then swing for 0.56 s.
    lift = np.clip((ticks - 18) / 28, 0, 1)
    target = np.repeat(poses[None], len(ticks), axis=0)
    target[:, 4 + swing, :2] += _smooth(lift)[:, None] * delta
    target[:, 4 + swing, 2] += 0.05 * np.sin(np.pi * lift) ** 2
    support = np.ones((len(ticks), 2), dtype=bool)
    support[:, swing] = (lift == 0) | (lift == 1)
    feet_mid = poses[4:, :2].mean(axis=0)
    on_support = poses[5 - swing, :2] - feet_mid
    pre = _smooth(np.clip(ticks / 18, 0, 1))
    post = _smooth(np.clip((ticks - 42) / 25, 0, 1))
    # Load the support foot, then bring the pelvis back toward the working stance.
    shift = (pre * (1 - post))[:, None] * on_support
    # A single outward footfall shifts the support midpoint by half its travel.
    # Near the edge of the allowed work stance, recover that much room while
    # reloading both feet, so the weight transfer does not carry the base outside.
    to_goal = np.asarray(station_xy) - poses[0, :2]
    distance = np.linalg.norm(to_goal)
    required = 0.5 * np.linalg.norm(delta) - (xy_tolerance - distance)
    if required > 0 and distance > 0:
        shift += post[:, None] * min(required, distance) * to_goal / distance
    target[:, :4, :2] += shift[:, None]
    return target, support, swing


def step_result(rows, plan):
    """Evaluate the actual unload, landing and planted width before allowing a reach."""
    span = rows[plan["entry_frame"] : plan["final_frame"] + 1]
    swing = ("left", "right").index(plan["swing_side"])
    foot_loads = np.stack([r["foot_ground_N"] for r in span])
    feet = np.stack([r["actual"][4:, :3] for r in span])
    width = ankle_width(span[-1]["actual"])
    unloaded = foot_loads[:-1, swing] < 5.0
    unloaded = bool(np.any(unloaded[:-1] & unloaded[1:]))
    final_speed = float(np.linalg.norm(np.diff(feet[-4:], axis=0), axis=2).max() * 50)
    double_support = bool(
        (foot_loads[-4:] > 5.0).all() and final_speed <= SPEED_LIMITS["ankle_speed_mps"]
    )
    swing_rise = float(feet[:, swing, 2].max() - feet[0, swing, 2])
    return {
        "passed": MIN_CORRECTED_WIDTH_M <= width <= MAX_CORRECTED_WIDTH_M
        and unloaded
        and swing_rise >= 0.005
        and double_support,
        "after_width_m": width,
        "swing_unloaded": unloaded,
        "settled_double_support": double_support,
        "foot_ground_N": foot_loads[-1].tolist(),
        "last_four_samples_max_ankle_speed_mps": final_speed,
        "swing_rise_m": swing_rise,
        "support_ankle_max_travel_m": float(
            np.linalg.norm(
                feet[:, 1 - swing, :2] - feet[0, 1 - swing, :2], axis=1
            ).max()
        ),
    }
