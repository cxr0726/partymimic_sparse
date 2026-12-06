"""Prepare and verify double support before a deep A-3 reach."""

import numpy as np

from .ik import rotation
from .release import SPEED_LIMITS
from .stabilize import _smooth

REACH_WIDTH_M = 0.25
MIN_CORRECTED_WIDTH_M = 0.20
MAX_CORRECTED_WIDTH_M = 0.30
MAX_POSITION_CORRECTIONS = 2
MAX_WIDTH_STEPS = 3
SQUAT_DESCENT_TICKS = 40
SQUAT_TICKS = SQUAT_DESCENT_TICKS + 20


def join_low_reach(walk, support, manipulation, stance):
    """Lower on the current feet, carrying each wrist with the pelvis before reaching."""
    from .walking import join_manipulation

    start = walk[-1]
    drop = np.clip(start[0, 2] - manipulation[0, 0, 2], 0.0, 0.11)
    squat = np.repeat(start[None], SQUAT_TICKS, axis=0)
    phase = np.minimum(np.arange(1, SQUAT_TICKS + 1) / SQUAT_DESCENT_TICKS, 1.0)
    squat[:, :4, 2] -= _smooth(phase)[:, None] * drop
    return join_manipulation(
        np.concatenate((walk, squat)),
        np.concatenate((support, np.ones((SQUAT_TICKS, 2), dtype=bool))),
        manipulation,
        stance,
    )


def squat_readiness(rows, first, commanded_drop):
    """Check the actual crouch and both loaded feet before showing an arm-reach preview."""
    last = first + SQUAT_TICKS
    tail = rows[last - 5 : last + 1]  # 100 ms at 50 Hz
    poses = np.stack([r["actual"] for r in tail])
    loads = np.stack([r["foot_ground_N"] for r in tail])
    share = loads / np.maximum(loads.sum(axis=1, keepdims=True), 1.0)
    speed = np.linalg.norm(np.diff(poses[:, :, :3], axis=0), axis=-1) * 50
    drop = float(rows[first]["actual"][0, 2] - poses[-1, 0, 2])
    checks = {
        "lowered": bool(
            commanded_drop <= 0.005 or drop >= min(0.025, 0.5 * commanded_drop)
        ),
        "both_loaded": bool((loads > 5.0).all() and (share >= 0.12).all()),
        "quiet_ankles": bool(speed[:, 4:].max() <= SPEED_LIMITS["ankle_speed_mps"]),
        "quiet_pelvis": bool(speed[:, 0].max() <= SPEED_LIMITS["pelvis_speed_mps"]),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "first_frame": first,
        "reach_start_frame": last,
        "commanded_drop_m": float(commanded_drop),
        "achieved_drop_m": drop,
        "min_per_foot_load_N": loads.min(axis=0).tolist(),
        "min_load_fraction": float(share.min()),
        "max_ankle_speed_mps": float(speed[:, 4:].max()),
        "max_pelvis_speed_mps": float(speed[:, 0].max()),
    }


def lateral_axis(poses):
    forward = rotation(poses[0, 3:]).as_matrix()[:2, 0]
    return np.array([-forward[1], forward[0]]) / np.linalg.norm(forward)


def ankle_width(poses):
    return float((poses[4, :2] - poses[5, :2]) @ lateral_axis(poses))


def next_station_step(arrived, needs_width, position_count, width_count):
    """Reach the station before spending a footfall on its work stance."""
    if not arrived:
        return "position" if position_count < MAX_POSITION_CORRECTIONS else "exhausted"
    if needs_width:
        return "width" if width_count < MAX_WIDTH_STEPS else "exhausted"
    return None


def width_target(previous, measured_width):
    if previous is None:
        # When only a few centimetres are missing, a smaller outward landing
        # keeps the achieved manipulation stance close to its starting point.
        band = 0.03
        near = np.clip(1 - (MIN_CORRECTED_WIDTH_M - measured_width) / band, 0, 1)
        reduction = 0.5 * (REACH_WIDTH_M - MIN_CORRECTED_WIDTH_M) * _smooth(near)
        # Keep the nominal large step when tapering would change its target by
        # less than a millimetre. Contact outcomes can be sensitive even here.
        return REACH_WIDTH_M if reduction < 0.001 else float(REACH_WIDTH_M - reduction)
    # Compensate the measured under/overshoot of the last outward step within
    # the working stance envelope, even when that step barely moved a foot.
    residual = previous["target_width_m"] - previous["after_width_m"]
    return float(
        np.clip(REACH_WIDTH_M + residual, MIN_CORRECTED_WIDTH_M, MAX_CORRECTED_WIDTH_M)
    )


def widening_step(poses, station_xy, xy_tolerance, *, target_width=REACH_WIDTH_M):
    """Step the more inward ankle out, preserving the planted foot's measured pose."""
    width = ankle_width(poses)
    lateral = lateral_axis(poses)
    offsets = (poses[4:, :2] - poses[0, :2]) @ lateral
    swing = int(offsets[0] > -offsets[1])
    outward = (1 - 2 * swing) * lateral
    delta = (target_width - width) * outward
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
    # A short lateral placement needs less preparatory sway. The same physical
    # unload, swing-height and settled double-support gate still verifies it.
    excursion = np.clip((np.linalg.norm(delta) - 0.05) / 0.02, 0.0, 1.0)
    on_support *= 0.65 + 0.35 * _smooth(excursion)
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
