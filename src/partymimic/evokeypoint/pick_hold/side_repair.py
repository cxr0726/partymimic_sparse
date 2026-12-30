"""Optional offline correction of a side pick, keeping the arrival and grasp clock fixed."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..skill import _quintic
from .candidates import _project


def early_contact(plan, loads):
    """First hand contact during transport, before final seating corrections."""
    stop = plan.close - 44
    if stop <= plan.reach:
        return None
    hit = np.flatnonzero((loads[plan.reach : stop, :, :4] > 0.1).any(axis=(1, 2)))
    return plan.reach + int(hit[0]) if len(hit) else None


def clearance_offsets(plan, first, heading):
    """Retract and lift at the measured collision, returning before seating."""
    # Keep enough time for both ramps. Do not move the arm during the walk.
    end = min(first + 37, plan.close - 38)
    if first - plan.reach < 15 or end - first < 22:
        return None
    ticks = np.arange(len(plan.cmd))
    approach = _quintic(np.clip((ticks - plan.reach) / (first - plan.reach), 0, 1))
    release = _quintic(np.clip((ticks - first - 7) / (end - first - 7), 0, 1))
    delta = Rotation.from_euler("z", heading).apply([-0.070, 0, 0.030])
    offsets = np.zeros((len(ticks), 2, 3))
    offsets[:, 1] = (approach * (1 - release))[:, None] * delta
    return offsets


def clear_bottle(scene, plan, trial, heading):
    first = early_contact(plan, trial.loads)
    if first is None:
        return None
    offsets = clearance_offsets(plan, first, heading)
    if offsets is None:
        return None
    return _project(scene, plan, offsets, np.zeros_like(offsets))


def adjust_grip(scene, plan, heading, translation_mm, tilt_deg):
    """Move in the approach frame, rotating about the grasp cavity, not the wrist."""
    ticks = np.arange(len(plan.cmd))
    weight = _quintic(np.clip((ticks - plan.close + 38) / 28, 0, 1))
    move = Rotation.from_euler("z", heading).apply(np.asarray(translation_mm) * 0.001)
    offset = np.zeros((len(ticks), 2, 3))
    turn = np.zeros_like(offset)
    turn[:, 1] = np.deg2rad(tilt_deg) * weight[:, None]
    lever = rotation(plan.cmd[:, 3, 3:]).apply(plan.cavity)
    offset[:, 1] = (
        weight[:, None] * move + lever - Rotation.from_rotvec(turn[:, 1]).apply(lever)
    )
    return _project(scene, plan, offset, turn)


def corrections(asset, probes):
    """Small bounded fallback set. Only counter an observed lateral asymmetry."""
    left = probes["left"]["retained"]
    right = probes["right"]["retained"]
    if left == right:
        return
    side = 1 if left else -1
    if asset == "bottle":
        for mm in (10, 7, 12):
            yield (0, side * mm, 0), (0, 0, 0)
    elif asset == "milk":
        yield (0, side * 5, 0), (0, 6, 0)
        for mm, dz in ((5, 0), (4, 0), (6, 0), (5, 10)):
            yield (0, side * mm, dz), (0, 0, 0)
        for yaw in (-6, 6):
            yield (0, side * 5, 0), (0, 0, yaw)
