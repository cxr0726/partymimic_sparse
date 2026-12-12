"""Offline apple-relative Dex3 approach and grasp quality tests for L-9."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..scene import SIDES
from ..skill import _quintic
from ..walking import _angle_difference, _yaw
from .placement import apple_grasp_planar_error


def apple_probe_states(scene, snapshot, radius_m=0.020):
    """Move only the free apple in the table frame. Start each trial at rest."""
    states = []
    v = scene.model.joint("apple_free").dofadr.item()
    xy = slice(scene.apple_qadr, scene.apple_qadr + 2)
    for axis in np.eye(2):
        for sign in (-1, 1):
            scene.restore(snapshot)
            offset = sign * radius_m * axis
            scene.data.qpos[xy] += scene.table_rot[:2, :2] @ offset
            scene.data.qvel[v : v + 6] = 0.0
            # The replay restores integration state and runs mj_forward.
            states.append((offset.tolist(), scene.snapshot()))
    scene.restore(snapshot)
    return states


def best_probe_index(scores, maximum):
    """Scores are lazy, in nominal order. Stop at the first unbeatable grasp."""
    best, high = 0, -1
    for index, score in enumerate(scores):
        if score is None:
            return 0  # Nonidentical prefix, keep the original ranking.
        if score > high:
            best, high = index, score
        if high == maximum:
            break
    return best


def _cavity_delta(rows, grasp, side, cavity):
    window = rows[grasp - 6 : grasp]
    wrist = np.stack([row["actual"][2 + side] for row in window])
    apple = np.stack([row["apple"][:3] for row in window])
    return apple - (wrist[:, :3] + rotation(wrist[:, 3:]).apply(cavity))


def approach_offsets(
    command, rows, grasp, release, start, side, cavity, *, preview=None, gentle=False
):
    """Guide the *grasp cavity* from above the apple to closure, then rejoin the lift.

    The apple supplies the origin, gravity the vertical and the prior grasp the
    heading. Its free-joint rotation is arbitrary. Only local measured residuals
    cross into the command frame, never the measured pelvis translation.
    """
    hover = max(start + 7, grasp - 18)
    leave = min(grasp + 53, release - 6)
    held = min(grasp + 19, leave - 1)
    if not (
        0 <= start < hover < grasp - 4 and grasp + 2 < held < leave <= len(command)
    ):
        return None

    t = np.arange(len(command))

    def ease(begin, end):
        return _quintic(np.clip((t - begin) / (end - begin), 0.0, 1.0))

    wrist = command[:, 2 + side]
    base = rotation(wrist[:, 3:])
    normal = base.apply([0.0, 1.0 if side else -1.0, 0.0])
    axes = np.cross(normal, [0.0, 0.0, -1.0])
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    angles = np.arccos(np.clip(-normal[:, 2], -1.0, 1.0))
    nominal = np.median(angles[grasp - 6 : grasp])
    tilt = np.clip(nominal - np.deg2rad(28), 0.0, np.deg2rad(18))
    if gentle:
        tilt *= 0.6
    fade = 1.0 - ease(held, leave)
    blend = ease(start, hover) * fade
    rotvec = axes * (blend * np.minimum(tilt, angles))[:, None]
    target = Rotation.from_rotvec(rotvec) * base

    error = np.median(_cavity_delta(rows, grasp, side, cavity), axis=0)
    error[:2] *= min(1.0, 0.034 / max(1e-9, np.linalg.norm(error[:2])))
    error[2] = np.clip(error[2] + 0.004, -0.016, 0.026)
    if gentle:
        error[2] *= 0.4
    yaw = _angle_difference(
        _yaw(command[grasp - 1, 0]), _yaw(rows[grasp - 1]["actual"][0])
    )
    to_reference = Rotation.from_euler("z", yaw)
    shift = to_reference.apply(error)
    center = wrist[:, :3] + base.apply(cavity)
    close = np.median(center[grasp - 5 : grasp], axis=0) + shift
    guide = np.repeat(close[None], len(t), axis=0)
    descent = ease(hover, grasp - 4)
    guide[:, 2] += 0.04 * (1.0 - descent)
    guide += ease(grasp - 4, grasp + 2)[:, None] * (center + shift - guide)
    center += blend[:, None] * (guide - center)

    # A second offline solve may remove the tracking error caused by the tilt.
    # Never chase the vertical residual into the tabletop.
    correction = np.zeros(3)
    if preview is not None:
        residual = np.median(_cavity_delta(preview, grasp, side, cavity), axis=0)
        correction[:2] = np.clip(0.9 * residual[:2], -0.024, 0.024)
        center += (descent * fade)[:, None] * to_reference.apply(correction)

    offsets = np.zeros((len(t), 2, 3))
    rotations = np.zeros_like(offsets)
    active = (t > start) & (t < leave)
    offsets[active, side] = (center - target.apply(cavity) - wrist[:, :3])[active]
    rotations[active, side] = rotvec[active]
    return (
        offsets,
        rotations,
        {
            "start_frame": int(start),
            "hover_frame": int(hover),
            "end_frame": int(leave),
            "tilt_deg": float(np.rad2deg(tilt)),
            "cavity_shift_m": error.tolist(),
            "preview_correction_m": correction.tolist(),
        },
    )


def grasp_quality(rows, grasp, release, side, geometry, contacts):
    """Check measured centering both before and during closure, then retention."""
    measured = apple_grasp_planar_error(rows, grasp, side, geometry)
    if measured is None or release <= grasp + 11 or release > len(rows):
        return None
    span = rows[grasp:release]
    wrist = np.stack([row["actual"][2 + side] for row in span])
    apple = np.stack([row["apple"][:3] for row in span])
    load = np.array([row[f"apple_{SIDES[side]}_N"] for row in span])
    orient = rotation(wrist[:, 3:])
    gap = wrist[:, :3] + orient.apply(geometry[0]) - apple
    before = _cavity_delta(rows, grasp, side, geometry[0])
    attached = (apple[:, 2] - rows[grasp - 1]["apple"][2] >= 0.04) & (load >= 0.35)
    first = next(
        (i for i in range(4, len(span)) if attached[i - 4 : i + 1].all()), None
    )
    slip = None
    if first is not None:
        local = orient.inv().apply(apple - wrist[:, :3])
        slip = float(
            np.percentile(np.linalg.norm(local[first:] - local[first], axis=1), 90)
        )
    return {
        **contacts,
        "lateral_error_m": float(measured[0][0]),
        "depth_error_m": float(measured[0][1]),
        "pre_xy_m": float(np.median(np.linalg.norm(before[:, :2], axis=1))),
        "closing_xy_m": float(np.median(np.linalg.norm(gap[6:11, :2], axis=1))),
        "slip_p90_m": slip,
        "retained": bool(
            slip is not None and slip <= 0.015 and attached[-6:].sum() >= 4
        ),
    }


def improves_approach(before, after):
    """Protect opposition and closing geometry even when the pregrasp looks better."""
    if after is None or not after["retained"]:
        return False
    gain = after["three_finger_ticks"] - before["three_finger_ticks"]
    centered = before["pre_xy_m"] - after["pre_xy_m"]
    return (
        after["opposed_ticks"] >= before["opposed_ticks"] - 1
        and after["closing_xy_m"] <= before["closing_xy_m"] + 0.002
        and abs(after["lateral_error_m"]) <= max(0.010, abs(before["lateral_error_m"]))
        and (
            (gain >= 3 and centered >= -0.002)
            or (gain >= -1 and centered >= 0.003)
            or (gain >= -2 and after["three_finger_ticks"] >= 13 and centered >= 0.015)
        )
    )


def approach_rank(quality):
    # Prefer more sustained opposition within a few mm of the same center.
    return (
        quality["pre_xy_m"]
        + 0.5 * quality["closing_xy_m"]
        - 0.002 * quality["three_finger_ticks"]
        - 0.001 * quality["opposed_ticks"]
    )
