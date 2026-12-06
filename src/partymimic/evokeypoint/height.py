"""Place a right-handed milk pick on a different horizontal work surface."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .skill import Reference, _quintic, _stance

LOW_REACH_DROP_M = 0.08


def _low_reach(poses, weight):
    """Hinge toward the table about the hip, carrying the passive wrist with the chest."""
    active = weight > 0
    if not active.any():
        return
    scale = weight[active]
    hip = poses[active, 0, :3].copy()
    pelvis = Rotation.from_quat(poses[active, 0, 3:], scalar_first=True)
    yaw = pelvis.as_euler("xyz")[:, 2]
    forward = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)))
    side = np.column_stack((-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)))
    # At the calibrated deep reach, move the hips down and slightly back as
    # the chest hinges forward. The right-hand contact and feet stay anchored.
    offset = -0.008 * scale[:, None] * forward
    offset[:, 2] -= 0.080 * scale
    pitch = np.deg2rad(10.0 * scale)[:, None] * side
    hinge = Rotation.from_rotvec(pitch)
    poses[active, 0, :3] += offset
    poses[active, 0, 3:] = (Rotation.from_rotvec(0.45 * pitch) * pelvis).as_quat(
        scalar_first=True
    )
    for body in (1, 2):
        orientation = Rotation.from_quat(poses[active, body, 3:], scalar_first=True)
        poses[active, body, :3] = (
            hip + offset + hinge.apply(poses[active, body, :3] - hip)
        )
        poses[active, body, 3:] = (hinge * orientation).as_quat(scalar_first=True)
    # A G1's waist rotates in yaw-roll-pitch order. Let the sagittal hinge
    # supply the forward reach instead of carrying a side bend into the squat.
    root = Rotation.from_quat(poses[active, 0, 3:], scalar_first=True)
    chest = Rotation.from_quat(poses[active, 1, 3:], scalar_first=True)
    waist = (root.inv() * chest).as_euler("ZXY")
    waist[:, 1] *= 1 - scale
    upright = root * Rotation.from_euler("ZXY", waist)
    chest_change = upright * chest.inv()
    poses[active, 1, 3:] = upright.as_quat(scalar_first=True)
    torso = poses[active, 1, :3]
    poses[active, 2, :3] = torso + chest_change.apply(poses[active, 2, :3] - torso)
    passive = Rotation.from_quat(poses[active, 2, 3:], scalar_first=True)
    poses[active, 2, 3:] = (chest_change * passive).as_quat(scalar_first=True)


def retarget_table_height(ref: Reference, dz: float, *, coordinated=True) -> Reference:
    """Keep the planted robot on the floor while its grasp follows the shifted carton.

    expand_skill already moved all six bodies with the milk anchor and blended
    that transform back to the bin during transfer. Restore the grounded feet
    and nominal body first, then distribute large downward reaches over the
    hips, chest and passive arm. Preserve the engaged wrist's object target.
    """
    if not np.isfinite(dz):
        raise ValueError("table height change must be finite")
    if dz == 0.0:
        return ref
    moved = np.zeros(len(ref.poses))
    for phase in ref.segments:
        lo, hi = phase["start"], phase["end"]
        name = phase["name"]
        if name in ("approach", "transfer"):
            blend = _quintic(np.arange(hi - lo + 1) / (hi - lo))
            moved[lo : hi + 1] = (1.0 - blend if name == "transfer" else blend) * dz
        elif phase["target_object"] == "milk":
            moved[lo : hi + 1] = dz
    poses = ref.poses.copy()
    poses[:, [0, 1, 2, 4, 5], 2] -= moved[:, None]
    if coordinated and dz < -LOW_REACH_DROP_M:
        # Ordinary table offsets need no posture change. Ramp to the calibrated
        # 35 cm drop, and use the same smooth timing as the active object anchor.
        depth = min(1.0, (-dz - LOW_REACH_DROP_M) / (0.35 - LOW_REACH_DROP_M))
        _low_reach(poses, depth * moved / dz)
    return replace(ref, poses=poses, stance=_stance(poses))
