"""Place an A-3 manipulation reference at the robot's achieved walking stance."""

import numpy as np
from scipy.spatial.transform import Rotation

from .ik import rotation
from .skill import _interpolate, _quintic, compose, inverse


def register_manipulation(
    poses,
    measured_pelvis,
    anchors,
    live_anchors,
    phases,
    close,
    *,
    passive_left_wrist=None,
):
    """Place the whole body in achieved SE(2), recovering SE(3) object-relative contacts.

    The inputs start at the first manipulation keyframe, after the walk. Its original
    right-wrist trajectory already follows the requested milk-to-bin layout. Apply
    only the change of each object's pose since instantiation to that trajectory.
    A measured passive left wrist binds its full pose in the handoff pelvis frame.
    """
    pelvis = poses[0, 0]
    yaw, achieved_yaw = (
        rotation(p[3:]).as_euler("xyz")[2] for p in (pelvis, measured_pelvis)
    )
    angle = np.arctan2(np.sin(achieved_yaw - yaw), np.cos(achieved_yaw - yaw))
    turn = Rotation.from_euler("z", angle)
    transform = np.r_[
        measured_pelvis[:2] - turn.apply(pelvis[:3])[:2],
        0.0,
        turn.as_quat(scalar_first=True),
    ]
    placed = compose(transform, poses)
    transfer = next(p for p in phases if p["name"] == "transfer")
    ticks = np.arange(len(poses))
    phase = _quintic(
        np.clip(
            (ticks - transfer["start"]) / (transfer["end"] - transfer["start"]), 0, 1
        )
    )
    milk, bin_pose = (
        compose(live_anchors[obj], inverse(anchors[obj])) for obj in ("milk", "bin")
    )
    live_delta = _interpolate(milk, bin_pose, phase[:, None])
    grounded = compose(live_delta, poses[:, 3])
    # The free arm moves with the body. The active wrist reaches its measured
    # object-frame target at closure, then keeps it through carrying and release.
    reach = _quintic(np.clip(ticks / max(1, close), 0, 1))
    placed[:, 3] = _interpolate(placed[:, 3], grounded, reach[:, None])
    if passive_left_wrist is not None:
        left_local = compose(inverse(measured_pelvis), passive_left_wrist)
        placed[:, 2] = compose(placed[:, 0], left_local)
    diagnostic = {
        "reference_start_xyyaw": [*pelvis[:2].tolist(), float(yaw)],
        "measured_start_xyyaw": [*measured_pelvis[:2].tolist(), float(achieved_yaw)],
        "xy_displacement_m": (measured_pelvis[:2] - pelvis[:2]).tolist(),
        "yaw_displacement_deg": float(np.rad2deg(angle)),
        "live_anchor_poses": {
            key: live_anchors[key].tolist() for key in ("milk", "bin")
        },
        "registered_grasp_wrist_xyz": placed[close, 3, :3].tolist(),
    }
    if passive_left_wrist is not None:
        diagnostic["passive_left_wrist_in_pelvis"] = left_local.tolist()
    return placed, diagnostic
