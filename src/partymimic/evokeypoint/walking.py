"""Synthesize flat-ground approach references from a measured stance and planar route."""

import numpy as np
from scipy.spatial.transform import Rotation

from .ik import rotation
from .stabilize import _blend, _footsteps, _smooth


def _yaw(pose):
    return float(rotation(pose[3:]).as_euler("xyz")[2])


def _angle_difference(target, current):
    return np.arctan2(np.sin(target - current), np.cos(target - current))


def planar_approach(measured_poses, stand, anchor_pose, *, path_xy=None):
    """Generate a 50 Hz approach. Optional waypoints are intermediate world XY.

    Only the object-relative destination XY/yaw and measured start pose determine
    the walking reference. The A-3 scene admits a straight, unobstructed route.
    Intermediate waypoints, when given, are visited in order with double support.
    """
    current = np.array(measured_poses, dtype=float, copy=True)
    if current.shape != (6, 7) or not np.isfinite(current).all():
        raise ValueError(
            "Expected measured world-frame poses for the six sparse5 bodies"
        )
    anchor_pose = np.asarray(anchor_pose)
    anchor_yaw = _yaw(anchor_pose)
    xy = (
        Rotation.from_euler("z", anchor_yaw).apply([*stand["xy"], 0])[:2]
        + anchor_pose[:2]
    )
    goal = np.r_[xy, anchor_yaw + stand["yaw"]]
    intermediate = (
        np.empty((0, 2))
        if path_xy is None
        else np.asarray(path_xy, dtype=float).reshape(-1, 2)
    )
    if not np.isfinite(intermediate).all() or not np.isfinite(goal).all():
        raise ValueError("Nonfinite approach waypoint")
    points = np.vstack((intermediate, xy))
    poses, supports = [current[None]], [np.ones((1, 2), dtype=bool)]
    for index, point in enumerate(points):
        step = point - current[0, :2]
        distance = np.linalg.norm(step)
        heading = goal[2] if index == len(points) - 1 else np.arctan2(step[1], step[0])
        turn = _angle_difference(heading, _yaw(current[0]))
        if distance < 0.005 and abs(turn) < 0.02:
            continue
        walk, stance = _walk_leg(current, step, turn)
        poses.append(walk[1:])
        supports.append(stance[1:])
        current = walk[-1].copy()
    return np.concatenate(poses), np.concatenate(supports), goal


def _walk_leg(start, displacement, turn):
    change_heading = Rotation.from_euler("z", turn)
    goal = start.copy()
    goal[:, :3] = start[0, :3] + change_heading.apply(start[:, :3] - start[0, :3])
    goal[:, :2] += displacement
    goal[:, 3:] = (change_heading * rotation(start[:, 3:])).as_quat(scalar_first=True)
    heading = _yaw(goal[0])
    # Side-by-side terminal feet, with a small forward root-to-ankle offset.
    offset = Rotation.from_euler("z", heading).apply(
        [[-0.035, 0.105, 0], [-0.035, -0.105, 0]]
    )
    goal[4:, :2] = goal[0, :2] + offset[:, :2]
    # Use planar, upright feet at touchdown. Preserve the measured toe-out.
    for side in (4, 5):
        goal[side, 3:] = Rotation.from_euler("z", _yaw(start[side]) + turn).as_quat(
            scalar_first=True
        )
    # One pair of 0.20 m advances or 0.45 rad of turn at a time.
    pairs = max(
        1, int(np.ceil(max(np.linalg.norm(displacement) / 0.20, abs(turn) / 0.45)))
    )
    # The existing preview kernel schedules up to four A-3 steps in 165 ticks.
    # Subdivide longer legs so swing times do not become artificially short.
    if pairs > 2:
        first_walk, first_stance = _walk_leg(start, displacement / 2, turn / 2)
        last_walk, last_stance = _walk_leg(first_walk[-1], displacement / 2, turn / 2)
        return np.concatenate((first_walk, last_walk[1:])), np.concatenate(
            (first_stance, last_stance[1:])
        )
    steps = 2 * pairs
    end = 20 + 32 * steps + 15
    synthetic = np.repeat(start[None], end + 1, axis=0)
    synthetic[end] = goal
    side_axis = Rotation.from_euler("z", _yaw(start[0])).apply([0, 1, 0])[:2]
    first_swing = int(side_axis @ displacement < 0)
    walk, stance = _footsteps(
        synthetic,
        np.ones((end + 1, 2), bool),
        end,
        steps,
        tuck=False,
        first_swing=first_swing,
    )
    # A carried posture is constant in the root-heading frame. This avoids
    # reconstructing wrists from any intermediate source gait or wrist target.
    relative = start[1:4, :3] - start[0, :3]
    yaws = rotation(walk[:, 0, 3:]).as_euler("xyz")[:, 2]
    delta = Rotation.from_euler("z", (yaws - _yaw(start[0]))[:, None])
    for body in range(1, 4):
        walk[:, body, :3] = walk[:, 0, :3] + delta.apply(relative[body - 1])
        walk[:, body, 3:] = (delta * rotation(start[body, 3:])).as_quat(
            scalar_first=True
        )
    return walk, stance


def join_manipulation(walk_poses, walk_stance, manip_poses, manip_stance):
    """Insert a smooth two-foot handoff before the first manipulation reference."""
    # Feet remain in double support; nominal IK holds their last landing positions.
    ticks = 60
    bridge = np.array(
        [
            [
                _blend(a, b, _smooth(i / ticks))
                for a, b in zip(walk_poses[-1], manip_poses[0], strict=True)
            ]
            for i in range(1, ticks)
        ]
    )
    # Raise the active open hand while sweeping from carry to the pre-grasp pose.
    # This translation is in the manipulation handoff, after planar arrival.
    sweep = np.linalg.norm(manip_poses[0, 3, :2] - walk_poses[-1, 3, :2])
    bridge[:, 3, 2] += (
        min(0.10, 0.7 * sweep) * np.sin(np.pi * np.arange(1, ticks) / ticks) ** 2
    )
    poses = np.concatenate((walk_poses, bridge, manip_poses))
    support = np.concatenate(
        (walk_stance, np.ones((ticks - 1, 2), dtype=bool), manip_stance)
    )
    return poses, support, len(walk_poses) + len(bridge)


def arrival(pelvis_pose, goal, stand):
    """Check measured planar arrival within the operation's workspace."""
    xy = float(np.linalg.norm(pelvis_pose[:2] - goal[:2]))
    deg = float(abs(np.rad2deg(_angle_difference(_yaw(pelvis_pose), goal[2]))))
    radius = float(stand["xy_tol"])
    yaw_limit = float(stand["yaw_tol_deg"])
    return {
        "passed": xy <= radius and deg <= yaw_limit,
        "xy_error_m": xy,
        "yaw_error_deg": deg,
        "xy_tolerance_m": radius,
        "yaw_tolerance_deg": yaw_limit,
    }
