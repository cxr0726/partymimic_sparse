"""Synthesize flat-ground approach references from a measured stance and planar route."""

import numpy as np
from scipy.spatial.transform import Rotation

from .ik import rotation
from .stabilize import _blend, _footsteps, _smooth


def _yaw(pose):
    return float(rotation(pose[3:]).as_euler("xyz")[2])


def _angle_difference(target, current):
    return np.arctan2(np.sin(target - current), np.cos(target - current))


def _landing_progress(distance, turn):
    """Schedule alternating touchdowns along one straight, unobstructed leg."""
    if distance <= 0.80:
        pairs = max(1, int(np.ceil(max(distance / 0.20, abs(turn) / 0.45))))
        steps = 2 * pairs
        phase = np.arange(steps)
        if pairs <= 2:
            return 2 * (phase // 2 + 1) / steps
        return np.minimum(1.0, (phase + 1) / (steps - 1))

    # Budget the route backwards from the stopping point. One increment is
    # the longitudinal advance between opposite-foot landings in mid-gait.
    # The transition band bridges cruise steps and the short docking steps.
    # Two intermediate advances of 0.135 m give the 0.80–1.07 m band.
    remaining = [0.0, 0.80, 1.07, max(1.07, distance) + 0.17]
    advances = np.array([0.10, 0.135, 0.17])
    # Large turns require short translation even in the cruise region.
    if turn:
        advances = np.minimum(advances, distance * 0.225 / abs(turn))
    budget = np.r_[0.0, np.cumsum(np.diff(remaining) / advances)]
    cost = np.interp(distance, remaining, budget)
    steps = 2 * int(np.ceil(cost / 2))
    # Alternate through the final landing, then collect the trailing foot.
    phase = np.linspace(cost, 0.0, steps)
    progress = 1.0 - np.interp(phase[1:], budget, remaining) / distance
    return np.r_[progress, 1.0]


def _forward_progress(distance):
    """Budget advances in metres from the operation stance back toward the start."""
    # Reserve the final 16 cm for docking and ease down over the preceding
    # 26 cm. Apply the same distance budget after a loaded turn as in free walking.
    remaining = [0.0, 0.16, 0.42, distance + 1.0]
    dock, cruise = 0.16, 0.28
    advance = [dock, 0.5 * (dock + cruise), cruise]
    budget = np.r_[0.0, np.cumsum(np.diff(remaining) / advance)]
    cost = np.interp(distance, remaining, budget)
    count = max(3, int(np.ceil(cost)))
    phase = np.linspace(cost, 0.0, count + 1)
    forward = 1.0 - np.interp(phase[1:], budget, remaining) / distance
    return np.r_[forward, 1.0]  # collect the trailing foot at the station


def _swing_schedule(start, goal, landings, offsets, first_swing, loaded):
    """Lengthen each swing as its same-foot displacement rises to limit acceleration."""
    placed = start[4:, :2].copy()
    ticks = []
    for i, (progress, offset) in enumerate(zip(landings, offsets, strict=True)):
        side = (first_swing + i) % 2
        landing = (
            (1 - progress) * start[4 + side, :2]
            + progress * goal[4 + side, :2]
            + offset
        )
        travel = np.linalg.norm(landing - placed[side])
        # 0.40 s swing plus 0.12 s double support at 50 Hz. Scale by the
        # distance this particular foot must cover, including the closing step.
        swing_ticks = round(20 * max(1.0, np.sqrt(travel / 0.32)))
        if loaded and i >= len(landings) - 2:
            # Brake before the place handoff. Pace the last advancing swing
            # and trailing-foot collection by their own planar travel (m/s).
            speed = 0.78 if i == len(landings) - 2 else 0.32
            swing_ticks = max(swing_ticks, int(np.ceil(50 * travel / speed)))
        ticks.append(6 + swing_ticks)
        placed[side] = landing
    return ticks


def _cruise_foot_offsets(first, last, progress, first_swing):
    """Remove the start/goal stance's fore-aft stagger during forward transit."""
    leg = last[0, :2] - first[0, :2]
    length = np.linalg.norm(leg)
    if length <= 0.80:
        return None
    along = leg / length
    left = np.array([-along[1], along[0]])
    width = min((pose[4, :2] - pose[5, :2]) @ left for pose in (first, last))
    # If this leg moves sideways or backwards, its sagittal axis is a poor
    # choice for removing stagger. Retain the original placement in that case.
    gain = _smooth(np.clip((width - 0.12) / 0.05, 0, 1))
    gain *= _smooth(np.clip((length - 0.80) / 0.20, 0, 1))
    travel = length * progress
    envelope = gain * _smooth(np.clip(travel / 0.16, 0, 1))
    envelope *= _smooth(np.clip(length * (1.0 - progress) / 0.80, 0, 1))
    # Change only the longitudinal component about the nominal foot midpoint.
    # The transverse foot spacing and both original endpoint stances survive.
    swing = (first_swing + np.arange(len(progress))) % 2
    start_offset = first[4 + swing, :2] - first[4:, :2].mean(axis=0)
    end_offset = last[4 + swing, :2] - last[4:, :2].mean(axis=0)
    stagger = (
        (1 - progress[:, None]) * start_offset + progress[:, None] * end_offset
    ) @ along
    return (-envelope * stagger)[:, None] * along


def _landing_geometry(start, goal, turn, progress, first_swing):
    """Move each ankle on its own side of the rotating path, relative to the planted foot."""
    heading = _yaw(start[0])
    start_offsets = Rotation.from_euler("z", -heading).apply(
        start[4:, :3] - start[0, :3]
    )[:, :2]
    end_offsets = Rotation.from_euler("z", -(heading + turn)).apply(
        goal[4:, :3] - goal[0, :3]
    )[:, :2]
    minimum = min(
        offsets[0, 1] - offsets[1, 1] for offsets in (start_offsets, end_offsets)
    )
    cruise = _cruise_foot_offsets(start, goal, progress, first_swing)
    placed = start[4:, :2].copy()
    offsets = []
    for k, u in enumerate(progress):
        side = (first_swing + k) % 2
        angle = heading + turn * u
        left = np.array([-np.sin(angle), np.cos(angle)])
        center = (1 - u) * start[0, :2] + u * goal[0, :2]
        local = (1 - u) * start_offsets[side] + u * end_offsets[side]
        forward = np.array([np.cos(angle), np.sin(angle)])
        landing = center + local[0] * forward + local[1] * left
        if cruise is not None:
            landing += cruise[k]
        outward = left if side == 0 else -left
        gap = (landing - placed[1 - side]) @ outward
        # The opposite foot is stationary for this landing, even in a turning arc.
        landing += max(0.0, minimum - gap) * outward
        placed[side] = landing
        chord = (1 - u) * start[4 + side, :2] + u * goal[4 + side, :2]
        offsets.append(landing - chord)
    if not np.allclose(placed, goal[4:, :2], rtol=0, atol=1e-8):
        # Lateral projection can delay the inside foot at the end. Collect it
        # in an extra swing instead of sliding both feet during double support.
        progress = np.r_[progress, 1.0, 1.0]
        offsets.extend(np.zeros((2, 2)))
    return progress, np.asarray(offsets)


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
        width = 0.21 + 0.04 * _smooth(np.clip((distance - 0.80) / 0.20, 0, 1))
        walk, stance = _walk_leg(current, step, turn, stance_width=width)
        poses.append(walk[1:])
        supports.append(stance[1:])
        current = walk[-1].copy()
    return np.concatenate(poses), np.concatenate(supports), goal


def _walk_leg(start, displacement, turn, *, stance_width=0.21, loaded=False):
    change_heading = Rotation.from_euler("z", turn)
    goal = start.copy()
    goal[:, :3] = start[0, :3] + change_heading.apply(start[:, :3] - start[0, :3])
    goal[:, :2] += displacement
    goal[:, 3:] = (change_heading * rotation(start[:, 3:])).as_quat(scalar_first=True)
    heading = _yaw(goal[0])
    # Side-by-side terminal feet, with a small forward root-to-ankle offset.
    offset = Rotation.from_euler("z", heading).apply(
        [[-0.035, stance_width / 2, 0], [-0.035, -stance_width / 2, 0]]
    )
    goal[4:, :2] = goal[0, :2] + offset[:, :2]
    # A demonstrated placement can leave one foot 40 degrees away from the
    # pelvis. Unwind the feet on their swings, retaining a small natural yaw.
    for side in (4, 5):
        relative_yaw = _angle_difference(_yaw(start[side]), _yaw(start[0]))
        toe_yaw = np.clip(relative_yaw, -np.deg2rad(6), np.deg2rad(6))
        goal[side, 3:] = Rotation.from_euler("z", heading + toe_yaw).as_quat(
            scalar_first=True
        )
    distance = np.linalg.norm(displacement)
    start_yaw = _yaw(start[0])
    forward_axis = np.array([np.cos(start_yaw), np.sin(start_yaw)])
    # A departing foot must move mostly forward. At docking, reserve large
    # strides for stations approached from the front; a diagonal sidestep needs
    # the smaller turning placements even when the total change in yaw is small.
    final_forward = np.array([np.cos(heading), np.sin(heading)])
    forward_leg = (
        distance >= (0.45 if loaded else 1.0)
        and abs(turn) < 0.55
        and forward_axis @ displacement > 0.94 * distance
        and final_forward @ displacement > 0.85 * distance
    )
    landings = (
        _forward_progress(distance)
        if forward_leg
        else _landing_progress(distance, turn)
    )
    side_axis = Rotation.from_euler("z", _yaw(start[0])).apply([0, 1, 0])[:2]
    lateral = side_axis @ displacement
    if distance < 1e-8:
        first_swing = int(turn < 0)
    elif abs(lateral) <= 1e-8 * distance:
        # On a sagittal leg, swing the trailing foot. A symmetric stance has
        # a fixed right-foot tie break independent of the room's orientation.
        stagger = (start[4, :2] - start[5, :2]) @ (displacement / distance)
        first_swing = int(stagger >= -1e-8)
    else:
        first_swing = int(lateral < 0)
    landings, offsets = _landing_geometry(start, goal, turn, landings, first_swing)
    steps = len(landings)
    stride_ticks = (
        _swing_schedule(start, goal, landings, offsets, first_swing, loaded)
        if forward_leg
        else None
    )
    end = 20 + (sum(stride_ticks) if stride_ticks is not None else 32 * steps) + 15
    synthetic = np.repeat(start[None], end + 1, axis=0)
    synthetic[end] = goal
    walk, stance = _footsteps(
        synthetic,
        np.ones((end + 1, 2), bool),
        end,
        steps,
        tuck=False,
        first_swing=first_swing,
        continuous=steps > 4,
        landings=landings,
        landing_offsets=offsets,
        stride_ticks=stride_ticks,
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
    if steps > 4:
        # Let the tracking plant finish its final weight transfer with both
        # feet down before evaluating arrival and beginning the arm handoff.
        hold_ticks = 20
        walk = np.concatenate((walk, np.repeat(walk[-1:], hold_ticks, axis=0)))
        stance = np.concatenate((stance, np.repeat(stance[-1:], hold_ticks, axis=0)))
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


def retract_handoff(poses, arrival_frame, manip_start, carton_xy, clearance):
    """Bow the open wrist away from a disturbed carton, preserving both endpoints."""
    direction = poses[arrival_frame, 3, :2] - carton_xy
    direction /= max(np.linalg.norm(direction), 1e-8)
    phase = np.arange(1, manip_start - arrival_frame) / (manip_start - arrival_frame)
    offset = (clearance * np.sin(np.pi * phase) ** 2)[:, None] * direction
    poses[arrival_frame + 1 : manip_start, 3, :2] += offset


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
