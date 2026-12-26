"""Synthesize flat-ground approach references from a measured stance and planar route."""

import numpy as np
from scipy.spatial.transform import Rotation

from .ik import rotation
from .stabilize import _blend, _footsteps, _preview_com, _smooth

APPROACH_WRIST_CLEARANCE_M = 0.30
OPERATION_STANCE_WIDTH_M = 0.27
PIVOT_TURN_PER_STEP_RAD = 0.48
PIVOT_TRANSFER_TICKS = 8
PIVOT_SWING_TICKS = 18
PIVOT_SETTLE_TICKS = 16
PIVOT_HOLD_TICKS = 10
PIVOT_SUPPORT_INSET_M = 0.017
PIVOT_FORWARD_BALANCE_M = 0.030
PIVOT_SWING_HEIGHT_M = 0.050
PIVOT_DIP_FLOOR_M = 0.755
CURVED_APPROACH_MIN_DIST_M = 0.45
CURVED_APPROACH_MAX_DIST_M = 1.25
CURVED_APPROACH_MIN_ANGLE_RAD = np.deg2rad(12)
CURVED_APPROACH_MAX_ANGLE_RAD = np.deg2rad(65)
CURVED_APPROACH_CTRL_FRAC = 0.45
CURVED_APPROACH_CTRL_MAX_M = 0.45
CURVED_APPROACH_STRIDE_M = 0.19
CURVED_APPROACH_MAX_YAW_STEP_RAD = 0.42
CURVED_APPROACH_TRANSFER_TICKS = 7


def _yaw(pose):
    return float(rotation(pose[3:]).as_euler("xyz")[2])


def _angle_difference(target, current):
    return np.arctan2(np.sin(target - current), np.cos(target - current))


def approach_preturn(start, goal_xy):
    """L9's heading gate for a walk to a pickup or drop-off station."""
    step = np.asarray(goal_xy) - start[0, :2]
    if np.linalg.norm(step) < 0.25:
        return 0.0
    turn = float(_angle_difference(np.arctan2(step[1], step[0]), _yaw(start[0])))
    return turn if abs(turn) > np.deg2rad(35) else 0.0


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


def _forward_progress(distance, *, oblique_docking=False):
    """Budget advances in metres from the operation stance back toward the start."""
    # Reserve the final 16 cm for docking and ease down over the preceding
    # 26 cm. Apply the same distance budget after a loaded turn as in free walking.
    # At an oblique station the final swing travels across the body as well
    # as forward. Shorten the advances to unload that foot before it docks.
    dock, cruise = (0.12, 0.24) if oblique_docking else (0.16, 0.28)
    remaining = [0.0, dock, 0.42, distance + 1.0]
    advance = [dock, 0.5 * (dock + cruise), cruise]
    budget = np.r_[0.0, np.cumsum(np.diff(remaining) / advance)]
    cost = np.interp(distance, remaining, budget)
    count = max(3, int(np.ceil(cost)))
    phase = np.linspace(cost, 0.0, count + 1)
    forward = 1.0 - np.interp(phase[1:], budget, remaining) / distance
    return np.r_[forward, 1.0]  # collect the trailing foot at the station


def _swing_schedule(start, goal, landings, offsets, first_swing, brake_at_goal):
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
        if brake_at_goal and i >= len(landings) - 2:
            # Brake before the operation handoff. Pace the last advancing swing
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


def _landing_geometry(start, goal, turn, progress, first_swing, *, align_to_path=False):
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
    opening = 0.0
    if abs(turn) > 0.01 and np.linalg.norm(goal[0, :2] - start[0, :2]) < 1e-8:
        opening = _smooth(np.clip((0.18 - minimum) / 0.03, 0, 1))
    if align_to_path:
        chord = goal[0, :2] - start[0, :2]
        length = np.linalg.norm(chord)
        along = chord / length
        start_mid = start_offsets.mean(axis=0)
        end_mid = end_offsets.mean(axis=0)
    else:
        cruise = _cruise_foot_offsets(start, goal, progress, first_swing)
    placed = start[4:, :2].copy()
    offsets = []
    for k, u in enumerate(progress):
        side = (first_swing + k) % 2
        angle = heading + turn * u
        left = np.array([-np.sin(angle), np.cos(angle)])
        center = (1 - u) * start[0, :2] + u * goal[0, :2]
        local = (1 - u) * start_offsets[side] + u * end_offsets[side]
        if opening:
            # Open the landing arc about the two feet. With the pelvis
            # outside a narrow stance, using it as the initial centre can
            # leave the inside foot on the wrong side for several swings.
            opened = (1 - u) * start_offsets[:, 1].mean() + end_offsets[side, 1]
            local[1] = (1 - opening) * local[1] + opening * opened
        forward = np.array([np.cos(angle), np.sin(angle)])
        landing = center + local[0] * forward + local[1] * left
        if align_to_path:
            # The station can face across the path. Remove the fore-aft
            # stagger about the ankle midpoint while cruising, then blend
            # back to the requested station yaw and stance before stopping.
            local_mid = (1 - u) * start_mid + u * end_mid
            stagger = (local[0] - local_mid[0]) * (forward @ along) + (
                local[1] - local_mid[1]
            ) * (left @ along)
            weight = _smooth(np.clip(length * u / 0.12, 0, 1))
            weight *= _smooth(np.clip(length * (1 - u) / 0.24, 0, 1))
            landing -= weight * stagger * along
        elif cruise is not None:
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


def planar_approach(
    measured_poses,
    stand,
    anchor_pose,
    *,
    path_xy=None,
    station_width=OPERATION_STANCE_WIDTH_M,
):
    """Generate a 50 Hz approach. Optional waypoints are intermediate world XY.

    Only the object-relative destination XY/yaw and measured start pose determine
    the route. Intermediate waypoints use the transit stance. A station_width
    of None also ends in transit stance when a separate measured stage sets
    the working width before a deep reach.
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
        # At the work station leave lateral room for tracking error on touchdown.
        # An intermediate waypoint can keep the narrower walking stance.
        width = 0.21 + 0.04 * _smooth(np.clip((distance - 0.80) / 0.20, 0, 1))
        if index == len(points) - 1 and station_width is not None:
            width = station_width
        walk, stance = _walk_leg(current, step, turn, stance_width=width, approach=True)
        poses.append(walk[1:])
        supports.append(stance[1:])
        current = walk[-1].copy()
    return np.concatenate(poses), np.concatenate(supports), goal


def _pivot_leg(start, goal, turn, *, stance_width, loaded=False):
    """Synthesize an in-place turn using foot-heading bisector yaw and BVP LIPM preview.

    Unlike translational steps, each swing rotates up to PIVOT_TURN_PER_STEP_RAD
    about the stance midpoint (allowing odd or even step counts), holds pelvis yaw
    fixed during double-support weight transfer, rotates pelvis yaw smoothly to the
    bisector of both foot headings during swing, and places ZMP in the current
    stance foot's heading frame with C2 zero-velocity/acceleration endpoints.
    """
    start_yaw = _yaw(start[0])
    toe_yaws = [
        float(
            np.clip(
                _angle_difference(_yaw(start[body_i]), start_yaw),
                -np.deg2rad(6),
                np.deg2rad(6),
            )
        )
        for body_i in (4, 5)
    ]
    origin = start[4:, :2].mean(axis=0)
    target_mid = goal[4:, :2].mean(axis=0)
    count = max(2, int(np.ceil(abs(turn) / PIVOT_TURN_PER_STEP_RAD)) + 1)
    first = int(turn < 0)

    feet = start[4:].copy()
    foot_headings = [start_yaw, start_yaw]
    pelvis_yaw = start_yaw
    zmp_cur = start[0, :2].copy()

    samples_feet = [feet.copy()]
    samples_support = [np.ones(2, dtype=bool)]
    samples_zmp = [zmp_cur.copy()]
    samples_yaw = [pelvis_yaw]

    def add_phase(n_ticks, zmp_goal, swing_side=None, foot_dest=None, yaw_goal=None):
        nonlocal zmp_cur, pelvis_yaw
        before_feet = feet.copy()
        yaw0 = pelvis_yaw
        z0 = zmp_cur.copy()
        for k in range(1, n_ticks + 1):
            t = k / n_ticks
            u = _smooth(t)
            f_now = before_feet.copy()
            sup = np.ones(2, dtype=bool)
            if swing_side is not None:
                f_now[swing_side] = _blend(before_feet[swing_side], foot_dest, u)
                lift = 64.0 * (t * (1.0 - t)) ** 3
                f_now[swing_side, 2] += PIVOT_SWING_HEIGHT_M * lift
                sup[swing_side] = k == n_ticks
            samples_feet.append(f_now)
            samples_support.append(sup)
            samples_zmp.append((1.0 - u) * z0 + u * zmp_goal)
            samples_yaw.append(
                yaw0 if yaw_goal is None else yaw0 + u * (yaw_goal - yaw0)
            )
        zmp_cur = zmp_goal.copy()
        if swing_side is not None:
            feet[swing_side] = foot_dest.copy()
        if yaw_goal is not None:
            pelvis_yaw = yaw_goal

    first_transfer_end = PIVOT_TRANSFER_TICKS
    min_gap = min(0.18, stance_width)
    for i in range(count):
        u = min(1.0, (i + 1) / (count - 1))
        angle = start_yaw + u * turn
        side = (first + i) % 2
        stance_side = 1 - side
        if i == count - 1:
            xy = goal[4 + side, :2].copy()
        else:
            mid = (1.0 - u) * origin + u * target_mid
            left = np.array([-np.sin(angle), np.cos(angle)])
            xy = mid + (0.5 - side) * stance_width * left
            # Guard narrow or strongly offset starting stances from stepping too
            # close to the planted foot without distorting normal wide pivots.
            outward = left if side == 0 else -left
            gap = float((xy - feet[stance_side, :2]) @ outward)
            if gap < min_gap:
                xy = xy + (min_gap - gap) * outward
        foot_dest = feet[side].copy()
        foot_dest[:2] = xy
        foot_dest[2] = (1.0 - u) * start[4 + side, 2] + u * goal[4 + side, 2]
        foot_dest[3:] = Rotation.from_euler("z", angle + toe_yaws[side]).as_quat(
            scalar_first=True
        )

        stance_yaw = foot_headings[stance_side]
        zmp_offset = Rotation.from_euler("z", stance_yaw).apply(
            [
                PIVOT_FORWARD_BALANCE_M,
                (2 * stance_side - 1) * PIVOT_SUPPORT_INSET_M,
                0.0,
            ]
        )[:2]
        zmp_goal = feet[stance_side, :2] + zmp_offset

        foot_headings[side] = angle
        root_goal = 0.5 * (foot_headings[0] + foot_headings[1])

        add_phase(PIVOT_TRANSFER_TICKS, zmp_goal)
        add_phase(
            PIVOT_SWING_TICKS,
            zmp_goal,
            swing_side=side,
            foot_dest=foot_dest,
            yaw_goal=root_goal,
        )

    settle_idx = len(samples_zmp)
    add_phase(PIVOT_SETTLE_TICKS, goal[0, :2])
    hold_idx = len(samples_zmp)
    add_phase(PIVOT_HOLD_TICKS, goal[0, :2])

    n = len(samples_zmp)
    com_h = max(0.50, float(start[0, 2]) * 0.90)
    pelvis_xy = _preview_com(
        samples_zmp,
        start[0, :2],
        goal[0, :2],
        com_h,
        first_transfer_end,
        settle_idx,
        hold_idx,
    )
    yaws = np.asarray(samples_yaw)
    walk = np.repeat(start[None], n, axis=0)
    walk[:, 0, :2] = pelvis_xy
    delta_z = Rotation.from_euler("z", (yaws - start_yaw)[:, None])
    walk[:, 0, 3:] = (delta_z * rotation(start[0, 3:])).as_quat(scalar_first=True)
    ticks = np.arange(n)
    to_endpoint = np.minimum(ticks, ticks[::-1])
    weight = _smooth(np.clip(to_endpoint / 25.0, 0.0, 1.0))
    walk[:, 0, 2] -= max(0.0, start[0, 2] - PIVOT_DIP_FLOOR_M) * weight
    relative = start[1:4, :3] - start[0, :3]
    for body in range(1, 4):
        walk[:, body, :3] = walk[:, 0, :3] + delta_z.apply(relative[body - 1])
        walk[:, body, 3:] = (delta_z * rotation(start[body, 3:])).as_quat(
            scalar_first=True
        )
    if loaded:
        walk[:, 3, 2] = start[3, 2]
    walk[:, 4:] = np.asarray(samples_feet)
    return walk, np.asarray(samples_support, dtype=bool)


def _quad_j_curve(origin, start_yaw, target_mid, end_yaw, n=401, *, fraction=None):
    """Build a smooth quadratic J-curve entering target_mid tangent to end_yaw."""
    length = float(np.linalg.norm(target_mid - origin))
    if fraction is None:
        fraction = CURVED_APPROACH_CTRL_FRAC
    if not np.isfinite(fraction) or fraction <= 0:
        raise ValueError("Expected a positive finite control point fraction")
    d_ctrl = min(fraction * length, CURVED_APPROACH_CTRL_MAX_M)
    ctrl = target_mid - d_ctrl * np.array([np.cos(end_yaw), np.sin(end_yaw)])
    u = np.linspace(0.0, 1.0, n)[:, None]
    pts = (1.0 - u) ** 2 * origin + 2.0 * (1.0 - u) * u * ctrl + u**2 * target_mid
    vel = 2.0 * (1.0 - u) * (ctrl - origin) + 2.0 * u * (target_mid - ctrl)
    yaws = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    yaws += end_yaw - yaws[-1]
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(ds)]
    return pts, yaws, arc


def _curved_approach_leg(start, goal, turn, *, stance_width, fraction=None):
    """Walk forward along a tangent-aligned J-curve into an angled work station.

    Keeps the body aligned with the local path tangent instead of crab-walking
    diagonally across the chord, using foot-heading bisector pelvis yaw,
    stance-frame ZMP placement, and C2 BVP LIPM preview.
    """
    start_yaw = _yaw(start[0])
    end_yaw = start_yaw + turn
    origin = start[4:, :2].mean(axis=0)
    target_mid = goal[4:, :2].mean(axis=0)

    pts, yaws, arc = _quad_j_curve(
        origin, start_yaw, target_mid, end_yaw, fraction=fraction
    )
    arc_len = float(arc[-1])

    progress = _forward_progress(arc_len, oblique_docking=False)
    total_yaw = abs(float(yaws[0] - start_yaw)) + float(np.sum(np.abs(np.diff(yaws))))
    min_advances = max(
        len(progress) - 1,
        int(np.ceil(arc_len / CURVED_APPROACH_STRIDE_M)),
        int(np.ceil(total_yaw / CURVED_APPROACH_MAX_YAW_STEP_RAD)),
    )
    if min_advances > len(progress) - 1:
        dock = min(0.16, 0.25 * arc_len)
        u_pre = np.linspace(0.0, 1.0 - dock / arc_len, min_advances)[1:]
        progress = np.r_[u_pre, 1.0, 1.0]

    # Swing the trailing foot along the initial curve tangent (rotation-invariant).
    fwd0 = np.array([np.cos(yaws[0]), np.sin(yaws[0])])
    stagger = float((start[4, :2] - start[5, :2]) @ fwd0)
    first = int(stagger >= -1e-8)

    toe_yaws = [
        float(
            np.clip(
                _angle_difference(_yaw(start[body_i]), start_yaw),
                -np.deg2rad(6),
                np.deg2rad(6),
            )
        )
        for body_i in (4, 5)
    ]
    start_width = float(
        np.clip(
            (start[4, :2] - start[5, :2])
            @ np.array([-np.sin(start_yaw), np.cos(start_yaw)]),
            0.18,
            0.28,
        )
    )

    feet = start[4:].copy()
    foot_headings = [start_yaw, start_yaw]
    pelvis_yaw = start_yaw
    zmp_cur = start[0, :2].copy()

    samples_feet = [feet.copy()]
    samples_support = [np.ones(2, dtype=bool)]
    samples_zmp = [zmp_cur.copy()]
    samples_yaw = [pelvis_yaw]

    def add_phase(n_ticks, zmp_goal, swing_side=None, foot_dest=None, yaw_goal=None):
        nonlocal zmp_cur, pelvis_yaw
        before_feet = feet.copy()
        yaw0 = pelvis_yaw
        z0 = zmp_cur.copy()
        for k in range(1, n_ticks + 1):
            t = k / n_ticks
            u = _smooth(t)
            f_now = before_feet.copy()
            sup = np.ones(2, dtype=bool)
            if swing_side is not None:
                f_now[swing_side] = _blend(before_feet[swing_side], foot_dest, u)
                lift = 64.0 * (t * (1.0 - t)) ** 3
                f_now[swing_side, 2] += PIVOT_SWING_HEIGHT_M * lift
                sup[swing_side] = k == n_ticks
            samples_feet.append(f_now)
            samples_support.append(sup)
            samples_zmp.append((1.0 - u) * z0 + u * zmp_goal)
            samples_yaw.append(
                yaw0 if yaw_goal is None else yaw0 + u * (yaw_goal - yaw0)
            )
        zmp_cur = zmp_goal.copy()
        if swing_side is not None:
            feet[swing_side] = foot_dest.copy()
        if yaw_goal is not None:
            pelvis_yaw = yaw_goal

    first_transfer_end = CURVED_APPROACH_TRANSFER_TICKS
    count = len(progress)
    for i, u_arc in enumerate(progress):
        side = (first + i) % 2
        stance_side = 1 - side
        if i == count - 1 or (i == count - 2 and u_arc >= 1.0 - 1e-9):
            xy = goal[4 + side, :2].copy()
            angle = end_yaw
        else:
            s_val = float(u_arc) * arc_len
            px = float(np.interp(s_val, arc, pts[:, 0]))
            py = float(np.interp(s_val, arc, pts[:, 1]))
            angle = float(np.interp(s_val, arc, yaws))
            if i == 0:
                angle = start_yaw + float(np.clip(angle - start_yaw, -0.40, 0.40))
            w_i = (1.0 - float(u_arc)) * min(start_width, 0.22) + float(
                u_arc
            ) * stance_width
            left = np.array([-np.sin(angle), np.cos(angle)])
            xy = np.array([px, py]) + (0.5 - side) * w_i * left
            outward = left if side == 0 else -left
            gap = float((xy - feet[stance_side, :2]) @ outward)
            min_gap = min(0.18, w_i)
            if gap < min_gap:
                xy = xy + (min_gap - gap) * outward

        foot_dest = feet[side].copy()
        foot_dest[:2] = xy
        foot_dest[2] = (1.0 - float(u_arc)) * start[4 + side, 2] + float(u_arc) * goal[
            4 + side, 2
        ]
        foot_dest[3:] = Rotation.from_euler("z", angle + toe_yaws[side]).as_quat(
            scalar_first=True
        )

        travel = float(np.linalg.norm(xy - feet[side, :2]))
        swing_ticks = round(20 * max(1.0, np.sqrt(travel / 0.32)))
        if i >= count - 2:
            speed = 0.78 if i == count - 2 else 0.32
            swing_ticks = max(swing_ticks, int(np.ceil(50 * travel / speed)))

        stance_yaw = foot_headings[stance_side]
        zmp_offset = Rotation.from_euler("z", stance_yaw).apply(
            [
                PIVOT_FORWARD_BALANCE_M,
                (2 * stance_side - 1) * PIVOT_SUPPORT_INSET_M,
                0.0,
            ]
        )[:2]
        zmp_goal = feet[stance_side, :2] + zmp_offset

        foot_headings[side] = angle
        root_goal = 0.5 * (foot_headings[0] + foot_headings[1])

        add_phase(CURVED_APPROACH_TRANSFER_TICKS, zmp_goal)
        add_phase(
            swing_ticks,
            zmp_goal,
            swing_side=side,
            foot_dest=foot_dest,
            yaw_goal=root_goal,
        )

    settle_idx = len(samples_zmp)
    add_phase(PIVOT_SETTLE_TICKS, goal[0, :2])
    hold_idx = len(samples_zmp)
    add_phase(20, goal[0, :2])

    n = len(samples_zmp)
    com_h = max(0.50, float(start[0, 2]) * 0.90)
    pelvis_xy = _preview_com(
        samples_zmp,
        start[0, :2],
        goal[0, :2],
        com_h,
        first_transfer_end,
        settle_idx,
        hold_idx,
    )
    yaw_arr = np.asarray(samples_yaw)
    walk = np.repeat(start[None], n, axis=0)
    walk[:, 0, :2] = pelvis_xy
    delta_z = Rotation.from_euler("z", (yaw_arr - start_yaw)[:, None])
    walk[:, 0, 3:] = (delta_z * rotation(start[0, 3:])).as_quat(scalar_first=True)
    relative = start[1:4, :3] - start[0, :3]
    for body in range(1, 4):
        walk[:, body, :3] = walk[:, 0, :3] + delta_z.apply(relative[body - 1])
        walk[:, body, 3:] = (delta_z * rotation(start[body, 3:])).as_quat(
            scalar_first=True
        )
    walk[:, 4:] = np.asarray(samples_feet)
    return walk, np.asarray(samples_support, dtype=bool)


def _walk_leg(
    start,
    displacement,
    turn,
    *,
    stance_width=0.21,
    loaded=False,
    approach=False,
    allow_curve=True,
):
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
    pivoting = distance < 1e-8 and abs(turn) > 0.01
    if pivoting:
        return _pivot_leg(start, goal, turn, stance_width=stance_width, loaded=loaded)
    start_yaw = _yaw(start[0])
    if (
        approach
        and allow_curve
        and not loaded
        and CURVED_APPROACH_MIN_DIST_M <= distance <= CURVED_APPROACH_MAX_DIST_M
    ):
        path_yaw = float(np.arctan2(displacement[1], displacement[0]))
        start_err = abs(_angle_difference(start_yaw, path_yaw))
        end_err = abs(_angle_difference(heading, path_yaw))
        if (
            max(start_err, end_err) > CURVED_APPROACH_MIN_ANGLE_RAD
            and max(start_err, end_err) < CURVED_APPROACH_MAX_ANGLE_RAD
        ):
            return _curved_approach_leg(start, goal, turn, stance_width=stance_width)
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
    # A moderately angled pickup stance can still be reached in forward
    # strides when departing along the path. Keep short corrections, lateral
    # motion, and pivots on their own small-step schedule.
    docking_walk = (
        approach
        and not forward_leg
        and distance >= 0.55
        and abs(turn) < 0.75
        and forward_axis @ displacement > 0.94 * distance
        and final_forward @ displacement > 0.64 * distance
    )
    forward_leg = forward_leg or docking_walk
    landings = (
        _forward_progress(
            distance,
            oblique_docking=docking_walk
            and final_forward @ displacement < 0.75 * distance,
        )
        if forward_leg
        else _landing_progress(distance, turn)
    )
    side_axis = Rotation.from_euler("z", _yaw(start[0])).apply([0, 1, 0])[:2]
    lateral = side_axis @ displacement
    if distance < 1e-8:
        first_swing = int(turn < 0)
    elif docking_walk or abs(lateral) <= 1e-8 * distance:
        # On a forward departure, swing the trailing foot. A symmetric stance has
        # a fixed right-foot tie break independent of the room's orientation.
        stagger = (start[4, :2] - start[5, :2]) @ (displacement / distance)
        first_swing = int(stagger >= -1e-8)
    else:
        first_swing = int(lateral < 0)
    landings, offsets = _landing_geometry(
        start, goal, turn, landings, first_swing, align_to_path=docking_walk
    )
    steps = len(landings)
    stride_ticks = (
        _swing_schedule(
            start, goal, landings, offsets, first_swing, loaded or docking_walk
        )
        if forward_leg
        else None
    )
    if loaded and pivoting:
        # Pivots travel only a short arc per foot. Lingering on each leg
        # sends the preview pelvis wide of the stance midpoint. Keep the
        # 6 ticks of double support and use the medial CoP and smooth swing
        # of the loaded gait, with 18 ticks for the rotating foot.
        stride_ticks = [24] * steps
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
    ticks = np.arange(len(walk))
    to_endpoint = np.minimum(ticks, ticks[::-1])
    if pivoting:
        # Leave knee travel for lateral loading during a pivot. Restore the
        # pickup reference height before the first forward step.
        weight = _smooth(np.clip(to_endpoint / 30, 0, 1))
        walk[:, 0, 2] -= max(0.0, start[0, 2] - 0.735) * weight
    if loaded and distance >= 1e-8:
        # A forward-tilted pickup posture accumulates early foot loading
        # over successive cruise strides. Keep the grip in the heading frame
        # while easing that pelvis tilt out and back in at the two handoffs.
        angles = rotation(walk[:, 0, 3:]).as_euler("xyz")
        forward_lean = np.clip(angles[0, 1] / np.deg2rad(5), 0, 1)
        if forward_lean > 0:
            weight = forward_lean * _smooth(np.clip(to_endpoint / 40, 0, 1))
            angles[:, :2] *= 1 - weight[:, None]
            walk[:, 0, 3:] = Rotation.from_euler("xyz", angles).as_quat(
                scalar_first=True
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
    if loaded and pivoting:
        # Flex the legs for the weight transfer without lowering the gripping
        # wrist and carton back onto the pickup surface.
        walk[:, 3, 2] = start[3, 2]
    if steps > 4:
        # Let the tracking plant finish its final weight transfer with both
        # feet down before evaluating arrival and beginning the arm handoff.
        hold_ticks = 20
        walk = np.concatenate((walk, np.repeat(walk[-1:], hold_ticks, axis=0)))
        stance = np.concatenate((stance, np.repeat(stance[-1:], hold_ticks, axis=0)))
    return walk, stance


def retract_approach_wrist(walk, carton_xy):
    """Keep the open right wrist clear on a retry after the hand displaced the carton."""
    separation = walk[:, 3, :2] - np.asarray(carton_xy)
    radius = np.linalg.norm(separation, axis=1)
    direction = separation.copy()
    coincident = radius < 1e-8
    # A wrist directly over the carton withdraws toward the body.
    direction[coincident] = walk[coincident, 0, :2] - carton_xy
    direction[np.linalg.norm(direction, axis=1) < 1e-8] = [-1.0, 0.0]
    # The first frame must remain the measured reset, even for a near spawn.
    blend = _smooth(np.clip(np.arange(len(walk)) / 20.0, 0, 1))
    offset = blend * np.maximum(APPROACH_WRIST_CLEARANCE_M - radius, 0.0)
    scale = offset / np.linalg.norm(direction, axis=1)
    walk[:, 3, :2] += scale[:, None] * direction
    return float(offset.max(initial=0.0))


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
