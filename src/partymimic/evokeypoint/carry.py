"""Compose a loaded turn and walk between the extracted pick and bin-local place."""

from dataclasses import replace

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .release import LOADED_LIFT_M
from .skill import _interpolate, _quintic, compose
from .stabilize import _footsteps, _smooth
from .walking import _angle_difference, _walk_leg, _yaw

LOADED_STANCE_WIDTH = 0.30
LOADED_TURN_STANCE_WIDTH = 0.24
TURN_TRACKING_RESERVE_M = 0.065
CARTON_TURN_RESERVE_M = 0.025
RETREAT_DISTANCE_M = 0.18


class CarryLayoutError(ValueError):
    """The requested approach cannot be reached by a forward loaded leg."""


def turn_clearance(scene, turn):
    """Sweep the measured, closed grasp about the pelvis, independently of the live plant."""
    model, current = scene.model, scene.data
    probe = mj.MjData(model)
    probe.qpos[:] = current.qpos
    table = model.geom("table_geom").id
    collision = [
        g
        for g, (part, _) in enumerate(scene.geom_part)
        if part >= 0
        and (
            model.geom_contype[g] & model.geom_conaffinity[table]
            or model.geom_conaffinity[g] & model.geom_contype[table]
        )
    ]
    root = scene.root_qadr
    quat = slice(root + 3, root + 7)
    orientation = Rotation.from_quat(current.qpos[quat], scalar_first=True)
    carton = scene.milk_qadr
    carton_xyz = slice(carton, carton + 3)
    carton_quat = slice(carton + 3, carton + 7)
    pivot = current.qpos[root : root + 3]
    carton_rot = Rotation.from_quat(current.qpos[carton_quat], scalar_first=True)
    carton_corners = (
        carton_rot.apply(scene.release_geometry.carton)
        + current.qpos[carton_xyz]
        - pivot
    )
    table_frame = current.geom_xmat[table].reshape(3, 3)
    table_half = model.geom_size[table]
    robot_boxes = model.geom_aabb[collision]
    gap, carton_gap, closest = np.inf, np.inf, None
    samples = int(np.ceil(abs(turn) / np.deg2rad(5))) + 1
    for angle in np.linspace(0, turn, samples):
        rotation = Rotation.from_euler("z", angle)
        probe.qpos[quat] = (rotation * orientation).as_quat(scalar_first=True)
        # Transform all eight corners of the held collision envelope. Distance
        # between the table and the enclosing box in its frame is a lower bound
        # on true clearance even for a tilted, off-centre grasp.
        corners = (
            pivot + rotation.apply(carton_corners) - current.geom_xpos[table]
        ) @ table_frame
        separation = np.maximum(
            corners.min(axis=0) - table_half, -table_half - corners.max(axis=0)
        )
        carton_gap = min(carton_gap, float(np.linalg.norm(np.maximum(0, separation))))
        mj.mj_kinematics(model, probe)
        # For separated convex meshes some MuJoCo distance queries return zero.
        # A proven gap between enclosing boxes is a lower bound for that query.
        geom_frames = probe.geom_xmat[collision].reshape(-1, 3, 3)
        centers = (
            probe.geom_xpos[collision]
            + (geom_frames @ robot_boxes[:, :3, None])[..., 0]
        )
        centers = (centers - current.geom_xpos[table]) @ table_frame
        half_sizes = (abs(table_frame.T @ geom_frames) @ robot_boxes[:, 3:, None])[
            ..., 0
        ]
        bounds = np.linalg.norm(
            np.maximum(abs(centers) - half_sizes - table_half, 0), axis=1
        )
        for g, bound in zip(collision, bounds, strict=True):
            if bound >= gap:
                continue
            distance = mj.mj_geomDistance(model, probe, g, table, 0.4, None)
            if bound > 0:
                distance = max(float(bound), distance)
            if distance < gap:
                gap, closest = float(distance), model.body(model.geom_bodyid[g]).name
    # The nearest horizontal edge gives a retreat side even for a rotated or
    # off-centre table. At a corner the direction points diagonally out.
    local = (current.qpos[root : root + 3] - current.geom_xpos[table]) @ table_frame
    half = model.geom_size[table, :2]
    outward = local[:2] - np.clip(local[:2], -half, half)
    if np.linalg.norm(outward) < 1e-8:
        side = np.argmin(half - abs(local[:2]))
        outward[side] = 1 if local[side] >= 0 else -1
    normal = (table_frame @ np.r_[outward / np.linalg.norm(outward), 0])[:2]
    return {
        "triggered": bool(
            abs(turn) > np.deg2rad(5)
            and (gap < TURN_TRACKING_RESERVE_M or carton_gap < CARTON_TURN_RESERVE_M)
        ),
        "min_swept_robot_table_gap_m": gap,
        "min_swept_carton_table_gap_m": carton_gap,
        "carton_gap_geometry": "table-frame bounding box of rigidly swept collision corners",
        "carton_reserve_m": CARTON_TURN_RESERVE_M,
        "closest_body": closest,
        "tracking_reserve_m": TURN_TRACKING_RESERVE_M,
        "outward_xy": normal.tolist(),
    }


def pickup_evidence(rows, grasp):
    """Require current lift clearance and five successive measured loaded samples."""
    recent = rows[max(grasp, len(rows) - 5) :]
    loads = np.stack([r["task_contact"] for r in recent])
    clear = (loads[:, 1] > 0.05) & (loads[:, 2:4] < 0.05).all(axis=1)
    lift = float(recent[-1]["milk"][2] - rows[0]["milk"][2])
    return {
        "passed": bool(lift > LOADED_LIFT_M and len(clear) == 5 and clear.all()),
        "current_lift_m": lift,
        "required_lift_m": LOADED_LIFT_M,
        "min_hand_N": float(loads[:, 1].min()),
        "held_samples": int(clear.sum()),
    }


def retreat_steps(first, displacement, normal):
    """Move each loaded foot back, with a short lead-and-collect when straddling the path."""
    heading = _yaw(first[0])
    forward = np.array([np.cos(heading), np.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    goal = first.copy()
    goal[:, :2] += displacement
    goal[4:, :2] = goal[0, :2] - 0.035 * forward + np.outer([0.11, -0.11], left)
    for foot in (4, 5):
        toe = np.clip(_angle_difference(_yaw(first[foot]), heading), -0.10, 0.10)
        goal[foot, 3:] = Rotation.from_euler("z", heading + toe).as_quat(
            scalar_first=True
        )

    # A short lead and collect works when the starting ankles straddle the
    # retreat line. If both start on the same side, that third swing adds a
    # second lateral crossing after both feet can already reach the goal.
    # Resolve this once per loaded-grasp plan with a 5 mm measurement margin.
    path_normal = np.array([-displacement[1], displacement[0]]) / np.linalg.norm(
        displacement
    )
    ankle_offsets = (first[4:, :2] - first[0, :2]) @ path_normal
    line_misses_stance = ankle_offsets.min() > 0.005 or ankle_offsets.max() < -0.005
    landings = [1.0, 1.0] if line_misses_stance else [0.45, 1.0, 1.0]
    count = len(landings)
    ticks = [28] * count
    end = 20 + sum(ticks) + 15
    poses = np.repeat(first[None], end + 1, axis=0)
    poses[-1] = goal
    poses, support = _footsteps(
        poses,
        np.ones((len(poses), 2), bool),
        end,
        count,
        tuck=False,
        first_swing=int(displacement @ left < 0),
        landings=landings,
        stride_ticks=ticks,
    )
    poses[:, 1:4, :3] = poses[:, 0:1, :3] + (first[1:4, :3] - first[0, :3])
    t = np.arange(len(poses))
    taper = _smooth(np.clip(t / 22, 0, 1) * np.clip(t[::-1] / 25, 0, 1))
    poses[:, 3, :3] += taper[:, None] * np.r_[0.065 * normal, 0.025]
    return (
        np.concatenate((poses, np.repeat(poses[-1:], 12, axis=0))),
        np.concatenate((support, np.ones((12, 2), bool))),
    )


def await_loaded_lift(ref):
    """Finish a slow physical lift on planted feet, without playing the source turn."""
    transfer = next(p for p in ref.segments if p["name"] == "transfer")
    start, end = transfer["start"], transfer["end"]
    ticks = np.arange(end - start + 1)
    poses, stance = ref.poses.copy(), ref.stance.copy()
    poses[start : end + 1] = poses[start]
    # The source lift event can precede the physical clearance threshold. Give
    # the closed wrist vertical clearance while the pelvis and feet stay put.
    poses[start : end + 1, 3, 2] += 0.09 * _quintic(np.clip(ticks / 32, 0, 1))
    stance[start : end + 1] = True
    return replace(ref, poses=poses, stance=stance)


RISE_TICKS = 54
RISE_WAIT_TICKS = 35


def loaded_rise(measured):
    """Stand with both feet fixed, preserving yaw and gently bringing the closed grip in."""
    goal = measured.copy()
    goal[:4, 2] += max(0.0, 0.770 - measured[0, 2])
    toward = measured[0, :2] - measured[3, :2]
    goal[3, :2] += 0.065 * toward / max(np.linalg.norm(toward), 0.065)
    for body in (0, 1):
        rot = Rotation.from_quat(measured[body, 3:], scalar_first=True)
        angles = rot.as_euler("xyz")
        # Retain a modest forward carry lean while unloading lateral waist bend.
        angles[:2] = np.clip(
            angles[:2], np.deg2rad([-3.0, -5.0]), np.deg2rad([3.0, 8.0])
        )
        if body == 1:
            heading = _yaw(measured[0])
            angles[2] = heading + np.clip(
                _angle_difference(angles[2], heading), -np.deg2rad(15), np.deg2rad(15)
            )
        goal[body, 3:] = Rotation.from_euler("xyz", angles).as_quat(scalar_first=True)
    weights = _quintic(np.linspace(0.0, 1.0, RISE_TICKS + 1))
    return _interpolate(measured, goal, weights[:, None, None])


def rise_readiness(rows):
    """Evaluate the achieved standing posture and bilateral support at 50 Hz."""
    poses = np.stack([r["actual"][:2] for r in rows[-5:]])
    feet = np.stack([r["foot_ground_N"] for r in rows[-5:]])
    torso = Rotation.from_quat(poses[:, 1, 3:], scalar_first=True).as_euler(
        "xyz", degrees=True
    )
    heights = [r["actual"][0, 2] for r in rows[-6:]]
    speed = float(np.abs(np.diff(heights)).max() * 50)
    held = all(
        r["task_contact"][1] > 0.05
        and max(r["task_contact"][2:4]) < 0.05
        and r["robot_table_N"] <= 1
        for r in rows[-5:]
    )
    upright = bool(np.max(abs(torso[:, 0])) <= 12 and np.max(abs(torso[:, 1])) <= 18)
    return {
        "passed": bool(
            poses[:, 0, 2].min() >= 0.69
            and feet.min() >= 20
            and speed <= 0.10
            and upright
            and held
        ),
        "loaded_and_clear": held,
        "pelvis_height_m": float(poses[-1, 0, 2]),
        "peak_vertical_speed_mps": speed,
        "min_foot_load_lr_N": feet.min(axis=0).tolist(),
        "torso_roll_pitch_deg": torso[-1, :2].tolist(),
    }


def prepare_carry_pick(ref, pickup_bin, destination):
    """Schedule pickup while reserving the route decision for a measured grasp."""
    pending = await_loaded_lift(ref)
    deadline = next(p["end"] for p in ref.segments if p["name"] == "transfer")
    try:
        provisional, route = insert_carry_walk(ref, pickup_bin, destination)
    except CarryLayoutError:
        # The nominal source place station can lie too near the requested bin
        # even when the actual pickup station allows a normal forward approach.
        return pending, {
            "retreat_start": deadline,
            "retreat_end": deadline,
            "turn_start": deadline,
            "straight_start": deadline,
            "arrival_frame": deadline,
            "place_start": deadline + 1,
        }
    # Preserve the scheduled contact phases used by registration and grasp
    # rollback. Only the pickup prefix can enter a packet before dispatch.
    provisional.poses[: deadline + 1] = pending.poses[: deadline + 1]
    provisional.stance[: deadline + 1] = pending.stance[: deadline + 1]
    return provisional, route


def dispatch_loaded_route(
    ref, pickup_bin, scene, frame, measured, *, cruise_height=None
):
    """Assess the direct sweep first, and rebuild from the same live pose if needed."""
    destination = scene.anchors()["bin"][:2]
    options = {
        "dispatch_frame": frame,
        "retreat_pose": measured,
        "cruise_height": cruise_height,
    }
    revised, route = insert_carry_walk(ref, pickup_bin, destination, **options)
    clearance = turn_clearance(scene, route["turn_rad"])
    clearance["direct_turn_rad"] = route["turn_rad"]
    if clearance["triggered"]:
        revised, route = insert_carry_walk(
            ref,
            pickup_bin,
            destination,
            retreat_normal=clearance["outward_xy"],
            **options,
        )
    if cruise_height is not None and not route["place_from_stance"]:
        route["cruise_pelvis_height_from_pick_station_m"] = float(cruise_height)
    return revised, route, clearance


def _raise_carry_reference(poses, delta_z, ticks, *, level_grip=False):
    """Ease upward from the measured handoff without moving the planned feet."""
    weight = _quintic(np.clip(np.arange(len(poses)) / ticks, 0, 1))
    stop = 3 if level_grip else 4
    poses[:, :stop, 2] += weight[:, None] * max(0.0, delta_z)


def insert_carry_walk(
    ref,
    pick_bin_xy,
    bin_xy,
    *,
    retreat_normal=None,
    retreat_pose=None,
    dispatch_frame=None,
    cruise_height=None,
):
    """Keep the demonstrated body-to-bin offset, approaching the new station forwards.

    The reference before the splice is already expanded in the pickup layout.
    A cylindrical A-3 bin admits placing from any yaw. Rotate the place skill
    about the new bin by the same yaw as the loaded turn, preserving the demonstrated
    reach distance and hand attitude relative to the carton.
    """
    transfer = next(p for p in ref.segments if p["name"] == "transfer")
    source_end = transfer["end"]
    cut = source_end if dispatch_frame is None else dispatch_frame
    if not 0 <= cut or (dispatch_frame is not None and retreat_pose is None):
        raise ValueError(
            "Transport dispatch requires a nonnegative frame and a measured lift pose"
        )
    first = ref.poses[source_end]
    center = first[0, :2]
    heading = _yaw(first[0])
    old_offset = Rotation.from_euler("z", -heading).apply(
        np.r_[np.asarray(pick_bin_xy) - center, 0.0]
    )
    retreat_start = first if retreat_pose is None else retreat_pose
    retreat = retreat_start[None]
    retreat_support = np.ones((1, 2), dtype=bool)
    displacement = np.zeros(2)
    if retreat_normal is not None:
        normal = np.asarray(retreat_normal)
        retreat_heading = _yaw(retreat_start[0])
        backward = -np.array([np.cos(retreat_heading), np.sin(retreat_heading)])
        direction = 0.60 * normal + 0.40 * backward
        displacement = RETREAT_DISTANCE_M * direction / np.linalg.norm(direction)
        retreat, retreat_support = retreat_steps(retreat_start, displacement, normal)
        if cruise_height is not None:
            # Keep some knee travel for the backward steps near the table.
            _raise_carry_reference(
                retreat, min(cruise_height, 0.760) - retreat[0, 0, 2], 75
            )
    retreat_end = cut + len(retreat) - 1
    pivot = retreat[-1]
    place_from_stance = np.array_equal(pick_bin_xy, bin_xy)
    if place_from_stance:
        # At the original low station the bin is within the demonstrated reach.
        # Keep both feet at the achieved stance while rejoining its place anchors.
        turn, distance, travel_yaw = 0.0, 0.0, _yaw(pivot[0])
        turn_poses, turn_support = pivot[None], np.ones((1, 2), dtype=bool)
        walk = np.repeat(pivot[None], 16, axis=0)
        walk_support = np.ones((len(walk), 2), dtype=bool)
        goal = pivot[0, :2]
    else:
        to_bin = np.asarray(bin_xy) - pivot[0, :2]
        radius = np.linalg.norm(to_bin)
        if radius <= abs(old_offset[1]):
            raise CarryLayoutError("Bin is too close to reach by a forward carry leg")
        # In the final heading frame, the bin relative to the turn point must be
        # (walking distance + demonstrated forward offset, demonstrated lateral offset).
        forward = np.sqrt(radius**2 - old_offset[1] ** 2)
        distance = forward - old_offset[0]
        if distance <= 0.05:
            raise CarryLayoutError(
                "New bin layout needs at least 5 cm of forward carry"
            )
        travel_yaw = np.arctan2(to_bin[1], to_bin[0]) - np.arctan2(
            old_offset[1], forward
        )
        turn = _angle_difference(travel_yaw, _yaw(pivot[0]))
        direction = np.array([np.cos(travel_yaw), np.sin(travel_yaw)])
        if abs(turn) < 1e-8:
            turn_poses, turn_support = pivot[None], np.ones((1, 2), dtype=bool)
        else:
            turn_poses, turn_support = _walk_leg(
                pivot,
                np.zeros(2),
                turn,
                stance_width=LOADED_TURN_STANCE_WIDTH,
                loaded=True,
            )
            if cruise_height is not None:
                # Preserve the planner's knee yield relative to the endpoints
                # and its world-level gripping wrist throughout the turn.
                middle_height = turn_poses[len(turn_poses) // 2, 0, 2]
                _raise_carry_reference(
                    turn_poses,
                    min(cruise_height, 0.753) - middle_height,
                    50,
                    level_grip=True,
                )
        walk, walk_support = _walk_leg(
            turn_poses[-1],
            distance * direction,
            0.0,
            stance_width=LOADED_STANCE_WIDTH,
            loaded=True,
        )
        if cruise_height is not None:
            _raise_carry_reference(walk, cruise_height - walk[0, 0, 2], 50)
        goal = walk[-1, 0, :2]
    rotation = Rotation.from_euler("z", _angle_difference(travel_yaw, heading))
    translation = goal - rotation.apply(np.r_[center, 0])[:2]
    transform = np.r_[translation, 0.0, rotation.as_quat(scalar_first=True)]
    moved = compose(transform, ref.poses[source_end + 1 :])
    place_stance = ref.stance[source_end + 1 :]
    if place_from_stance:
        # Register the body to the upright station, then recover the actual bin
        # as the centre of the right-wrist placement trajectory.
        registered_bin = rotation.apply(np.r_[pick_bin_xy, 0])[:2] + translation
        moved[:, 3, :2] += np.asarray(bin_xy) - registered_bin
        moved[:, 4:] = pivot[4:]
        place_stance = np.ones_like(place_stance)
    else:
        for foot in (4, 5):
            moved[:, foot, :3] += (
                walk[-1, foot, :3] - compose(transform, first[foot])[:3]
            )
    if dispatch_frame is not None:
        # The measured carrying posture may differ markedly from the source
        # place entry. Rejoin it continuously after the analytic footfalls.
        opening = np.flatnonzero(ref.hand[source_end + 1 :, 1] < 0.5)
        join_ticks = min(40, int(opening[0]) + 1 if len(opening) else len(moved))
        blend = _quintic(np.clip(np.arange(1, len(moved) + 1) / join_ticks, 0, 1))
        moved = _interpolate(walk[-1], moved, blend[:, None, None])
    added = len(retreat) + len(turn_poses) + len(walk) - 3
    prefix = np.minimum(np.arange(cut + 1), source_end)
    end = cut + added
    poses = np.concatenate(
        (ref.poses[prefix[:-1]], retreat, turn_poses[1:], walk[1:], moved)
    )
    hand = np.concatenate(
        (
            ref.hand[prefix],
            np.repeat(ref.hand[prefix[-1:]], added, axis=0),
            ref.hand[source_end + 1 :],
        )
    )
    stance = np.concatenate(
        (
            ref.stance[prefix],
            retreat_support[1:],
            turn_support[1:],
            walk_support[1:],
            place_stance,
        )
    )
    shift = end - source_end
    segments = []
    for p in ref.segments:
        if p["name"] == "place":
            left, right = end, p["end"] + shift
        elif p["name"] == "transfer":
            left, right = min(p["start"], cut), end
        else:
            left, right = p["start"], min(p["end"], cut)
        segments.append({**p, "start": left, "end": right})
    source_prefix_end = (
        min(cut, transfer["start"]) if dispatch_frame is not None else cut
    )
    events = {t: v for t, v in ref.events.items() if t <= source_prefix_end}
    events.update({t + shift: v for t, v in ref.events.items() if t >= source_end})
    return replace(
        ref,
        poses=poses,
        hand=hand,
        stance=stance,
        segments=segments,
        events=events,
        time=np.arange(len(poses)) / 50,
    ), {
        "retreat_start": cut,
        "retreat_end": retreat_end,
        "turn_start": cut + len(retreat) - 1,
        "straight_start": cut + len(retreat) + len(turn_poses) - 2,
        "arrival_frame": end,
        "place_start": end + 1,
        "goal_xyyaw": [*goal.tolist(), float(travel_yaw)],
        "turn_rad": float(turn),
        "distance_m": float(distance),
        "retreat_delta_xy_m": displacement.tolist(),
        "place_from_stance": bool(place_from_stance),
    }
