"""Reach a clear region over the basket with a held fruit before opening."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from ...ik import rotation
from ...skill import _interpolate
from ...walking import _yaw
from ..scene import BASKET_INSIDE_HALF_EXTENTS
from .ik import project_upper_queue
from .plan import Plan, _ease
from .stream import HANDOVER, LOOKAHEAD, Queue


def _angles(p):
    return rotation(p[3:]).as_euler("ZYX")


def _quat(angles):
    return Rotation.from_euler("ZYX", angles).as_quat(scalar_first=True)


def _brake(tail):
    """Use only the committed queue to create a short decelerating blend hint."""
    x, h = tail.pose[:LOOKAHEAD], tail.hands[:LOOKAHEAD]
    rate = 1 - np.arange(1, HANDOVER + 1) / HANDOVER
    # Extrapolate the last committed translation and relative rotation,
    # with velocity dropping linearly to zero at the join.
    hints = _interpolate(x[-2], x[-1], 1 + np.cumsum(rate)[:, None, None])
    return Queue(
        np.concatenate((x, hints)),
        np.concatenate((h, np.repeat(h[-1:], HANDOVER, axis=0))),
    )


def _around_post(
    path, join, duration, origin, heading, grip, basket, R, sx, sy, *, clear_left=False
):
    """Round the outside of a handle post in fruit space, keeping both hands clear."""
    t = np.arange(len(path))
    wrist = path[:, 3]
    offset = rotation(wrist[:, 3:]).apply(grip)
    local = (heading.inv().apply(wrist[:, :3] + offset) + origin - basket) @ R
    start, end = local[join], local[duration]
    # The post runs along the short edge of the opening. Leave room
    # outside that edge until the fruit is clear of the post laterally.
    outside = np.array([start[0], sy * 0.285, max(start[2], 0.19)])
    corner = np.array([sx * BASKET_INSIDE_HALF_EXTENTS[0], sy * 0.285, 0.19])

    def ramp(a, b):
        return _ease((t - a) / (b - a))[:, None]

    route = (
        start
        + (outside - start) * ramp(join, 36)
        + (corner - outside) * ramp(32, 72)
        + (end - corner) * ramp(68, duration - 20)
    )
    wrist[join:, :3] += heading.apply((route - local) @ R.T)[join:]
    # Brake residual approach velocity as soon as the unlocked suffix
    # begins. Decay the offset before traversing to the other side.
    wrist[:, :3] += (ramp(LOOKAHEAD, 20) - ramp(20, 36)) * heading.apply(
        R @ np.array([0, sy * 0.025, 0])
    )
    path[:, 2, :3] += ramp(join, 72) * heading.apply(
        R @ np.array([sx * 0.045, -sy * 0.055, 0.025])
    )
    if clear_left:
        # The passive fingers can catch the far post *before* crossing it.
        # Pull them back first. Fade this extra displacement out by the
        # corner so the final two-arm IK still targets the original reach.
        path[:, 2, :3] += (ramp(join, 34) - ramp(34, 72)) * heading.apply(
            R @ np.array([sx * 0.035, -sy * 0.022, 0.027])
        )


def _candidate(
    engine,
    trace,
    node,
    *,
    depth=0.09,
    height=0.185,
    pitch=48,
    hip=0,
    twist=20,
    turn=12,
    duration=92,
    y=0.025,
    around_post=False,
    clear_left=False,
):
    engine.restore(trace, node)
    scene = engine.scene
    pose = scene.keypoints()
    bk = scene.data.body("basket")
    fruit = scene.data.body("apple").xpos.copy()
    R = bk.xmat.reshape(3, 3)
    rel = R.T @ (fruit - bk.xpos)
    # Avoid the centre handle. Target the accessible opening on the robot's side.
    sg = np.copysign(1.0, (pose[0, :3] - bk.xpos) @ R[:, 0])
    target = bk.xpos + R @ np.array([sg * depth, np.clip(rel[1], -y, y), height])
    # Preserve the actual wrist-to-fruit transform. Only transfer relative
    # displacement to the virtual horizontal command frame.
    heading = Rotation.from_euler("z", _yaw(node.tail.pose[0, 0]) - _yaw(pose[0]))
    join = LOOKAHEAD + HANDOVER - 1
    start = node.tail.pose[join].copy()
    dest = start.copy()
    root = _angles(start[0])
    torso = _angles(start[1])
    # A modest pelvis tilt with stationary ankle targets actuates hip pitch.
    root[1] += np.deg2rad(hip)
    dest[0, 3:] = _quat(root)
    torso[0] = root[0] + np.deg2rad(twist)
    torso[1] = np.clip(np.deg2rad(pitch), root[1] - 0.08, root[1] + 0.40)
    torso[2] = np.clip(torso[2], -0.09, 0.09)
    dest[1, 3:] = _quat(torso)
    wrist = _angles(start[3])
    wrist[0] += np.deg2rad(turn)
    dest[3, 3:] = _quat(wrist)
    grip = rotation(pose[3, 3:]).inv().apply(fruit - pose[3, :3])
    dest[3, :3] = (
        node.tail.pose[0, 0, :3]
        + heading.apply(target - pose[0, :3])
        - rotation(dest[3, 3:]).apply(grip)
    )
    # Ease the carried object into a stationary reach, leaving a locked
    # plateau and a continuation for the next live policy prediction.
    t = np.arange(duration + 50)
    u = _ease((t - join) / (duration - join - 20))
    path = _interpolate(start, dest, u[:, None, None])
    path[:, 3, 2] += 0.018 * np.sin(np.pi * u)
    if around_post:
        _around_post(
            path,
            join,
            duration,
            pose[0, :3] - heading.inv().apply(node.tail.pose[0, 0, :3]),
            heading,
            grip,
            bk.xpos,
            R,
            sg,
            np.sign(rel[1]),
            clear_left=clear_left,
        )
    hands = np.tile([0.0, 1.0], (len(path), 1))
    q = node.tail.splice(Queue(path, hands))
    if np.any(q.hands[: duration + LOOKAHEAD, 1] < 0.5):
        return None, {"reason": "opening_already_committed"}
    q, w, a = project_upper_queue(scene, q, node.locked_q, duration, elbow_out=True)
    a.update(
        stage="delivery",
        method="around_post"
        if around_post
        else ("hip_place" if hip else "upper_place"),
        duration=duration,
        goal_m=(R.T @ (target - bk.xpos)).tolist(),
        depth=depth,
        height=height,
        turn=turn,
        pitch=pitch,
        hip=hip,
        twist=twist,
        clear_left=clear_left,
    )
    # Match the terminal blend hints to the solved plateau as well. The
    # unconstrained IK targets are not valid FK hints for the next query.
    q.pose[duration + LOOKAHEAD :] = q.pose[duration + LOOKAHEAD - 1]
    if not a["ok"]:
        return None, a
    return Plan(q, w, duration, a), a


def delivery(engine, trace, node):
    """Try planted arm/waist reaches before recruiting the hips."""
    if node.locked_q is None or len(node.tail.pose) < LOOKAHEAD + HANDOVER:
        yield None, {"reason": "missing_delivery_prefix"}
        return
    risk = trace.monitor.delivery_contacts.event
    if risk and risk.t - node.t < 25:
        # The normal near fork has at least 25 ticks before the hazard.
        # A fork just after handback can have much less time to brake.
        # Do not follow the already hazardous uncommitted wrist motion.
        node = replace(node, tail=_brake(node.tail))
    engine.restore(trace, node)
    x, y, _ = placement_state(engine.scene)["xyz_m"]
    # A measured strike on the rejected branch is evidence that even an
    # apparently wide initial X margin was unsafe. Approach the opening
    # from the outside edge and keep room for finger extension at release.
    # Command offsets include tracking error. Only the measured release and
    # detach coordinates determine whether the apple is over the opening.
    if risk and abs(y) > BASKET_INSIDE_HALF_EXTENTS[1]:
        # If already aligned with the opening in X, try the smaller
        # setback first. Otherwise leave more room for forward drift.
        routes = [(0.140, 0.090), (0.175, 0.080)]
        aligned = abs(x) <= BASKET_INSIDE_HALF_EXTENTS[0]
        routes.insert(0 if aligned else len(routes), (0.130, 0.055))
        for depth, margin in routes:
            yield _candidate(
                engine,
                trace,
                node,
                depth=depth,
                y=margin,
                height=0.170,
                pitch=47,
                twist=24,
                turn=24,
                duration=128,
                around_post=True,
                clear_left=True,
            )
    if abs(x) < 0.08 and abs(y) > BASKET_INSIDE_HALF_EXTENTS[1] + 0.04:
        yield _candidate(
            engine,
            trace,
            node,
            depth=0.13,
            height=0.175,
            pitch=47,
            twist=24,
            turn=24,
            duration=128,
            around_post=True,
        )
    # The opening is narrow on either side of the transverse handle. Vary
    # the target in basket space, with different wrist and torso postures.
    for options in (
        {"depth": 0.105},
        # Fingers can hook the transverse handle as the student opens
        # them. Try a lower wrist on the near side before reaching farther
        # in. These offsets are IK hints, never release tolerances. Only
        # actual positions inside the opening can pass both measured gates.
        {"depth": 0.150, "height": 0.140, "pitch": 46, "twist": 16, "turn": 0},
        {"depth": 0.150, "height": 0.155, "pitch": 48, "twist": 16, "turn": 6},
        {"depth": 0.125, "height": 0.150, "pitch": 42, "twist": 12, "turn": -10},
        {"depth": 0.078, "height": 0.165, "twist": 22, "pitch": 51, "turn": 4},
        {},
        {"depth": 0.110, "height": 0.175, "twist": 14, "pitch": 44, "turn": 0},
        {
            "depth": 0.095,
            "height": 0.195,
            "twist": 10,
            "pitch": 42,
            "turn": -10,
            "y": 0.045,
        },
        {"depth": 0.102, "height": 0.18, "twist": 16, "pitch": 52, "hip": 5, "turn": 6},
        {
            "depth": 0.088,
            "height": 0.18,
            "twist": 20,
            "pitch": 55,
            "hip": 8,
            "turn": 0,
            "y": 0.04,
        },
    ):
        yield _candidate(engine, trace, node, **options)


def placement_state(scene):
    """Basket-relative position and velocity, after the current control tick."""
    data = scene.data
    basket = data.body("basket")
    R = basket.xmat.reshape(3, 3)
    local = R.T @ (data.body("apple").xpos - basket.xpos)
    bvel = data.joint("basket_free").qvel
    v = R.T @ (data.joint("apple_free").qvel[:3] - bvel[:3]) - np.cross(bvel[3:], local)
    return {
        "xyz_m": local.tolist(),
        "speed_xy_mps": float(np.linalg.norm(v[:2])),
        "hand_N": scene.contacts()["apple_right"],
    }


def over_opening(sample, speed_limit):
    p = np.asarray(sample["xyz_m"])
    return bool(
        np.all(np.abs(p[:2]) <= BASKET_INSIDE_HALF_EXTENTS)
        and 0.10 <= p[2] <= 0.265
        and sample["speed_xy_mps"] <= speed_limit
    )


def ready_to_place(scene, trace):
    """Require controlled approach for the last 100 ms and quiet double support."""
    state = placement_state(scene)
    rows = trace.rows[-6:]
    p = np.array([x.apple - x.basket for x in rows]) @ scene.data.body(
        "basket"
    ).xmat.reshape(3, 3)
    speed = np.linalg.norm(np.diff(p, axis=0) * 50, axis=1)
    state.update(
        peak_speed_mps=float(speed.max()),
        min_support_N=float(min(scene.contacts()["foot_ground_N"])),
    )
    state["ok"] = bool(
        over_opening(state, 0.15)
        and state["peak_speed_mps"] <= 0.2
        and np.all(np.abs(p[1:, :2]) <= BASKET_INSIDE_HALF_EXTENTS)
        and state["min_support_N"] >= 20
    )
    return state


def check_release(rows, handback):
    """The controller must actually open over the basket, without a lateral throw."""
    opening = None
    for t in range(handback, len(rows)):
        sample = rows[t].place
        if sample is None:
            return {"ok": False, "reason": "no_release_measurement"}
        if opening is None and rows[t].hands[1] < 0.5:
            opening = t
        if sample["hand_N"] <= 0.05:
            if opening is None or opening < handback + LOOKAHEAD:
                return {
                    "ok": False,
                    "reason": "lost_before_open",
                    "detach_t": t + 1,
                    "detach": sample,
                }
            # Record the state entering the opening tick and the first
            # post-action state without a right hand contact.
            at_open = rows[opening - 1].place
            ok = over_opening(at_open, 0.35) and over_opening(sample, 0.35)
            return {
                "ok": ok,
                "reason": "ok" if ok else "off_target_or_fast",
                "open_t": opening,
                "detach_t": t + 1,
                "opening": at_open,
                "detach": sample,
            }
    return {"ok": False, "reason": "never_released"}
