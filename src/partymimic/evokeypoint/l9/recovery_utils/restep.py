"""Post-placement stance repair before an otherwise unreachable right-hand pickup."""

from __future__ import annotations

import numpy as np

from ...skill import compose, inverse
from ...walking import _angle_difference, _yaw
from ..docking import measured_docking_steps
from .plan import Plan, _ease
from .reach import reach
from .rollout import project_queue
from .stream import LOOKAHEAD, Queue

_SETTLE = 18
_WINDOW = 5


def _goal(skill, anchors):
    """Retarget the demonstration's ankle midpoint relative to the live apple."""
    stage = skill["keyframes"]["stage2_apple"]
    grip = next(it for it in stage["items"] if it["hand"][1] >= 0.5)
    apple = compose(
        inverse(skill["initial"]["anchors"][stage["frame"]]),
        skill["initial"]["anchors"]["apple"],
    )
    offset = np.mean(np.asarray(grip["pose"])[4:, :2], axis=0) - apple[:2]
    yaw = _yaw(anchors[stage["frame"]])
    axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return anchors["apple"][:2] + axes @ offset, yaw


def _feet(pose):
    return pose[4:, :2].mean(axis=0)


def _walk(tail, measured, goal, table, size, gain, clearance):
    """Plan in physical space, then express only relative motion in command XY."""
    target, yaw = goal
    start = tail.pose[LOOKAHEAD - 1].copy()
    shift = _feet(start) - _feet(measured)
    start[:, :2] -= shift
    # _walk_leg ends with both ankles 35 mm behind the pelvis. Reserve
    # extra clearance for bringing a knee forward during the swing.
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    dest = _feet(start) + gain * (target - _feet(start)) + 0.035 * forward
    heading = _yaw(start[0])
    heading += np.clip(_angle_difference(yaw, heading), -0.30, 0.30)
    step = measured_docking_steps(
        start, np.r_[dest, heading], table, size, clearance=clearance
    )
    if step is None:
        return None
    walk, _ = step
    # Leave both hands free. Retract the basket hand before moving sideways.
    w = _ease(np.arange(len(walk)) / 26)
    walk[:, 2, :2] -= 0.10 * w[:, None] * forward
    walk[:, 2, 2] += 0.04 * w
    walk[:, :, :2] += shift
    ticks = LOOKAHEAD + len(walk) + _SETTLE
    # The pickup requests an overlapping tail. Include overlap even when
    # this fork happens to be at the end of a short student packet.
    pose = np.concatenate(
        (tail.pose[:LOOKAHEAD], walk, np.repeat(walk[-1:], _SETTLE + 50, axis=0))
    )
    hands = np.zeros((len(pose), 2))
    hands[:LOOKAHEAD] = tail.hands[:LOOKAHEAD]
    hands[LOOKAHEAD : LOOKAHEAD + 10] = (
        tail.hands[LOOKAHEAD - 1] * (1 - _ease(np.arange(10) / 9))[:, None]
    )
    return Queue(pose, hands), ticks


def _support(scene):
    stance = scene.keypoints()
    yaw = _yaw(stance[0])
    lateral = np.array([-np.sin(yaw), np.cos(yaw)])
    feet = stance[4:, :2]
    speed = np.linalg.norm(scene.data.qvel[scene.root_vadr : scene.root_vadr + 2])
    return {
        "foot_width_m": float((feet[0] - feet[1]) @ lateral),
        "min_load_N": float(min(scene.contacts()["foot_ground_N"])),
        "root_speed_mps": float(speed),
    }


def _balanced(support):
    return (
        0.15 <= support["foot_width_m"] <= 0.40
        and support["min_load_N"] >= 20
        and support["root_speed_mps"] < 0.20
    )


def _land(engine, branch, queue, ticks, witness):
    """Require quiet double support for the last 100 ms of the step."""
    previous = branch.monitor.table_peak
    branch.monitor.table_peak = 0.0
    first = ticks - _WINDOW
    start = len(branch.rows)
    engine.execute(branch, queue, first, witness, capture=False)
    reason = ""
    for i in range(first, ticks):
        if len(branch.rows) != start + i or branch.monitor.fell:
            reason = "interrupted_step"
            break
        engine.execute(
            branch,
            queue.tail(i),
            1,
            None if witness is None else witness[i:],
            capture=False,
        )
        reason = branch.monitor.gates()["apple"]
        if reason or not _balanced(_support(engine.scene)):
            reason = reason or "unstable_landing"
            break
    peak = branch.monitor.table_peak
    branch.monitor.table_peak = max(previous, peak)
    if peak > 1.0:
        reason = "step_table_contact"
    return reason, peak


def _join(queue, witness, ticks, pickup, audit):
    """Join the two local plans, including the shared committed lookahead once."""
    for before, after in [
        (queue.pose, pickup.queue.pose),
        (queue.hands, pickup.queue.hands),
    ]:
        if not np.array_equal(before[ticks : ticks + LOOKAHEAD], after[:LOOKAHEAD]):
            raise AssertionError("Restep-to-pickup lookahead changed")
    q = Queue(
        np.concatenate((queue.pose[:ticks], pickup.queue.pose)),
        np.concatenate((queue.hands[:ticks], pickup.queue.hands)),
    )
    w = None
    if witness is not None:
        if not np.array_equal(
            witness[ticks : ticks + LOOKAHEAD], pickup.witness[:LOOKAHEAD]
        ):
            raise AssertionError("Restep-to-pickup witness changed")
        w = np.concatenate((witness[:ticks], pickup.witness))
    return Plan(q, w, ticks + pickup.ticks, audit)


def restep(engine, trace, node, skill):
    """After direct reach fails, try a measured two-foot correction, then re-solve."""
    info = {"stage": "apple", "method": "restep_reach", "ok": False}
    rejection = node.monitor.gates()["apple"]
    if rejection or skill["stages"]["apple_hand"] != 1:
        yield None, {**info, "reason": rejection or "requires_right_hand"}
        return
    if (
        node.tail is None
        or len(node.tail.pose) < LOOKAHEAD
        or np.max(node.tail.hands[:LOOKAHEAD]) >= 0.5
    ):
        yield None, {**info, "reason": "no_open_committed_stance"}
        return
    scene = engine.scene
    engine.restore(trace, node)
    anchors = scene.anchors()
    goal = _goal(skill, anchors)
    stance = scene.keypoints()
    before = float(np.linalg.norm(_feet(stance) - goal[0]))
    info.update(before=_support(scene), initial_stance_error_m=before)
    # Skip near-nominal stances and errors that call for re-navigation.
    # The correction itself is limited to 16 cm by measured_docking_steps.
    if not _balanced(info["before"]) or not (0.055 <= before <= 0.30):
        yield None, {**info, "reason": "no_stable_local_step"}
        return
    for gain, clearance in ((1.0, 0.16), (0.70, 0.18)):
        branch = engine.restore(trace, node)
        step = _walk(
            node.tail, stance, goal, anchors["table"], scene.table_size, gain, clearance
        )
        audit = {**info, "gain": gain, "clearance_m": clearance}
        if step is None or step[1] > 150:
            yield None, {**audit, "reason": "no_safe_footstep"}
            continue
        queue, ticks = step
        witness = None
        if engine.certify:
            queue, witness = project_queue(scene, queue, node.locked_q, ticks)
        reason, peak = _land(engine, branch, queue, ticks, witness)
        after = float(np.linalg.norm(_feet(scene.keypoints()) - goal[0]))
        audit.update(
            restep_ticks=ticks,
            final_stance_error_m=after,
            after=_support(scene),
            table_peak=peak,
        )
        if reason or after > before - 0.01:
            yield None, {**audit, "reason": reason or "insufficient_progress"}
            continue
        landed = engine.fork(branch)
        for pickup, log in reach(engine, branch, landed, skill):
            details = {**audit, "pickup": log, "ok": pickup is not None}
            if pickup is None:
                yield None, {**details, "reason": log["reason"]}
                continue
            details.update(
                contact=log["contact"],
                grasp_ticks=pickup.ticks,
                duration=ticks + pickup.ticks,
            )
            yield _join(queue, witness, ticks, pickup, details), details
