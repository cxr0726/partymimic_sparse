"""An independent right-hand pickup from the post-placement milestone.

If the rollout's grasp is absent or unreachable, transfer one frozen skill
posture to the live object and stance. Leave transport and release to the student.
"""

from __future__ import annotations

import numpy as np

from ...ik import rotation
from ...skill import _interpolate, compose
from ...walking import _yaw
from ..placement import apple_grasp_span_geometry
from .ik import _solve, _upper_audit, project_upper_queue
from .plan import Plan, _ease, _grasp
from .rollout import project_queue
from .stream import HANDOVER, LOOKAHEAD, Queue

_CLOSE = 94
_DURATION = 150
# Unexecuted overlap for the next student prediction.
_LENGTH = _DURATION + 50


def _path(stance, anchors, skill, center, depth, descent, lean=0.9):
    """Build world-frame targets. Distances use metres and time uses 50 Hz."""
    frames = skill["keyframes"]["stage2_apple"]
    grasp = next(item for item in frames["items"] if item["hand"][1] >= 0.5)
    yaw = _yaw(anchors[frames["frame"]])
    heading = np.array([0, 0, 0, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    forward = rotation(heading[3:]).apply([1.0, 0.0, 0.0])

    # Keep both legs planted and transfer squat/lean around the observed feet.
    dest = compose(heading, grasp["pose"])
    dest[:, :3] += (stance[4:, :3] - dest[4:, :3]).mean(axis=0)
    dest[4:] = stance[4:]
    dest[:2] = _interpolate(stance[:2], dest[:2], np.array([lean]))

    # Skill provides the wrist orientation. Align the half-closed finger
    # cavity to the live apple centre, with a bounded depth adjustment.
    wrist = compose(anchors["apple"], _grasp(skill, "apple"))
    wrist[:3] = anchors["apple"][:3] - rotation(wrist[3:]).apply(center)
    wrist[:3] += forward * depth
    wrist[2] -= descent
    dest[3] = wrist

    i = np.arange(_LENGTH)
    start = LOOKAHEAD + 2
    w = _ease((i - start) / (_CLOSE - 4 - start))
    targets = _interpolate(stance, dest, w[:, None, None])
    targets[:, 3, 2] += 0.065 * np.sin(np.pi * w)
    hands = np.zeros((_LENGTH, 2))
    hands[:, 1] = _ease((i - _CLOSE + 2) / 4)
    # Wait for the close to develop load before raising the fruit.
    lift = _ease((i - _CLOSE - 18) / 40)
    targets[:, 3, 2] += 0.14 * lift
    targets[:, 0, :3] += (0.019 * forward + [0, 0, 0.024]) * lift[:, None]
    return targets, hands


def _reopen(node, targets, hands):
    """Preserve the actual missed grasp. Only open after the protected transition.

    Start with an upward clearance motion before crossing the fruit. Decay
    the locked wrist velocity instead of splicing a measured world position
    into a moving virtual reference. Keep the original 150-tick lift budget.
    """
    i = np.arange(len(hands))
    start = LOOKAHEAD + HANDOVER
    hands[:, 1] += (1 - _ease((i - start) / 8)) * node.tail.hands[LOOKAHEAD - 1, 1]
    clearance = _ease((i - LOOKAHEAD) / 21) * (1 - _ease((i - 34) / 35))
    targets[:, 3, 2] += 0.045 * clearance
    # Bring the load a little closer as the arm rises. A vertical-only
    # lift can drive the elbow against its extension bound after a miss.
    pull = targets[_CLOSE, 0, :2] - targets[_CLOSE, 3, :2]
    pull *= 0.045 / max(0.10, np.linalg.norm(pull))
    lift = _ease((i - _CLOSE - 18) / 40)
    targets[:, 3, :2] += lift[:, None] * pull
    targets[:, 3, 2] -= 0.026 * lift


def _continue_motion(node, pose):
    """Use only committed motion to build the uncommitted approach."""
    i = np.arange(len(pose)) - (LOOKAHEAD - 1)
    end = node.tail.pose[LOOKAHEAD - 1]
    delta = end[:, :3] - node.tail.pose[LOOKAHEAD - 2, :, :3]
    start = np.broadcast_to(end, pose.shape).copy()
    start[:, :, :3] += (6 * np.tanh(i / 6))[:, None, None] * delta
    return _interpolate(start, pose, _ease(i / 30)[:, None, None])


def reach(engine, trace, node, skill, *, upper_only=False, retry=False):
    """Yield one frozen candidate per attempt. Restore the same fork every time."""
    rejection = node.monitor.gates()["apple"]
    if retry:
        if node.t != node.monitor.miss.confirmed or not engine.certify:
            yield None, {"ok": False, "reason": "unconfirmed_miss"}
            return
        # A confirmed miss deliberately has a closed hand. Its own gate
        # requires measured empty fingers, support and a settled fruit.
        if rejection == "basket_unsettled":
            rejection = ""
    if rejection or skill["stages"]["apple_hand"] != 1:
        yield None, {"ok": False, "reason": rejection or "requires_right_hand"}
        return
    scene = engine.scene
    center, _ = apple_grasp_span_geometry(scene, 1)
    # First keep a margin on the demo bend. Only use its full range when
    # shorter reaches fail geometry or the physical test.
    variants = (
        (0.0, 0.010, 0.9),
        (0.020, 0.005, 0.9),
        (0.010, 0.005, 0.9),
        (0.010, 0.005, 1.0),
    )
    if retry:
        # Preserve finger clearance over the table. Bias the grip cavity
        # slightly above the fruit centre, then vary the reach in its plane.
        variants = ((0.0, -0.010, 0.90), (0.01, -0.006, 0.95))
        if not upper_only:
            variants += ((0.02, -0.010, 0.90), (-0.01, -0.006, 0.85), (0.0, 0.0, 0.85))
    for depth, descent, lean in variants:
        engine.restore(trace, node)
        stance = scene.keypoints()
        anchors = scene.anchors()
        if retry:
            # A rolling sphere's spin is unrelated to a viable grasp axis.
            anchors["apple"][3:] = scene.initial_anchors["apple"][3:]
        target, hands = _path(stance, anchors, skill, center, depth, descent, lean)
        if retry:
            _reopen(node, target, hands)
        if upper_only:
            # Preserve the real base and the free hand. Waist joints are
            # available but the wrist cannot pull the supporting legs.
            target[:, [0, 2]] = stance[[0, 2]]
            pose, q, gap = _solve(scene, target, None, active=3, upper_only=True)
            checks = _upper_audit(scene, target, pose, q, gap, 3)
        elif retry:
            # Use wrist orientation as a soft task while retaining the
            # position and stance tolerances through the entire lift.
            pose, _, gap = _solve(
                scene, target, None, active=3, wrist_rotation_weight=0.07
            )
        else:
            pose, _, gap = _solve(scene, target, None, active=3)
        errors = np.linalg.norm(pose[..., :3] - target[..., :3], axis=-1)
        wrist = float(errors[:, 3].max())
        feet = float(errors[:, 4:].max())
        audit = {
            "ok": bool(wrist <= 0.010 and feet <= 0.006 and gap >= -0.001),
            "stage": "apple",
            "method": "upper_reach" if upper_only else "skill_reach",
            "contact": node.t + _CLOSE,
            "duration": _DURATION,
            "depth_m": depth,
            "descent_m": descent,
            "lean_fraction": lean,
            "max_wrist_error_m": wrist,
            "max_support_error_m": feet,
            "min_guard_distance_m": float(gap),
        }
        if retry:
            audit.update(
                method="retry_" + audit["method"], first_close=node.monitor.miss.close
            )
        if upper_only:
            audit.update(checks)
        if not audit["ok"]:
            yield None, {**audit, "reason": "ik"}
            continue
        # Put the whole IK trajectory in the committed queue's horizontal
        # frame without sending the measured vs command global offset.
        pose[:, :, :2] += (node.tail.pose[0, 4:, :2] - pose[0, 4:, :2]).mean(axis=0)
        if retry:
            pose = _continue_motion(node, pose)
            # The discarded student's uncommitted future may already be
            # headed towards the basket. Extend only the locked boundary.
            pose[:LOOKAHEAD] = node.tail.pose[:LOOKAHEAD]
            hands[:LOOKAHEAD] = node.tail.hands[:LOOKAHEAD]
            queue = Queue(pose, hands)
        else:
            queue = node.tail.splice(Queue(pose, hands))
        witness = None
        if upper_only:
            queue, witness, projection = project_upper_queue(
                scene, queue, node.locked_q, _DURATION
            )
            audit["projection"] = projection
            if not projection["ok"]:
                yield None, {**audit, "ok": False, "reason": "upper_projection"}
                continue
        elif engine.certify:
            queue, witness = project_queue(scene, queue, node.locked_q, _DURATION)
        if not np.array_equal(queue.pose[:LOOKAHEAD], node.tail.pose[:LOOKAHEAD]):
            raise AssertionError("Apple pickup modified the committed lookahead")
        yield Plan(queue, witness, _DURATION, audit), audit
