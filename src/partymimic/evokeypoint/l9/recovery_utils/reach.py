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
from .stream import LOOKAHEAD, Queue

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


def reach(engine, trace, node, skill, *, upper_only=False):
    """Yield one frozen candidate per attempt. Restore the same fork every time."""
    rejection = node.monitor.gates()["apple"]
    if rejection or skill["stages"]["apple_hand"] != 1:
        yield None, {"ok": False, "reason": rejection or "requires_right_hand"}
        return
    scene = engine.scene
    center, _ = apple_grasp_span_geometry(scene, 1)
    # First keep a margin on the demo bend. Only use its full range when
    # shorter reaches fail geometry or the physical test.
    for depth, descent, lean in (
        (0.0, 0.010, 0.9),
        (0.020, 0.005, 0.9),
        (0.010, 0.005, 0.9),
        (0.010, 0.005, 1.0),
    ):
        engine.restore(trace, node)
        stance = scene.keypoints()
        target, hands = _path(
            stance, scene.anchors(), skill, center, depth, descent, lean
        )
        if upper_only:
            # Preserve the real base and the free hand. Waist joints are
            # available but the wrist cannot pull the supporting legs.
            target[:, [0, 2]] = stance[[0, 2]]
            pose, q, gap = _solve(scene, target, None, active=3, upper_only=True)
            checks = _upper_audit(scene, target, pose, q, gap, 3)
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
        if upper_only:
            audit.update(checks)
        if not audit["ok"]:
            yield None, {**audit, "reason": "ik"}
            continue
        # Put the whole IK trajectory in the committed queue's horizontal
        # frame without sending the measured vs command global offset.
        pose[:, :, :2] += (node.tail.pose[0, 4:, :2] - pose[0, 4:, :2]).mean(axis=0)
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
