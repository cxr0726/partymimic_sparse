"""Deterministic contact-space corrections of a failed L-9 student trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ...ik import rotation
from ...skill import _interpolate, _quintic, compose, inverse
from ...walking import _yaw
from ..placement import apple_grasp_span_geometry
from .ik import project_repair, project_upper_queue
from .rollout import project_queue
from .stream import LOOKAHEAD, Queue


@dataclass
class Plan:
    queue: Queue
    witness: np.ndarray | None
    ticks: int
    audit: dict


def _ease(x):
    return _quintic(np.clip(x, 0.0, 1.0))


def _limited(v, cap):
    return v * min(1.0, cap / max(np.linalg.norm(v), 1e-9))


def _first(test):
    ids = np.flatnonzero(test)
    return int(ids[0]) if len(ids) else None


def _grasp(skill, stage):
    """Recover a wrist pose in the object's frame, independent of table yaw."""
    apple = stage == "apple"
    key = "stage2_apple" if apple else "stage1a_lift"
    table = skill["keyframes"][key]
    side = skill["stages"][stage + "_hand"]
    item = next(x for x in table["items"] if x["hand"][side] >= 0.5)
    wrist = compose(skill["initial"]["anchors"][table["frame"]], item["pose"][side + 2])
    return compose(inverse(skill["initial"]["anchors"][stage]), wrist)


def changes(scene, skill, rows, stage, t0):
    """Yield contact, shift and retiming. Optional fourth value shifts just the grip."""
    hands = np.stack([r.hands for r in rows])
    if stage in ("basket", "apple"):
        idx = int(stage == "apple")
        # A pulse during an earlier phase is not a grasp on this branch.
        g = _first((np.arange(len(rows)) >= t0) & (hands[:, idx] >= 0.5))
        if g is None or g - t0 < LOOKAHEAD + 8:
            return
        anchors = scene.anchors()
        relative = _grasp(skill, stage)
        measured = rows[g - 1].actual[2 + idx]
        # Evaluate the demonstration target against the live object, not
        # against the nominal pelvis or the roll of a displaced apple.
        target = compose(anchors[stage], relative)
        if stage == "apple":
            center, _ = apple_grasp_span_geometry(scene, 1)
            prev = np.array([r.actual[3] for r in rows[g - 6 : g]])
            cavity = prev[:, :3] + rotation(prev[:, 3:]).apply(center)
            offset = anchors["apple"][:3] - np.median(cavity, axis=0)
            offset[2] = np.clip(target[2] - measured[2], -0.007, 0.005)
            # Half-closed finger geometry is an estimate. Test deterministic
            # gains on the measured miss rather than perturbing the object.
            for gain, z, delay in (
                (0.82, 0.0, 0),
                (0.50, 0.0, 0),
                (1.0, -0.005, 4),
                (0.60, 0.0, 0),
                (1.15, 0.002, 6),
                (0.9, 0.008, 2),
            ):
                yield g, _limited(offset * gain + [0, 0, z], 0.105), delay
            # Only shift the fingers once the wrist is already close to the fruit.
            if np.linalg.norm(offset[:2]) < 0.055:
                for ticks in (-6, 4):
                    yield g, 0.45 * offset, 0, ticks
        else:
            # The middle arc of the handle runs along local Y. Align the
            # finger cavity across the handle and in height, without dragging
            # a viable grasp along the arc to match a particular demo wrist.
            center, _ = apple_grasp_span_geometry(scene, 0)
            handle = anchors["basket"]
            basis = rotation(handle[3:])
            cavity = measured[:3] + rotation(measured[3:]).apply(center)
            local = basis.inv().apply(cavity - handle[:3])
            goal = relative[:3] + rotation(relative[3:]).apply(center)
            goal[1] = np.clip(local[1], -abs(goal[1]), abs(goal[1]))
            # A handle can slide out while the fingers are still closing. Try a
            # timing-only edit before moving a well-centred grasp along the arc.
            if np.linalg.norm((goal - local)[[0, 2]]) < 0.045:
                for ticks in (-4, 4):
                    yield g, np.zeros(3), 0, ticks
            for depth, height in ((-0.018, 0.016), (0.0, 0.016), (-0.018, 0.0)):
                correction = basis.apply(goal + [depth, 0, height] - local)
                yield g, _limited(correction, 0.065), 0
            # Also allow a change of grasp station when correction along
            # the handle is essential.
            err = target[:3] - measured[:3]
            err[2] = np.clip(err[2] + 0.014, -0.012, 0.012)
            for gain, z, delay in (
                (0.45, 0.0, 0),
                (0.7, 0.006, 3),
                (0.25, 0.01, 0),
                (0.9, 0.0, 4),
            ):
                yield g, _limited(err * gain + [0, 0, z], 0.060), delay
        return
    if stage == "delivery":
        # The node already passed M4. Ignore single-packet finger chatter
        # before the fruit was picked up.
        if hands[t0, 1] < 0.5:
            return
        opening = _first((np.arange(len(rows)) > t0) & (hands[:, 1] < 0.5))
        g = min(len(rows) - 1, opening if opening is not None else len(rows) - 1)
        if g - t0 < LOOKAHEAD + 8:
            return
        # Object-to-mouth correction from the measured *carried object*.
        # Preserve some horizontal approach velocity when crossing the rim.
        goal = scene.data.body("basket").xpos - rows[g - 1].apple
        # Correct the cross-track miss first, then the distance to the mouth.
        # The student carries horizontal velocity through its release.
        axis = scene.data.body("basket").xmat.reshape(3, 3)[:, 0]
        forward = axis.copy()
        forward[2] = 0
        forward /= max(np.linalg.norm(forward), 1e-8)
        lateral = goal - np.dot(goal, forward) * forward
        lateral[2] = 0.0
        goal[2] = np.clip(0.165 + goal[2], 0.0, 0.05)
        # An apple can already be inside the rim while the wrist is about
        # to hook the handle. In that case keep some stand-off on the near
        # side, instead of asking the fingers to pass through the centre.
        if np.linalg.norm(goal[:2]) < 0.15:
            near = goal - np.copysign(0.17, goal @ forward) * forward
            near[2] = max(near[2], 0.025)
            for gain in (0.75, 1.0):
                yield g, _limited(near * gain, 0.10), 22
        shift = 0.32 * goal + 0.43 * lateral
        yield g, _limited(shift, 0.12), 18
        yield g, _limited(shift * 0.55, 0.08), 24
        for gain, delay in ((0.48, 36), (0.65, 40), (0.35, 30), (0.80, 44)):
            yield g, _limited(goal * gain, 0.155), delay
    elif stage == "carry":
        # Loss while still closing: slow the lift and reduce the lever arm.
        g = t0 + 40
        if g < len(rows) and hands[t0, 0] > 0.5:
            toward = rows[t0].actual[0, :3] - rows[t0].basket
            toward[2] = 0.0
            for cap, delay in ((0.016, 18), (0.032, 26), (0.0, 32)):
                yield g, _limited(toward, cap), delay


def plan(engine, trace, node, stage, change, *, upper_only=False):
    """Only edit commands beyond the last executed Sparse5 horizon."""
    g, shift, delay = change[:3]
    grip_shift = change[3] if len(change) == 4 else 0
    t0 = node.t
    contact = g - t0 + delay
    reach = {"apple": 48, "basket": 74, "delivery": -14, "carry": 38}[stage]
    n = max(54, contact + reach)
    if stage == "basket" and 150 < n and contact <= 86:
        n = 150
    if n > 150:
        return None, {"reason": "outside_local_horizon", "duration": n}
    side = int(stage in ("apple", "delivery"))
    i = np.arange(n + 50)
    # Monotone ease-in time stretch. Never rewind the command clock.
    ready = max(LOOKAHEAD + 5, contact - 4)
    slowed = np.minimum(i, i - delay * _ease((i - LOOKAHEAD) / (ready - LOOKAHEAD)))
    source = np.maximum.accumulate(slowed).clip(0, len(trace.rows) - 1 - t0)
    left = source.astype(int)
    right = np.minimum(left + 1, len(trace.rows) - 1 - t0)
    frac = (source - left)[:, None]
    rows = trace.rows[t0 : t0 + int(right.max()) + 1]

    def interp(field, pose=True):
        v = np.stack([getattr(r, field) for r in rows])
        if pose:
            return _interpolate(v[left], v[right], frac[..., None])
        return v[left] + frac * (v[right] - v[left])

    cmd, hands, measured = interp("pose"), interp("hands", False), interp("actual")
    if grip_shift:
        hands[:, side] = hands[np.clip(i - grip_shift, 0, len(i) - 1), side]
    if stage == "delivery":
        # Even the uncommitted blend hints stay closed. Opening must come
        # from a new post-repair student observation, never the failed clip.
        hands[LOOKAHEAD:, 1] = np.maximum(
            hands[LOOKAHEAD:, 1], max(0.9, hands[LOOKAHEAD, 1])
        )
    elif stage == "apple":
        # Do not feed an opening pulse from a failed grasp to the handback.
        held_start = contact + grip_shift + 3
        hands[held_start:, 1] = np.maximum(hands[held_start:, 1], 0.94)
    elif stage == "carry":
        hands[:, 0] += (1.0 - hands[:, 0]) * _ease((i - LOOKAHEAD) / 10)
    # The previous packet is binding even when inspecting a native rollout.
    nominal = node.tail.splice(Queue(cmd, hands))
    hold = contact + (22 if stage in ("apple", "basket") else 12)
    rise = max(LOOKAHEAD, ready - 45)
    weight = _ease((i - rise) / (ready - rise)) * (1 - _ease((i - hold) / 34))
    delta = weight[:, None] * shift
    # Only B and its locked future are physically committed. The next
    # eight frames are blend hints, never the student's replacement chunk.
    stop = n + LOOKAHEAD
    fitted, audit = project_repair(
        engine.scene,
        nominal.pose[:stop],
        measured[:stop],
        delta[:stop],
        "right" if side else "left",
        upper_only=upper_only,
    )
    audit.update(
        stage=stage,
        contact=g,
        delay=delay,
        duration=n,
        delta_m=shift.tolist(),
        grip_shift=grip_shift,
        method="upper_body" if upper_only else "whole_body",
    )
    if not audit["ok"]:
        return None, {**audit, "reason": "ik"}
    # IK solved for the observed wrist. Express the increment in the
    # command heading, without aligning the queue to measured world XY.
    yaw = _yaw(nominal.pose[0, 0]) - _yaw(measured[0, 0])
    result = nominal.pose.copy()
    offset = delta.copy()
    offset[:stop] = fitted[:, 2 + side, :3] - nominal.pose[:stop, 2 + side, :3]
    offset[stop : stop + 8] += (offset[stop - 1] - delta[stop - 1]) * (
        1 - _ease(np.arange(8) / 7)
    )[:, None]
    result[:, 2 + side, :3] = nominal.pose[:, 2 + side, :3] + Rotation.from_euler(
        "z", yaw
    ).apply(offset)
    queue = Queue(result, nominal.hands)
    witness = None
    if engine.certify and upper_only:
        queue, witness, projection = project_upper_queue(
            engine.scene, queue, node.locked_q, n
        )
        audit["projection"] = projection
        if not projection["ok"]:
            return None, {**audit, "ok": False, "reason": "upper_projection"}
    elif engine.certify:
        queue, witness = project_queue(engine.scene, queue, node.locked_q, n)
    if not np.array_equal(queue.pose[:LOOKAHEAD], node.tail.pose[:LOOKAHEAD]):
        raise AssertionError("A repair modified an already observed future pose")
    return Plan(queue, witness, n, audit), audit
