"""Finish a failed delivery without handing a released fruit back to the policy."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ...ik import rotation
from ...skill import _interpolate
from ...stabilize import WalkingIK
from ...walking import _yaw
from ..terminal_stance import _fk
from .delivery import check_release
from .ik import project_upper_queue
from .plan import Plan, _ease
from .stream import LOOKAHEAD, Queue

# Control ticks from the stationary placement fork. The first ten references
# (including fingers) have already been consumed by Sparse5.
OPEN_TICKS = 14
WITHDRAW = LOOKAHEAD + OPEN_TICKS + 2
RETRACT_TICKS = 24
RISE = WITHDRAW + RETRACT_TICKS + LOOKAHEAD
RISE_TICKS = 48
DWELL = 17
FINISH_TICKS = RISE + RISE_TICKS + DWELL


def _upright(scene, start, feet, *, setback=0.0):
    """Neutral joint-space guide, then re-solve both legs at the planted feet."""
    goal = start.copy()
    goal[:2] = feet[:, :2].mean(0)
    # Keep the feet anchored while allowing a small rearward hip bias
    # when the thighs would sweep through the table edge on the way up.
    yaw = _yaw(start[:7])
    goal[:2] -= setback * np.array([np.cos(yaw), np.sin(yaw)])
    goal[2] = 0.765
    goal[3:7] = Rotation.from_euler("z", yaw).as_quat(scalar_first=True)
    # G1 witness order is free root, 12 leg, 3 waist, 7 left and 7 right arm.
    goal[19:22] = 0
    for i, side in ((22, 1), (29, -1)):
        goal[i : i + 7] = [0.10, 0.26 * side, 0, 0.30, 0, 0, 0]
    u = _ease(np.linspace(0, 1, RISE_TICKS + 1)[1:])[:, None]
    guide = start * (1 - u) + u * goal
    guide[:, :7] = _interpolate(start[:7], goal[:7], u)
    ik = WalkingIK(scene.model)
    target = np.stack([_fk(ik, state) for state in guide])
    target[:, 4:] = feet
    return target


def finish_plan(
    scene, node, *, outward=0.115, back=0.085, lift=-0.015, early_left=True, setback=0.0
):
    """Open at rest, slide clear of the handle, then stand with fixed supports."""
    initial = node.tail.pose[LOOKAHEAD - 1]
    measured = scene.keypoints()
    frame = Rotation.from_euler("z", _yaw(initial[0]) - _yaw(measured[0]))
    basket = scene.data.body("basket")
    axes = basket.xmat.reshape(3, 3)
    near = np.copysign(1.0, (measured[0, :3] - basket.xpos) @ axes[:, 0])
    right = np.copysign(1.0, (measured[3, :3] - measured[2, :3]) @ axes[:, 1])
    delta = np.array(
        [[near * 0.015, -right * 0.04, 0.065], [near * back, right * outward, lift]]
    )
    t = np.arange(RISE)
    path = np.repeat(initial[None], RISE, axis=0)
    path[:LOOKAHEAD] = node.tail.pose[:LOOKAHEAD]
    # Move the free hand away first. Even a stationary left wrist can
    # graze the handle as the trunk reacts to opening the opposite hand.
    left_start = LOOKAHEAD if early_left else WITHDRAW
    progress = _ease((t[:, None] - [left_start, WITHDRAW]) / RETRACT_TICKS)
    path[LOOKAHEAD:, 2:4, :3] += progress[LOOKAHEAD:, :, None] * frame.apply(
        delta @ axes.T
    )
    hands = (
        node.tail.hands[LOOKAHEAD - 1]
        * (1 - _ease((t - LOOKAHEAD) / OPEN_TICKS))[:, None]
    )
    hands[:LOOKAHEAD] = node.tail.hands[:LOOKAHEAD]
    packet, w, audit = project_upper_queue(
        scene, Queue(path, hands), node.locked_q, RISE - LOOKAHEAD
    )
    info = {
        "left_start": left_start,
        "setback_m": setback,
        "withdraw_delta_m": delta.tolist(),
        "withdraw": audit,
    }
    if not audit["ok"]:
        return None, {**info, "reason": "withdraw_" + audit["reason"]}

    # Include the committed stationary overlap in the second speed audit.
    target = _upright(scene, w[-1], initial[4:], setback=setback)
    p = np.concatenate([packet.pose[-LOOKAHEAD:], target])
    stand, q, audit = project_upper_queue(
        scene, Queue(p, np.zeros((len(p), 2))), w[-LOOKAHEAD:], RISE_TICKS
    )
    info["stand"] = audit
    if not audit["ok"]:
        return None, {**info, "reason": "stand_" + audit["reason"]}

    def combine(a, b):
        return np.concatenate(
            [a[:-LOOKAHEAD], b, np.repeat(b[-1:], DWELL + LOOKAHEAD, axis=0)]
        )

    queue = Queue(combine(packet.pose, stand.pose), combine(hands, stand.hands))
    return Plan(queue, combine(w, q), FINISH_TICKS, info), info


class Safety:
    """Physical checks for the teacher suffix, including substep contact spikes."""

    def __init__(self):
        self.basket = self.table = 0.0
        self.load = None
        self.drift = 0.0
        self.feet = None
        self.tilt = []
        self.height = []

    def observe(self, scene, substep):
        c = scene.contacts()
        self.basket = max(self.basket, c["basket_left"], c["basket_right"])
        self.table = max(self.table, c["robot_table_N"])
        if substep == 3:
            pose = scene.keypoints()
            support = float(min(c["foot_ground_N"]))
            self.load = support if self.load is None else min(self.load, support)
            feet = pose[4:, :2]
            if self.feet is None:
                self.feet = feet.copy()
            self.drift = max(
                self.drift, float(np.linalg.norm(feet - self.feet, axis=1).max())
            )
            up = rotation(pose[1, 3:]).as_matrix()[2, 2]
            self.tilt.append(float(np.rad2deg(np.arccos(np.clip(up, -1, 1)))))
            self.height.append(float(pose[0, 2]))

    def summary(self, *, require_upright=True):
        quality = {
            "peak_hand_basket_N": self.basket,
            "peak_table_N": self.table,
            "min_support_N": self.load,
            "ankle_drift_m": self.drift,
            "max_final_tilt_deg": max(self.tilt[-10:]),
            "min_final_height_m": min(self.height[-10:]),
        }
        quality["ok"] = bool(
            self.basket <= 0.05
            and self.table <= 1
            and self.load >= 20
            and self.drift <= 0.02
            and len(self.tilt) >= 10
            and (
                not require_upright
                or (
                    quality["max_final_tilt_deg"] <= 10
                    and quality["min_final_height_m"] >= 0.72
                )
            )
        )
        return quality


def finish(engine, trace, node, plan):
    branch = engine.restore(trace, node)
    safety = Safety()
    engine.execute(
        branch,
        plan.queue,
        plan.ticks,
        plan.witness,
        capture=False,
        finish_observer=safety.observe,
    )
    release = check_release(branch.rows, node.t)
    quality = safety.summary()
    ok = (
        len(branch.rows) == node.t + plan.ticks
        and branch.monitor.hold >= 10
        and branch.monitor.summary()["ok"]
        and quality["ok"]
        and release["ok"]
        and release["detach_t"] <= node.t + WITHDRAW
    )
    return branch, {
        "ok": bool(ok),
        "release": release,
        "safety": quality,
        "release_start_t": node.t,
        "left_withdraw_t": node.t + plan.audit["left_start"],
        "withdraw_t": node.t + WITHDRAW,
        "rise_t": node.t + RISE,
        "upright_t": node.t + RISE + RISE_TICKS,
        "end_t": len(branch.rows),
    }
