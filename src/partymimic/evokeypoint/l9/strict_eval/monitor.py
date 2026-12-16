"""Score autonomous L-9 rollouts with the Module 3 physical predicates."""

from dataclasses import asdict, dataclass
from math import cos, radians

import mujoco as mj
import numpy as np

from ..scene import apple_center_inside_basket


@dataclass(frozen=True)
class Event:
    t: int
    stage: str
    reason: str


def _digit_ids(model):
    # object IDs 6/7 correspond to digits 0..2/3..5, respectively.
    tags = {"basket": 6, "apple": 7}
    for i, side in enumerate(("left", "right")):
        for j, finger in enumerate(("thumb", "index", "middle")):
            prefix = f"{side}_hand_{finger}_"
            tags.update(
                (model.body(k).name, 3 * i + j)
                for k in range(model.nbody)
                if model.body(k).name.startswith(prefix)
            )
    return tuple(tags.get(model.body(k).name, -1) for k in model.geom_bodyid)


def _grips(scene, tags):
    """Opposition proxy: the thumb and at least one other digit carry load."""
    wrench = np.empty(6)
    loads = np.zeros(6)
    for i, c in enumerate(scene.data.contact):
        a, b = tags[c.geom1], tags[c.geom2]
        if b < a:
            a, b = b, a
        if (b == 6 and 0 <= a < 3) or (b == 7 and 3 <= a < 6):
            mj.mj_contactForce(scene.model, scene.data, i, wrench)
            loads[a] += max(wrench[0], 0.0)
    return loads[:3] > 0.05, loads[3:] > 0.1


class Monitor:
    """Keep one 50 Hz event clock per episode."""

    def __init__(self, scene):
        self._tags = _digit_ids(scene.model)
        self._apple = scene.initial_anchors["apple"][:3].copy()
        self._basket = scene.initial_anchors["basket"][:3].copy()
        self.stage = "basket"
        self.milestones = {}
        self.events = []
        self.hold = self.best_hold = 0
        self.success = self.fell = False
        self.foot_peak = self.table_peak = 0.0
        self._counts = {}
        self._first = {}
        self._digits = {
            f"{k}_{v}_ticks": 0
            for k in ("apple", "basket")
            for v in ("opposed", "three")
        }
        self._basket_lift = self._apple_lift = 0.0
        self._previous_height = 0.0
        self._nearest_approach = (float("inf"), 0)

    def _count(self, k, condition):
        self._counts[k] = self._counts.get(k, 0) + 1 if condition else 0
        return self._counts[k]

    def _mark(self, k, valid, t):
        if self._count(k, valid) == 5:
            self.milestones.setdefault(k, t + 1)

    def _grasp(self, k, digits):
        thumb, index, middle = digits
        opposed = bool(thumb and (index or middle))
        self._digits[f"{k}_opposed_ticks"] += int(opposed)
        self._digits[f"{k}_three_ticks"] += int(thumb and index and middle)
        return opposed

    def _fault(self, cause, reason):
        if any(e.stage == self.stage for e in self.events):
            return None
        ev = Event(int(cause), self.stage, reason)
        self.events.append(ev)
        return ev

    def step(self, scene, t, hands, foot_peak):
        """Consume one post-step state and the maximum over its four substeps."""
        t = int(t)
        c = scene.contacts()
        p = scene.body_ids[0]
        z = scene.data.xpos[p, 2]
        up = scene.data.xmat[p, 8]
        speed = np.linalg.norm(scene.data.qvel[scene.root_vadr : scene.root_vadr + 2])
        self.fell |= self._count("fall", z < 0.35 or up < cos(radians(75))) >= 10
        self.foot_peak = max(self.foot_peak, float(foot_peak))
        self.table_peak = max(self.table_peak, float(c["robot_table_N"]))
        b, a = scene.data.body("basket"), scene.data.body("apple")
        da = np.linalg.norm(a.xpos[:2] - self._apple[:2])
        bh, ah = b.xpos[2] - self._basket[2], a.xpos[2] - self._apple[2]
        self._basket_lift = max(self._basket_lift, float(bh))
        self._apple_lift = max(self._apple_lift, float(ah))
        rising = bh > self._previous_height + 0.0005
        self._previous_height = float(bh)
        tilted = b.xmat[8] < cos(radians(5))
        touched = c["basket_left"] > 0.05
        held = c["apple_right"] > 0.05
        left, right = _grips(scene, self._tags)
        grasp_b = self._grasp("basket", left)
        grasp_a = self._grasp("apple", right)
        placed = scene.basket_on_table(c)
        delivered = scene.apple_in_basket(c)
        self.hold = self.hold + 1 if placed and delivered else 0
        self.best_hold = max(self.hold, self.best_hold)
        self.success = self.best_hold >= 10 and not self.fell

        grounded = min(c["foot_ground_N"]) >= 20
        near = np.linalg.norm(scene.data.xpos[p, :2] - b.xpos[:2]) <= 0.60
        if touched:
            self._first.setdefault("touch", t)
        if hands[0] >= 0.5:
            self._first.setdefault("left", t)
        self._mark(
            "M1", grounded and near and speed < 0.20 and "touch" not in self._first, t
        )
        self._mark("M2", grasp_b and bh >= 0.12, t)
        self._mark("M3", placed, t)
        # An incidental brush of the left hand against the placed basket
        # affects the task predicate, but not the evidence of a right grip.
        self._mark("M4", "M3" in self.milestones and grasp_a and ah >= 0.03, t)
        if "M4" in self.milestones:
            self.stage = "delivery"
        elif "M3" in self.milestones:
            self.stage = "apple"
        elif "M2" in self.milestones:
            self.stage = "carry"

        if self.fell:
            return self._fault(t - 9, "fall")
        if foot_peak > 1.0:
            return self._fault(t, "interfoot")
        if self.success:
            return None

        if self.stage == "basket":
            start = self._first.get("touch", self._first.get("left", t))
            # Under load even a successful lift can rotate the basket by >5°.
            # At 60 ticks allow a bounded grace period for a lift in progress.
            if tilted and "left" not in self._first and not grasp_b:
                return self._fault(start, "basket_tipped")
            if t - start >= 60 and (t - start >= 90 or not (grasp_b or rising)):
                return self._fault(
                    start, "basket_tipped" if tilted else "no_basket_lift"
                )
        elif self.stage == "carry":
            if self._count("lost_basket", not touched and not placed) >= 15:
                return self._fault(t - 14, "basket_lost")
        elif self.stage == "apple":
            hand_distance = np.linalg.norm(scene.data.xpos[scene.body_ids[3]] - a.xpos)
            if hand_distance < self._nearest_approach[0]:
                self._nearest_approach = float(hand_distance), t
            if hands[1] >= 0.5:
                self._first.setdefault("right", t)
            if "right" not in self._first and t - self.milestones["M3"] >= 300:
                return self._fault(self._nearest_approach[1], "no_apple_close")
            start = self._first.get("right", t)
            if self._count("roll", da > 0.02 and not grasp_a and not held) >= 5:
                return self._fault(min(start, t - 4), "apple_rolled")
            if t - start >= 60:
                return self._fault(start, "no_apple_lift")
        else:
            if hands[1] < 0.5:
                self._first.setdefault("open", t)
            gap = self._count("lost_apple", not held)
            # A ricochet inside the basket can cross the nominal outline briefly.
            local = b.xmat.reshape(3, 3).T @ (a.xpos - b.xpos)
            outside = self._count(
                "outside", not held and not apple_center_inside_basket(local)
            )
            if gap >= 25 and outside >= 15:
                release = min(t - gap + 1, self._first.get("open", t))
                return self._fault(release, "missed_basket")
        # Stagnation may precede the external episode limit.
        if t - max(self.milestones.values(), default=0) >= 800:
            return self._fault(t, "timeout")
        return None

    def summary(self):
        """The task metric is success. The stronger contact diagnostic is reported as ok."""
        force = "M2" in self.milestones and "M4" in self.milestones
        return {
            "stage": self.stage,
            "milestones": self.milestones.copy(),
            "events": [asdict(e) for e in self.events],
            "success": self.success,
            "hold": self.hold,
            "best_hold": self.best_hold,
            "fell": self.fell,
            "foot_peak": self.foot_peak,
            "table_peak": self.table_peak,
            "basket_lift_m": self._basket_lift,
            "apple_lift_m": self._apple_lift,
            "force_closure": force,
            **self._digits,
            "ok": self.success and force and self.foot_peak <= 1.0,
        }
