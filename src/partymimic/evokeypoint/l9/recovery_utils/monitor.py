"""Physical event clock and rewind selection for L-9 state forks.

A snapshot at t represents the state *before* executing command t. Events
refer to the causal control tick, even when the evidence arrives later. This
module neither drives the plant nor mutates the reference sequence.
"""

from dataclasses import asdict, dataclass, replace
from math import cos, radians

import mujoco as mj
import numpy as np

from ..scene import apple_center_inside_basket
from .delivery_contacts import DeliveryContacts
from .miss import EmptyGrasp


@dataclass(frozen=True)
class Event:
    t: int
    stage: str
    reason: str


# (Milestone, phase to redo). An earlier phase may be the cause of a later fault.
_ANCHORS = {
    "basket": (("M1", "basket"),),
    "carry": (("M2", "carry"), ("M1", "basket")),
    "apple": (("M3", "apple"), ("M2", "carry")),
    "delivery": (("M4", "delivery"), ("M3", "apple")),
}


def ladder(event, ring_times, milestones):
    """Return (rung, snapshot tick, repair phase) in priority order."""
    candidates = []
    times = sorted(t for t in ring_times if t <= event.t - 25)
    if times:
        near = min(times, key=lambda t: (abs(t - (event.t - 35)), -t))
        candidates.append(("near", near, event.stage))
        earlier = [t for t in times if t <= event.t - 80 and t < near]
        if earlier:
            candidates.append(("mid", earlier[-1], event.stage))
    for key, phase in _ANCHORS[event.stage]:
        t0 = milestones.get(key)
        if (
            t0 is not None
            and t0 <= event.t
            and (t0, phase) not in [c[1:] for c in candidates]
        ):
            candidates.append((key, t0, phase))
    return candidates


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


def _settled(scene, contacts, hands):
    """A grasp-recovery fork needs supported objects, not a ballistic pass.

    MuJoCo free-joint velocities are linear then angular. At 50 Hz the
    thresholds correspond to 1 mm of travel and 0.01 rad per control tick.
    """
    if (
        contacts.get("basket_table", 0.0) <= 0.05
        or max(hands) >= 0.5
        or max(contacts.get("apple_left", 0.0), contacts["apple_right"]) > 0.05
    ):
        return False
    basket = scene.data.joint("basket_free").qvel
    apple = scene.data.joint("apple_free").qvel
    return (
        np.linalg.norm(basket[:3]) <= 0.05
        and np.linalg.norm(basket[3:]) <= 0.5
        and np.linalg.norm(apple[:3]) <= 0.05
    )


class Monitor:
    """Copyable 50 Hz rollout state. Keep one instance per live branch."""

    def __init__(self, scene):
        self._tags = _digit_ids(scene.model)
        self.delivery_contacts = DeliveryContacts()
        self.miss = EmptyGrasp()
        self._apple = scene.initial_anchors["apple"][:3].copy()
        self._basket = scene.initial_anchors["basket"][:3].copy()
        self.stage = "basket"
        self.milestones = {}
        # Recovery-only anchor. Never substitute it in official milestones,
        # which also drive event timing, task acceptance and cached summaries.
        self.stable_m3: int | None = None
        self.events = []
        self.detected = {}
        self.event = None
        self.hold = self.best_hold = 0
        self.success = self.fell = False
        self.foot_peak = self.table_peak = 0.0
        self._counts = {}
        self._first = {}
        self._gates = {stage: "unobserved" for stage in _ANCHORS}
        self._digits = {
            f"{k}_{v}_ticks": 0
            for k in ("apple", "basket")
            for v in ("opposed", "three")
        }
        self._basket_lift = self._apple_lift = 0.0
        self._previous_height = 0.0
        self._nearest_approach = (float("inf"), 0)

    def clone(self):
        """Fork mutable predicates only. Geometry tags and immutable events are shared."""
        other = object.__new__(type(self))
        other.__dict__ = self.__dict__.copy()
        other.milestones = self.milestones.copy()
        other.delivery_contacts = self.delivery_contacts.clone()
        other.miss = replace(self.miss)
        other.events = self.events.copy()
        other.detected = self.detected.copy()
        other._counts = self._counts.copy()
        other._first = self._first.copy()
        other._gates = self._gates.copy()
        other._digits = self._digits.copy()
        return other

    def gates(self):
        """Read-only in effect. Empty string means physically eligible."""
        return self._gates.copy()

    def _rollback_gates(
        self,
        *,
        unbalanced,
        tipped,
        apple_moved,
        placed,
        holds_basket,
        holds_apple,
        touches_apple,
    ):
        """Reject damaged prefixes and require active opposition at load-bearing forks."""
        if unbalanced:
            return dict.fromkeys(_ANCHORS, "unbalanced")
        if self.foot_peak > 1.0:
            return dict.fromkeys(_ANCHORS, "prior_foot_collision")

        reasons = dict.fromkeys(_ANCHORS, "")
        if "touch" in self._first:
            reasons["basket"] = "basket_already_touched"
        elif tipped or apple_moved:
            reasons["basket"] = "object_moved"

        if not holds_basket or "M2" not in self.milestones:
            reasons["carry"] = "no_basket_opposition"
        elif apple_moved:
            reasons["carry"] = "apple_displaced"

        if not placed or "M3" not in self.milestones:
            reasons["delivery"] = reasons["apple"] = "basket_not_placed"
        else:
            if apple_moved or touches_apple:
                reasons["apple"] = "apple_displaced"
            if not holds_apple or "M4" not in self.milestones:
                reasons["delivery"] = "no_apple_opposition"
        return reasons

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
        self.detected[ev.stage] = self._tick
        if self.event is None:
            self.event = ev
        return ev

    def timeout(self, t):
        """The caller can also flag a shorter, externally imposed horizon."""
        return Event(int(t), self.stage, "timeout")

    def step(self, scene, t, hands, foot_peak, *, m3_floor=0):
        """Consume one post-step state and the maximum over its four substeps."""
        t = int(t)
        self._tick = t
        c = scene.contacts()
        p = scene.body_ids[0]
        z = scene.data.xpos[p, 2]
        up = scene.data.xmat[p, 8]
        speed = np.linalg.norm(scene.data.qvel[scene.root_vadr : scene.root_vadr + 2])
        self.fell |= self._count("fall", z < 0.35 or up < cos(radians(75))) >= 10
        self.foot_peak = max(self.foot_peak, float(foot_peak))
        self.table_peak = max(self.table_peak, float(c["robot_table_N"]))
        b, a = scene.data.body("basket"), scene.data.body("apple")
        db = np.linalg.norm(b.xpos[:2] - self._basket[:2])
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

        unbalanced = (
            self.fell
            or z < 0.35
            or up < cos(radians(55))
            or sum(c["foot_ground_N"]) < 20
        )
        apple_moved = da > 0.02 or abs(ah) > 0.02
        self._gates = self._rollback_gates(
            unbalanced=unbalanced,
            tipped=tilted or db > 0.02,
            apple_moved=apple_moved,
            placed=placed,
            holds_basket=grasp_b,
            holds_apple=grasp_a,
            touches_apple=held,
        )
        # Count from the first placed tick so a genuinely settled M3 can
        # serve immediately. A later disturbance must close the near/mid
        # gate again without invalidating an already saved earlier fork.
        settled = (
            self._count(
                "settled_placement",
                placed
                and not tilted
                and not unbalanced
                and not apple_moved
                and _settled(scene, c, hands),
            )
            >= 5
        )
        if not settled and not self._gates["apple"]:
            self._gates["apple"] = "basket_unsettled"
        if self.stable_m3 is not None and self.stable_m3 < m3_floor:
            self.stable_m3 = None
        if (
            self.stable_m3 is None
            and self.stage == "apple"
            and t + 1 >= m3_floor
            and not self._gates["apple"]
        ):
            self.stable_m3 = t + 1

        if self.stage == "apple" and "apple_table" in c:
            self.miss.step(
                scene,
                t,
                c,
                hands,
                supported=(
                    grounded
                    and not tilted
                    and not unbalanced
                    and placed
                    and self.foot_peak <= 1
                    and c["robot_table_N"] <= 1
                ),
                opposed=grasp_a,
                lift=ah,
            )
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
        """Monitor-only quality checks. The caller must verify FK and 1D replay."""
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
