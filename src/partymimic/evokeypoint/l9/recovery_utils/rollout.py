"""State forks for L-9 Module 3. All frame numbers are pre-action, zero based."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ...controller import Sparse5Controller
from ...gait_metrics import interfoot_force
from ..vla_eval import apply_chunk_handoff
from .ik import project_reference
from .monitor import Event, Monitor, ladder
from .stream import EXECUTE, HANDOVER, LOOKAHEAD, Queue, predict


@dataclass
class Fork:
    t: int
    state: np.ndarray
    tracker: tuple
    monitor: Monitor
    tail: Queue
    locked_q: np.ndarray | None


@dataclass
class Sample:
    pose: np.ndarray
    hands: np.ndarray
    actual: np.ndarray
    apple: np.ndarray
    basket: np.ndarray
    witness: np.ndarray | None
    place: dict | None = None


@dataclass
class Trace:
    monitor: Monitor
    rows: list[Sample] = field(default_factory=list)
    ring: deque = field(default_factory=lambda: deque(maxlen=26))
    saved: dict[int, Fork] = field(default_factory=dict)
    spans: list[dict] = field(default_factory=list)
    tail: Queue | None = None
    locked_q: np.ndarray | None = None
    before_grip: Fork | None = None
    handback: Fork | None = None
    release_t: int | None = None
    release_rejected: bool = False

    def event(self):
        # A warning during a lift may be superseded by a later stable milestone.
        event = next(
            (e for e in self.monitor.events[::-1] if e.stage == self.monitor.stage),
            self.monitor.timeout(len(self.rows) - 1),
        )
        contacts = getattr(self.monitor, "delivery_contacts", None)
        if (
            event.stage == "delivery"
            and contacts
            and contacts.event
            and contacts.event.t <= event.t
        ):
            return contacts.event
        # The fruit can enter the basket, then the wrist hooks the handle.
        # There is no "outside basket" event in that case, and by the time
        # we reach the episode limit the useful release forks have expired.
        if (
            self.release_t is not None
            and (not self.monitor.success or self.release_rejected)
            and event.stage == "delivery"
            and event.reason == "timeout"
        ):
            return Event(self.release_t, "delivery", "release_not_settled")
        return event

    def candidates(self):
        if self.spans and self.spans[-1].get("terminal"):
            return
        nodes = {**self.saved, **{x.t: x for x in self.ring}}
        floor = self.spans[-1]["handback_t"] if self.spans else 0
        nodes = {t: node for t, node in nodes.items() if t >= floor}
        event = self.event()
        visited = set()
        grip = self.before_grip
        if (
            event.reason != "basket_lost"
            or grip is None
            or grip.t < floor
            or grip.t >= self.monitor.milestones.get("M2", 0)
        ):
            grip = None
        early_slip = event.t - self.monitor.milestones.get("M2", 0) <= 60
        milestones = self.monitor.milestones.copy()
        # The official M3 may still be in free fall. Only a settled fork is
        # an apple repair anchor, including when rolling back from delivery.
        # Keep it separate from the periodic rungs, even on a 10-tick grid.
        original = milestones.pop("M3", None)
        stable = getattr(self.monitor, "stable_m3", None)
        if stable in nodes:
            milestones["M3"] = stable
        periodic = nodes.keys() - {original, stable}
        for tag, t, stage in ladder(event, periodic, milestones):
            # Losing the handle within the first lift window is often a
            # grasp fault. Try the pre-contact node before spending all
            # handbacks on M2 variants with the very same finger contacts.
            if grip and early_slip and tag in ("M2", "M1"):
                yield "pregrip", grip, "basket"
                grip = None
            if t in nodes:
                visited.add((t, stage))
                yield tag, nodes[t], stage
        # A milestone can be earlier than the end of the last committed B.
        # Keep that exact boundary available, including off-grid handbacks.
        if (
            self.handback
            and (floor, event.stage) not in visited
            and floor <= event.t - 25
        ):
            yield "handback", self.handback, event.stage
        # For a carry loss, M1 may be hundreds of ticks before finger closure.
        # Keep the true pre-contact state on that same student path.
        if grip and (grip.t, "basket") not in visited:
            yield "pregrip", grip, "basket"

    def arrays(self):
        return Queue(
            np.stack([x.pose for x in self.rows]),
            np.stack([x.hands for x in self.rows]),
        )


def seed_qpos(scene, witness):
    q = scene.data.qpos.copy()
    if witness is not None:
        q[scene.root_qadr : scene.root_qadr + 7] = witness[-1, :7]
        q[scene.q_indices] = witness[-1, 7:]
    return q


def project_queue(scene, queue, locked_q, count):
    """Project only newly committed frames, never a historical footprint."""
    lock = 0 if locked_q is None else len(locked_q)
    stop = count + LOOKAHEAD
    pose = queue.pose.copy()
    corrected, q, audit = project_reference(
        scene, pose[lock:stop], start_qpos=seed_qpos(scene, locked_q)
    )
    if not audit["ok"]:
        raise ValueError(f"Invalid IK witness {audit}")
    pose[lock:stop] = corrected
    return Queue(pose, queue.hands), q if not lock else np.concatenate((locked_q, q))


class Engine:
    """One live MuJoCo instance. Traces share their immutable executed prefixes."""

    def __init__(
        self, scene, onnx, *, seed, certify=True, period=EXECUTE, interior_blend=False
    ):
        if period not in (15, 25):
            raise ValueError("Use 15 or 25 control ticks per VLA query")
        self.period = period
        self.interior_blend = interior_blend
        self.scene = scene
        self.controller = Sparse5Controller(onnx, scene)
        if self.controller.future != LOOKAHEAD:
            raise ValueError("This stream requires Sparse5 with ten future frames")
        self.initial = scene.snapshot()
        self.certify = certify
        self.seed = seed
        self.wrench = np.empty(6)
        self.peak = 0.0

    def start(self):
        self.scene.restore(self.initial)
        self.controller.reset()
        return Trace(Monitor(self.scene))

    def fork(self, trace):
        return Fork(
            len(trace.rows),
            self.scene.snapshot(),
            self.controller.snapshot(),
            trace.monitor.clone(),
            trace.tail,
            trace.locked_q,
        )

    def restore(self, trace, node):
        self.scene.restore(node.state)
        self.controller.restore(node.tracker)
        return Trace(
            node.monitor.clone(),
            trace.rows[: node.t],
            spans=trace.spans.copy(),
            tail=node.tail,
            locked_q=node.locked_q,
        )

    def foot(self, scene, _):
        self.peak = max(self.peak, interfoot_force(scene, self.wrench))

    def execute(
        self, trace, queue, count, witness=None, *, capture=True, finish_observer=None
    ):
        """Consume a frozen packet with enough unexecuted future for the next query."""
        if trace.spans and trace.spans[-1].get("terminal"):
            raise ValueError("Cannot extend a terminal teacher trajectory")
        if len(queue.pose) < count + LOOKAHEAD or len(queue.hands) != len(queue.pose):
            raise ValueError("Missing Sparse5 lookahead")
        if self.certify and trace.tail is not None:
            for prior, new in (
                (trace.tail.pose, queue.pose),
                (trace.tail.hands, queue.hands),
                (trace.locked_q, witness),
            ):
                if prior is not None and (
                    new is None
                    or not np.array_equal(prior[:LOOKAHEAD], new[:LOOKAHEAD])
                ):
                    raise ValueError("Changed a committed Sparse5 prefix")
        if witness is not None:
            if len(witness) < count + LOOKAHEAD:
                raise ValueError("Short FK witness")
            witness.flags.writeable = False
        queue.seal()
        # A partial repair can place the basket before the student resumes.
        # In that case save the first eligible stable fork on this new suffix.
        m3_floor = (
            trace.spans[-1].get(
                "independent_t", trace.spans[-1]["handback_t"] + LOOKAHEAD + HANDOVER
            )
            + 1
            if trace.spans
            else 0
        )

        def observe(scene, step):
            self.foot(scene, step)
            if finish_observer is not None:
                finish_observer(scene, step)
            if trace.monitor.stage == "delivery":
                trace.monitor.delivery_contacts.observe(
                    scene, step, t, queue.hands[i, 1]
                )

        for i in range(count):
            t = len(trace.rows)
            self.peak = 0.0
            act = self.controller.act(queue.pose[i : i + LOOKAHEAD + 1])
            self.scene.step(act, queue.hands[i], substep_observer=observe)
            event = trace.monitor.step(
                self.scene, t, queue.hands[i], self.peak, m3_floor=m3_floor
            )
            place = None
            if finish_observer is not None or (
                trace.spans and trace.spans[-1].get("stage_id") == "delivery"
            ):
                from .delivery import placement_state

                place = placement_state(self.scene)
            trace.rows.append(
                Sample(
                    queue.pose[i],
                    queue.hands[i],
                    self.scene.keypoints(),
                    self.scene.data.body("apple").xpos.copy(),
                    self.scene.data.body("basket").xpos.copy(),
                    None if witness is None else witness[i],
                    place,
                )
            )
            trace.tail = queue.tail(i + 1)
            trace.locked_q = (
                None if witness is None else witness[i + 1 : i + 1 + LOOKAHEAD]
            )
            if capture:
                if trace.before_grip is None and queue.hands[i, 0] >= 0.5 and t >= 25:
                    trace.before_grip = min(
                        trace.ring, key=lambda s: abs(t - 35 - s.t), default=None
                    )
                milestone = (
                    t + 1 in trace.monitor.milestones.values()
                    or t + 1 == trace.monitor.stable_m3
                    or t + 1 == trace.monitor.miss.confirmed
                    or (t + 1 == m3_floor and trace.monitor.stage == "delivery")
                )
                if (t + 1) % 10 == 0 or milestone:
                    node = self.fork(trace)
                    if milestone:
                        trace.saved[t + 1] = node
                    else:
                        trace.ring.append(node)
                if (
                    trace.release_t is None
                    and trace.monitor.stage == "delivery"
                    and queue.hands[i, 1] < 0.5
                ):
                    trace.release_t = t
                    if event is None:
                        event = Event(t, "delivery", "release_not_settled")
                risk = trace.monitor.delivery_contacts.event
                if risk and risk.t == t:
                    event = risk
                if event is not None:
                    # Pin just the two periodic nodes needed after delayed detection.
                    for name, tick, _ in ladder(event, [s.t for s in trace.ring], {}):
                        trace.saved[tick] = next(s for s in trace.ring if s.t == tick)
            if trace.monitor.fell or (
                finish_observer is None and trace.monitor.hold >= 30
            ):
                break

    def student(
        self,
        trace,
        client,
        renderer,
        limit,
        *,
        record=None,
        handback=False,
        handback_audit=None,
    ):
        """Continue from a live node. C never consumes predictions from a failed fork."""
        if trace.spans and trace.spans[-1].get("terminal"):
            raise ValueError("Cannot request VLA actions after terminal delivery")
        start = len(trace.rows)
        while (
            len(trace.rows) < limit
            and trace.monitor.hold < 30
            and not trace.monitor.fell
        ):
            t = len(trace.rows)
            queue, labels = predict(
                self.scene,
                renderer,
                client,
                self.seed + t // self.period,
                trace.tail,
                handback=handback and t == start,
                pose_blend=trace.spans[-1].get("pose_blend")
                if handback and t == start and trace.spans
                else None,
                interior_blend=self.interior_blend,
                audit=handback_audit if handback and t == start else None,
            )
            count = min(self.period, limit - t)
            witness = None
            if self.certify:
                queue, witness = project_queue(self.scene, queue, trace.locked_q, count)
            if record is not None:
                record.append(labels)
            self.execute(trace, queue, count, witness)
        return trace

    def archived(self, labels, *, native, steps, expected=None):
        """Reconstruct original deployed windows for diagnostics or a locked stream.

        A native prefix is never declared P0-valid on the strength of this pass.
        The final single-sequence replay is independent of this decoder.
        """
        trace = self.start()
        prev = None
        for j, y in enumerate(labels):
            t = len(trace.rows)
            if t >= steps:
                break
            pose, hands, _ = apply_chunk_handoff(
                y,
                np.r_[np.zeros(3), self.scene.data.xquat[self.scene.body_ids[0]]],
                None if prev is None else prev.pose,
                None if prev is None else prev.hands,
                execute=self.period,
                blend=4 if native else 0,
                ankle_z_min=0.032,
            )
            queue = Queue(pose, hands)
            if not native and trace.tail is not None:
                queue = trace.tail.splice(
                    queue, blend=4, interior_blend=self.interior_blend
                )
            count = min(self.period, steps - t)
            witness = None
            if not native and self.certify:
                queue, witness = project_queue(self.scene, queue, trace.locked_q, count)
            self.execute(trace, queue, count, witness)
            prev = queue
            if trace.monitor.fell or trace.monitor.hold >= 30:
                break
        if expected is not None:
            poses = np.stack([x.actual for x in trace.rows])
            np.testing.assert_allclose(poses, expected, atol=1e-8, rtol=0)
        return trace
