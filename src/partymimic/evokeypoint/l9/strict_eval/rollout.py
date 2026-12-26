"""Student-only subset of the Module 3 stream from a34e130.

Keep the same measured yaw, virtual command XY anchor, FK seed, monitor and
query clock. Only the unconsumed queue is needed between predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...controller import Sparse5Controller
from ...gait_metrics import interfoot_force
from .monitor import Monitor
from .projection import project_reference
from .rtc_eval import ActionAudit
from .rtc_stream import rtc_policy_steps
from .stream import DEFAULT_L9_INSTRUCTION, EXECUTE, LOOKAHEAD, Queue, predict


@dataclass
class Trace:
    monitor: Monitor
    ticks: int = 0
    tail: Queue | None = None
    locked_q: np.ndarray | None = None


def project_queue(scene, trace, queue, count):
    """Witness the new rows only, seeded from the last committed FK state."""
    stop = count + LOOKAHEAD
    if min(len(queue.pose), len(queue.hands)) < stop:
        raise ValueError("Missing Sparse5 lookahead")
    lock = 0
    seed = scene.data.qpos.copy()
    if trace.tail is not None:
        lock = LOOKAHEAD
        if trace.locked_q is None or len(trace.locked_q) != lock:
            raise ValueError("Missing committed FK state")
        for old, new in (
            (trace.tail.pose, queue.pose),
            (trace.tail.hands, queue.hands),
        ):
            if not np.array_equal(old[:lock], new[:lock]):
                raise ValueError("Changed a committed Sparse5 prefix")
        seed[scene.root_qadr : scene.root_qadr + 7] = trace.locked_q[-1, :7]
        seed[scene.q_indices] = trace.locked_q[-1, 7:]

    pose = queue.pose.copy()
    corrected, q, audit = project_reference(scene, pose[lock:stop], start_qpos=seed)
    if not audit["ok"]:
        raise ValueError(f"Invalid IK witness {audit}")
    pose[lock:stop] = corrected
    witness = q if not lock else np.concatenate((trace.locked_q, q))
    pose.flags.writeable = queue.hands.flags.writeable = witness.flags.writeable = False
    return Queue(pose, queue.hands), witness


class Engine:
    """50 Hz MuJoCo rollout, executing 25 out of every 50 predicted frames."""

    def __init__(self, scene, onnx, *, seed):
        self.scene = scene
        self.controller = Sparse5Controller(onnx, scene)
        if self.controller.future != LOOKAHEAD:
            raise ValueError("This stream requires Sparse5 with ten future frames")
        self.initial = scene.snapshot()
        self.seed = seed
        self.wrench = np.empty(6)
        self.peak = 0.0

    def start(self):
        self.scene.restore(self.initial)
        self.controller.reset()
        return Trace(Monitor(self.scene))

    def foot(self, scene, _):
        self.peak = max(self.peak, interfoot_force(scene, self.wrench))

    def _advance(self, trace, window, hands):
        self.peak = 0.0
        act = self.controller.act(window)
        self.scene.step(act, hands, substep_observer=self.foot)
        trace.monitor.step(self.scene, trace.ticks, hands, self.peak)
        trace.ticks += 1

    def student_rtc(self, trace, client, renderer, limit, cfg, audit_log):
        """Use the same controller, physical stepping and termination as strict25."""
        if trace.ticks or trace.tail is not None:
            raise ValueError("RTC starts with an empty queue")
        steps = rtc_policy_steps(
            self.scene, renderer, client, instruction=DEFAULT_L9_INSTRUCTION,
            seed0=self.seed, max_steps=limit, cfg=cfg, audit_log=audit_log,
        )
        if isinstance(client, ActionAudit):
            steps = client.track_executed(steps, audit_log)
        for window, hands in steps:
            self._advance(trace, window, hands)
            if trace.monitor.fell or trace.monitor.hold >= 30:
                break
        return trace

    def student(self, trace, client, renderer, limit):
        monitor = trace.monitor
        while trace.ticks < limit and monitor.hold < 30 and not monitor.fell:
            queue = predict(
                self.scene,
                renderer,
                client,
                self.seed + trace.ticks // EXECUTE,
                trace.tail,
            )
            count = min(EXECUTE, limit - trace.ticks)
            queue, witness = project_queue(self.scene, trace, queue, count)
            for i in range(count):
                self._advance(trace, queue.pose[i : i + LOOKAHEAD + 1], queue.hands[i])
                if monitor.fell or monitor.hold >= 30:
                    break
            trace.tail = queue.tail(i + 1)
            trace.locked_q = witness[i + 1 : i + 1 + LOOKAHEAD]
        return trace
