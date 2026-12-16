"""Selective, reversible L-9 local interventions. No training or collector mutations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .recovery_utils.plan import changes, plan
from .recovery_utils.rollout import project_queue
from .recovery_utils.stream import HANDOVER, LOOKAHEAD
from .recovery_utils.verify import save_failure, verify, write_json


def handback_result(trace, stage, handback_t):
    """Only an intact improvement can be used as a new search prefix."""
    m = trace.monitor
    if m.fell or m.foot_peak > 1.0:
        return "rollback"
    if m.success:
        return "solved"
    order = ("basket", "carry", "apple", "delivery")
    advanced = order.index(m.stage) > order.index(stage)
    if advanced and trace.event().t >= handback_t + 25:
        return "partial"
    return "rollback"


def proposals(engine, trace, skill, node, stage):
    engine.restore(trace, node)
    if stage == "carry" and trace.event().reason == "timeout":
        # A slower lift cannot fix navigation stalled with an intact grip.
        yield None, {"reason": "no_local_transport_target"}
        return
    missing_close = stage == "apple" and not any(x.hands[1] >= 0.5 for x in trace.rows)
    if stage == "apple" and (
        node.t == node.monitor.milestones.get("M3") or missing_close
    ):
        from .recovery_utils.reach import reach
        from .recovery_utils.restep import restep

        # With no close event there is no student contact to correct. Try
        # reaching from the current stance before borrowing the skill's lean.
        if missing_close and engine.certify:
            yield from reach(engine, trace, node, skill, upper_only=True)
        yield from reach(engine, trace, node, skill)
        # Only consider moving the support after exhausting the planted
        # solutions. An M3 fork still has the original apple and a free hand.
        if node.t == node.monitor.milestones.get("M3") and engine.certify:
            yield from restep(engine, trace, node, skill)
        return
    edits = list(changes(engine.scene, skill, trace.rows, stage, node.t))
    if not edits:
        yield None, {"reason": "no_local_contact_target"}
    upper_first = stage == "apple" and engine.certify
    for upper_only in (True, False) if upper_first else (False,):
        for edit in edits:
            engine.restore(trace, node)
            yield plan(engine, trace, node, stage, edit, upper_only=upper_only)


def local_ready(trace, stage):
    m = trace.monitor
    if m.fell or m.foot_peak > 1.0 or m.hold >= 10:
        return False
    if stage == "basket":
        return "M2" in m.milestones and not m.gates()["carry"]
    if stage == "apple":
        return "M4" in m.milestones and not m.gates()["delivery"]
    # Delivery is deliberately handed back with the object still in hand.
    return not m.gates()[stage]


class Recovery:
    def __init__(
        self,
        engine,
        policy,
        renderer,
        skill,
        case,
        root,
        onnx,
        directory,
        *,
        budget=5,
        max_repairs=2,
        max_steps=1600,
    ):
        self.engine, self.policy, self.renderer = engine, policy, renderer
        self.skill, self.case, self.root, self.onnx = skill, case, root, onnx
        self.path = Path(directory)
        self.budget, self.max_repairs, self.max_steps = budget, max_repairs, max_steps
        self.attempts = []
        self.calls = 0
        self.best = None

    def log(self, **data):
        self.attempts.append(data)
        write_json(self.path / "attempts.json", self.attempts)
        if "status" in data:
            print(
                self.case["case"],
                data["stage"],
                data["rung"],
                data["takeover_t"],
                data.get("handback_t"),
                data["status"],
                data.get("p0_passed"),
                flush=True,
            )

    def search(self, trace):
        """Depth-first by rung, never backtrack across a committed student segment."""
        if len(trace.spans) >= self.max_repairs or self.calls >= self.budget:
            return None
        e = self.engine
        depth = len(trace.spans)
        for tag, node, stage in trace.candidates():
            if trace.spans and (
                node.t - trace.spans[-1]["handback_t"] < LOOKAHEAD + HANDOVER + 1
            ):
                # Never count an interrupted handback with no independent
                # student control before the next intervention.
                continue
            base = {
                "rung": tag,
                "takeover_t": node.t,
                "stage": stage,
                "depth": depth,
                "event": asdict(trace.event()),
            }
            reason = node.monitor.gates()[stage]
            if reason:
                self.log(**base, reason=reason, gate=1)
                continue
            for variant, (trial, audit) in enumerate(
                proposals(e, trace, self.skill, node, stage)
            ):
                if self.calls >= self.budget:
                    return None
                flags = dict(**base, variant=variant, plan=audit)
                if trial is None:
                    self.log(**flags, gate=2, reason=audit["reason"])
                    continue
                step_ticks = audit.get("restep_ticks", 0)
                if not (
                    0 <= step_ticks <= 150 and 50 <= trial.ticks - step_ticks <= 150
                ):
                    self.log(**flags, gate=2, reason="outside_local_horizon")
                    continue
                candidate = e.restore(trace, node)
                e.execute(candidate, trial.queue, trial.ticks, trial.witness)
                if not local_ready(candidate, stage):
                    self.log(
                        **flags,
                        gate=3,
                        reason="local_predicate",
                        local=candidate.monitor.summary(),
                        predicates=candidate.monitor.gates(),
                    )
                    continue
                hb = e.fork(candidate)
                # Retry from the exact post-IK node. The short extension
                # consumes the remaining planned motion, never a failed C.
                for extra in (0, 18):
                    if self.calls >= self.budget:
                        return None
                    branch = e.restore(candidate, hb)
                    if extra:
                        if len(branch.rows) + extra - node.t - step_ticks > 150:
                            break
                        q, w = hb.tail, None
                        # Do not let the teacher execute a delivery by extending
                        # past the opening or committing it in Sparse5's queue.
                        if stage == "delivery" and np.any(
                            q.hands[: extra + LOOKAHEAD, 1] < 0.5
                        ):
                            break
                        if e.certify:
                            q, w = project_queue(e.scene, q, hb.locked_q, extra)
                        e.execute(branch, q, extra, w)
                        if not local_ready(branch, stage):
                            self.log(
                                **flags,
                                gate=3,
                                extension=extra,
                                reason="extension_lost_predicate",
                                local=branch.monitor.summary(),
                                predicates=branch.monitor.gates(),
                            )
                            break
                    if stage == "delivery" and np.any(
                        branch.tail.hands[:LOOKAHEAD, 1] < 0.5
                    ):
                        self.log(**flags, gate=3, reason="opening_already_committed")
                        break
                    handback = len(branch.rows)
                    if handback + LOOKAHEAD + HANDOVER >= self.max_steps:
                        break
                    span = {
                        "stage_id": stage,
                        "takeover_t": node.t,
                        "handback_t": handback,
                        "rung": tag,
                        "variant": variant,
                        "extension": extra,
                        "method": audit.get("method", stage),
                        "independent_t": handback + LOOKAHEAD + HANDOVER,
                    }
                    if step_ticks:
                        span["step_end_t"] = node.t + step_ticks
                    branch.spans.append(span)
                    branch.handback = e.fork(branch) if extra else hb
                    local = branch.monitor.summary()
                    self.calls += 1
                    # Keep a short timeout for a stalled continuation. Longer
                    # failed continuations must not swallow the search budget.
                    limit = min(
                        self.max_steps,
                        handback
                        + {"delivery": 185, "apple": 360, "carry": 950, "basket": 1150}[
                            stage
                        ],
                    )
                    query = {}
                    e.student(
                        branch,
                        self.policy,
                        self.renderer,
                        limit,
                        handback=True,
                        handback_audit=query,
                    )
                    if not query:
                        raise RuntimeError("Missing fresh VLA query at handback")
                    span["handback_query"] = query
                    status = handback_result(branch, stage, handback)
                    if len(branch.rows) <= span["independent_t"]:
                        status = "rollback"
                    detail = dict(
                        **flags,
                        handback_t=handback,
                        extension=extra,
                        status=status,
                        local=local,
                        student=branch.monitor.summary(),
                        student_ticks=len(branch.rows) - handback,
                        handback_query=query,
                    )
                    if status == "solved":
                        checks, pack = verify(
                            branch, self.case, self.skill, self.root, self.onnx
                        )
                        self.log(**detail, **checks)
                        if checks["p0_passed"] or not e.certify:
                            save_failure(
                                self.path / "D_f" / f"fork_{depth}", trace, node, stage
                            )
                            self.best = (branch, checks, pack)
                            return branch
                        continue
                    self.log(**detail)
                    if status == "partial":
                        result = self.search(branch)
                        if result is not None:
                            save_failure(
                                self.path / "D_f" / f"fork_{depth}", trace, node, stage
                            )
                            return result
                        # The student stalled after the next milestone. A
                        # slightly later handback may provide a better start.
                        continue
        return None
