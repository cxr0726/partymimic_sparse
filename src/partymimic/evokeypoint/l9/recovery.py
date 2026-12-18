"""Selective, reversible L-9 local interventions. No training or collector mutations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .recovery_utils.delivery import check_release, delivery, ready_to_place
from .recovery_utils.plan import changes, plan
from .recovery_utils.rollout import project_queue
from .recovery_utils.stream import HANDOVER, LOOKAHEAD
from .recovery_utils.verify import save_failure, verify, write_json


def recovery_rungs(trace):
    """Map saved forks to at most four executable rungs, never cross a handback.

    M1 can be several hundred ticks before the left grasp. When the repair
    horizon cannot contain both, keep the unmodified M1-to-pregrip prefix
    and test its pre-contact fork in the M1 slot. Do not spend an extra rung.
    """
    if trace.spans and trace.spans[-1].get("terminal"):
        return []
    lower = (
        trace.spans[-1].get(
            "independent_t", trace.spans[-1]["handback_t"] + LOOKAHEAD + HANDOVER
        )
        + 1
        if trace.spans
        else 0
    )
    options = {
        tag: (node, phase)
        for tag, node, phase in trace.candidates()
        if node.t >= lower and tag != "handback"
    }
    # The last repair may have handed back just before a collision. Keep
    # at least one independent tick, the committed horizon, the cross-fade
    # and one braking tick. The entire candidate must pass contact replay.
    if (
        trace.spans
        and trace.event().stage == "delivery"
        and lower in trace.saved
        and trace.event().t - lower >= LOOKAHEAD + HANDOVER + 1
        and "M4" in trace.saved[lower].monitor.milestones
        and not any(stage == "delivery" for _, stage in options.values())
    ):
        options["after_handover"] = (trace.saved[lower], "delivery")
    grip = trace.before_grip
    if "M1" in options and grip is not None and grip.t >= lower:
        m1, _ = options["M1"]
        if grip.t > m1.t and not grip.monitor.gates()["basket"]:
            close = next(
                (
                    t
                    for t in range(grip.t, len(trace.rows))
                    if trace.rows[t].hands[0] >= 0.5
                ),
                None,
            )
            if close is not None and close - m1.t > 86:
                options.pop("M1")
                options["pregrip"] = (grip, "basket")
    if "M1" in options:
        options.pop("pregrip", None)
    selected = []
    seen = set()
    for tag in ("near", "mid", "after_handover", "M4", "M3", "M2", "M1", "pregrip"):
        if tag not in options:
            continue
        node, stage = options[tag]
        if (node.t, stage) in seen:
            continue
        seen.add((node.t, stage))
        selected.append((tag, node, stage))
    # The four causal rollback rungs are unchanged. A failed grasp can also
    # be retried *after* the miss without deleting the failed observation.
    miss = getattr(getattr(trace, "monitor", None), "miss", None)
    if miss and trace.monitor.stage == "apple" and miss.confirmed in trace.saved:
        node = trace.saved[miss.confirmed]
        if (
            node.t >= lower
            and node.locked_q is not None
            and node.monitor.gates()["apple"] in ("basket_unsettled", "")
        ):
            selected.insert(0, ("post_miss", node, "apple"))
    return selected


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
    if stage == "apple" and node.t == node.monitor.miss.confirmed:
        from .recovery_utils.reach import reach

        for upper in (True, False):
            yield from reach(engine, trace, node, skill, retry=True, upper_only=upper)
        return
    if stage == "carry" and trace.event().reason == "timeout":
        # A slower lift cannot fix navigation stalled with an intact grip.
        yield None, {"reason": "no_local_transport_target"}
        return
    if stage == "delivery" and engine.certify:
        yield from delivery(engine, trace, node)
        return
    missing_close = stage == "apple" and not any(
        x.hands[1] >= 0.5 for x in trace.rows[node.t :]
    )
    if stage == "apple" and (node.t == node.monitor.stable_m3 or missing_close):
        from .recovery_utils.reach import reach
        from .recovery_utils.restep import restep

        # With no close event there is no student contact to correct. Try
        # reaching from the current stance before borrowing the skill's lean.
        if missing_close and engine.certify:
            yield from reach(engine, trace, node, skill, upper_only=True)
        yield from reach(engine, trace, node, skill)
        # Only consider moving the support after exhausting the planted
        # solutions. An M3 fork still has the original apple and a free hand.
        if node.t == node.monitor.stable_m3 and engine.certify:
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
    # Release is permitted only from a supported, opposed grasp.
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
        delivery_mode="teacher",
    ):
        self.engine, self.policy, self.renderer = engine, policy, renderer
        self.skill, self.case, self.root, self.onnx = skill, case, root, onnx
        self.path = Path(directory)
        self.budget, self.max_repairs, self.max_steps = budget, max_repairs, max_steps
        self.attempts = []
        if delivery_mode not in ("teacher", "handback"):
            raise ValueError("Unknown delivery mode")
        self.terminal_delivery = delivery_mode == "teacher" and engine.certify
        self.terminal_trials = 0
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

    def _finish_delivery(self, trace):
        """Try only forks with a supported fruit. Never request another VLA chunk."""
        from .recovery_utils.terminal import FINISH_TICKS, Safety, finish, finish_plan

        engine = self.engine
        depth = len(trace.spans)
        for tag, node, stage in recovery_rungs(trace):
            if stage != "delivery":
                continue
            base = {
                "stage": stage,
                "depth": depth,
                "event": asdict(trace.event()),
                "rung": tag,
                "takeover_t": node.t,
                "terminal": True,
            }
            if reason := node.monitor.gates()[stage]:
                self.log(**base, gate=1, reason=reason)
                continue
            for variant, (trial, audit) in enumerate(delivery(engine, trace, node)):
                flags = dict(**base, variant=variant, plan=audit)
                if trial is None:
                    self.log(**flags, gate=2, reason=audit["reason"])
                    continue
                if node.t + trial.ticks + FINISH_TICKS + LOOKAHEAD > self.max_steps:
                    self.log(**flags, gate=2, reason="no_terminal_horizon")
                    continue
                candidate = engine.restore(trace, node)
                approach = Safety()
                engine.execute(
                    candidate,
                    trial.queue,
                    trial.ticks,
                    trial.witness,
                    capture=False,
                    finish_observer=approach.observe,
                )
                flags["approach"] = approach.summary(require_upright=False)
                if candidate.monitor.delivery_contacts.event:
                    self.log(
                        **flags,
                        gate=3,
                        reason="delivery_contact",
                        contacts=candidate.monitor.delivery_contacts.summary(),
                    )
                    continue
                if approach.basket > 0.05 or approach.table > 1:
                    self.log(**flags, gate=3, reason="approach_collision")
                    continue
                if not local_ready(candidate, stage):
                    self.log(
                        **flags,
                        gate=3,
                        reason="local_predicate",
                        predicates=candidate.monitor.gates(),
                    )
                    continue
                placement = ready_to_place(engine.scene, candidate)
                flags["placement"] = placement
                if not placement["ok"]:
                    self.log(**flags, gate=3, reason="not_over_opening")
                    continue
                held = engine.fork(candidate)
                table_risk = False
                for path in (
                    {},
                    {"setback": 0.025},
                    {"early_left": False},
                    {"outward": 0.155, "back": 0.055, "lift": 0.0},
                    {"outward": 0.075, "back": 0.085, "lift": -0.04},
                ):
                    if "setback" in path and not table_risk:
                        continue
                    engine.restore(candidate, held)
                    motion, info = finish_plan(engine.scene, held, **path)
                    options = dict(**flags, motion=info)
                    if motion is None:
                        self.log(**options, gate=2, reason=info["reason"])
                        continue
                    self.terminal_trials += 1
                    branch, outcome = finish(engine, candidate, held, motion)
                    if not outcome["ok"]:
                        self.log(
                            **options,
                            gate=3,
                            reason="terminal_predicate",
                            finish=outcome,
                        )
                        # Changing the withdrawal cannot fix an earlier missed release.
                        if not outcome["release"]["ok"]:
                            break
                        table_risk = outcome["safety"]["peak_table_N"] > 1
                        continue
                    span = dict(
                        stage_id=stage,
                        terminal=True,
                        takeover_t=node.t,
                        handback_t=None,
                        rung=tag,
                        variant=variant,
                        method=audit["method"],
                        placement=placement,
                        withdraw_delta_m=info["withdraw_delta_m"],
                        setback_m=info["setback_m"],
                        **outcome,
                    )
                    branch.spans.append(span)
                    checks, pack = verify(
                        branch, self.case, self.skill, self.root, self.onnx
                    )
                    self.log(
                        **options,
                        finish=outcome,
                        status="terminal" if checks["p0_passed"] else "rollback",
                        **checks,
                    )
                    if checks["p0_passed"]:
                        save_failure(
                            self.path / "D_f" / f"fork_{depth}", trace, node, stage
                        )
                        self.best = (branch, checks, pack)
                        return branch
        return None

    def search(self, trace, *, branch_limit=None):
        """Depth-first by rung, never backtrack across a committed student segment."""
        ceiling = (
            self.budget if branch_limit is None else min(self.budget, branch_limit)
        )
        if len(trace.spans) >= self.max_repairs:
            return None
        if self.terminal_delivery and trace.monitor.stage == "delivery":
            return self._finish_delivery(trace)
        if self.calls >= ceiling:
            return None
        e = self.engine
        depth = len(trace.spans)
        rungs = recovery_rungs(trace)
        for index, (tag, node, stage) in enumerate(rungs):
            # Reserve one call for each still-eligible earlier fork. A
            # single locally plausible but unsuccessful edit must not
            # consume the entire search before causal alternatives run.
            reserve = sum(not n.monitor.gates()[s] for _, n, s in rungs[index + 1 :])
            if tag == "post_miss":
                # Give a confirmed grasp a second handback opportunity while
                # keeping at least one earlier correction in reserve.
                reserve = min(reserve, max(1, ceiling - self.calls - 2))
            call_limit = max(self.calls + 1, ceiling - reserve)
            if self.calls >= ceiling:
                return None
            base = {
                "rung": tag,
                "takeover_t": node.t,
                "stage": stage,
                "depth": depth,
                "event": asdict(trace.event()),
            }
            reason = node.monitor.gates()[stage]
            if reason and tag != "post_miss":
                self.log(**base, reason=reason, gate=1)
                continue
            for variant, (trial, audit) in enumerate(
                proposals(e, trace, self.skill, node, stage)
            ):
                if self.calls >= call_limit:
                    break
                flags = dict(**base, variant=variant, plan=audit)
                if trial is None:
                    self.log(**flags, gate=2, reason=audit["reason"])
                    continue
                if node.t + trial.ticks + LOOKAHEAD + HANDOVER >= self.max_steps:
                    self.log(**flags, gate=2, reason="no_independent_horizon")
                    continue
                step_ticks = audit.get("restep_ticks", 0)
                if not (
                    0 <= step_ticks <= 150 and 50 <= trial.ticks - step_ticks <= 150
                ):
                    self.log(**flags, gate=2, reason="outside_local_horizon")
                    continue
                candidate = e.restore(trace, node)
                e.execute(candidate, trial.queue, trial.ticks, trial.witness)
                if tag == "post_miss" and (
                    not candidate.monitor.miss.regrasped(candidate.monitor.milestones)
                    or candidate.monitor.miss.table_peak > 1.0
                ):
                    self.log(
                        **flags,
                        gate=3,
                        reason="retry_not_clean",
                        retry=asdict(candidate.monitor.miss),
                    )
                    continue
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
                resumes = [(hb, 0)]
                if tag == "post_miss":
                    # A rejected delivery may have collided almost immediately
                    # after handback. Try a fresh query at the first confirmed
                    # lift, before reverting to a pre-grasp correction. This
                    # still preserves all ten previously consumed poses.
                    lift = candidate.saved[candidate.monitor.milestones["M4"]]
                    if lift.t < hb.t and not lift.monitor.gates()["delivery"]:
                        resumes.append((lift, lift.t - hb.t))
                else:
                    resumes.append((hb, 18))
                for resume, extra in resumes:
                    if self.calls >= call_limit:
                        break
                    branch = e.restore(candidate, resume)
                    if extra > 0:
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
                    if stage == "delivery" and e.certify:
                        flags["placement"] = ready_to_place(e.scene, branch)
                        if not flags["placement"]["ok"]:
                            self.log(
                                **flags,
                                gate=3,
                                extension=extra,
                                reason="not_over_opening",
                            )
                            continue
                    handback = len(branch.rows)
                    # Following a lateral detour the new pose prediction can
                    # accelerate a still-grasped fruit during release. Blend
                    # the body longer without delaying the student's fingers.
                    blend = 15 if audit.get("method") == "around_post" else HANDOVER
                    if handback + LOOKAHEAD + blend >= self.max_steps:
                        break
                    span = {
                        "stage_id": stage,
                        "takeover_t": node.t,
                        "handback_t": handback,
                        "rung": tag,
                        "variant": variant,
                        "extension": extra,
                        "method": audit.get("method", stage),
                        "pose_blend": blend,
                        "independent_t": handback + LOOKAHEAD + blend,
                    }
                    if tag == "post_miss":
                        span.update(
                            first_close_t=node.monitor.miss.close,
                            supervision_t=node.t + LOOKAHEAD + HANDOVER,
                            reclose_t=candidate.monitor.miss.reclose,
                            reopen_t=candidate.monitor.miss.reopen,
                        )
                    if step_ticks:
                        span["step_end_t"] = node.t + step_ticks
                    branch.spans.append(span)
                    branch.handback = e.fork(branch) if extra > 0 else resume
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
                    if stage == "delivery" and e.certify:
                        span["placement"] = flags["placement"]
                        span["release"] = check_release(branch.rows, handback)
                        if not span["release"]["ok"]:
                            status = "rollback"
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
                        release=span.get("release"),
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
                        # A short-lived goal after a grasp repair can be
                        # undone by a hook or bounce in the terminal preview.
                        # Retry the failed release from the same student path.
                        if not (
                            self.terminal_delivery
                            and branch.monitor.stage == "delivery"
                            and (
                                not checks.get("delivery_contacts", {}).get("ok", True)
                                or (
                                    branch.release_t is not None
                                    and checks["replay"]["hold"] < 10
                                )
                            )
                        ):
                            continue
                        branch.release_rejected = True
                        status = "partial"
                    else:
                        self.log(**detail)
                    if (
                        stage == "delivery"
                        and e.certify
                        and status == "rollback"
                        and abs(flags["placement"]["xyz_m"][0]) < 0.075
                    ):
                        # Another 18 stationary ticks do not move the hand
                        # away from the handle. Try another reach instead.
                        break
                    if status == "partial":
                        # A second repair belongs to this same branch. It
                        # must not spend the calls reserved for other rungs
                        # of the original fault.
                        result = self.search(branch, branch_limit=call_limit)
                        if result is not None:
                            save_failure(
                                self.path / "D_f" / f"fork_{depth}", trace, node, stage
                            )
                            return result
                        # The student stalled after the next milestone. A
                        # slightly later handback may provide a better start.
                        continue
        return None
