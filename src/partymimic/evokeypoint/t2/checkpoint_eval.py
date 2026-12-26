"""Autonomous T2 inference on the same Sparse5 stream as deployed L9."""

from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

import numpy as np

from ..l9.strict_eval.rollout import project_queue
from ..l9.strict_eval.rtc_eval import RTC_PROTOCOLS, ActionAudit
from ..l9.strict_eval.rtc_stream import rtc_policy_steps
from ..l9.strict_eval.stream import EXECUTE, LOOKAHEAD, Queue, predict
from ..l9.vla_eval import apply_chunk_handoff, extract_live_proprio46
from .metrics import evaluate
from .plan import reset_robot

PROTOCOLS = ("strict25", "legacy15", *RTC_PROTOCOLS)


def reset_case(scene, controller, case):
    scene.set_layout(case["anchors"])
    reset_robot(scene, np.asarray(case["spawn"], dtype=float))
    controller.reset()
    if controller.future != LOOKAHEAD or not np.isclose(
        scene.model.opt.timestep, 0.005
    ):
        raise ValueError("Expected a 200 Hz T2 scene and Sparse5 with ten future ticks")


def seed_base(case):
    """Deterministic per layout and invariant to filtering, order and resume."""
    offsets = {"train": 0, "val": 1000, "unseen": 2000}
    return (offsets[case["split"]] + int(case["case"].split("_")[-1])) * 10000


@dataclass
class History:
    tail: Queue | None = None
    locked_q: np.ndarray | None = None


class AuditPolicy(ActionAudit):
    def predict(self, rgb, proprio, instruction, *, ode_steps, seed, action_prefix_phys=None):
        kw = {} if action_prefix_phys is None else {"action_prefix_phys": action_prefix_phys}
        action, ms, memory = self.client.predict(
            rgb, proprio, instruction, ode_steps=ode_steps, seed=seed, **kw
        )
        if action.shape != (50, 53) or not np.isfinite(action).all():
            raise ValueError("Invalid Sparse5 prediction")
        self.queries.append(
            {
                "seed": seed,
                "action_backend": getattr(self.client, "last_backend", None),
                "prefix_len": 0 if action_prefix_phys is None else len(action_prefix_phys),
                "inference_ms": ms,
                "vram_gb": memory,
                "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
                "state_sha256": sha256(proprio.tobytes()).hexdigest(),
                "prediction_sha256": sha256(action.tobytes()).hexdigest(),
            }
        )
        self.record_scale(action, action_prefix_phys)
        return action, ms, memory


def policy_steps(scene, renderer, policy, case, max_steps, protocol, *, rtc=None, audit_log=None):
    """No demonstration trajectory, planner or privileged state is sent to the VLA."""
    if protocol not in PROTOCOLS or max_steps < 1:
        raise ValueError("Invalid evaluation protocol or horizon")
    if protocol in RTC_PROTOCOLS:
        if rtc is None or (protocol == "rtc_sync") != (rtc.sim_delay == 0):
            raise ValueError("RTC protocol and queue configuration disagree")
        yield from rtc_policy_steps(
            scene, renderer, policy, instruction=case["instruction"], seed0=seed_base(case),
            max_steps=max_steps, cfg=rtc, audit_log=audit_log,
        )
        return
    strict = protocol == "strict25"
    period = EXECUTE if strict else 15
    history = History()
    seed0 = seed_base(case)
    previous = None
    for tick in range(0, max_steps, period):
        seed = seed0 + tick // period
        count = min(period, max_steps - tick)
        if strict:
            new = predict(
                scene,
                renderer,
                policy,
                seed,
                history.tail,
                instruction=case["instruction"],
            )
            queue, q = project_queue(scene, history, new, count)
            history.tail = queue.tail(count)
            history.locked_q = q[count : count + LOOKAHEAD]
        else:
            renderer.update_scene(scene.data, camera="ego")
            labels, _, _ = policy.predict(
                renderer.render(),
                extract_live_proprio46(scene),
                case["instruction"],
                ode_steps=10,
                seed=seed,
            )
            pose, hands, _ = apply_chunk_handoff(
                labels,
                np.r_[np.zeros(3), scene.data.xquat[scene.body_ids[0]]],
                None if previous is None else previous.pose,
                None if previous is None else previous.hands,
                execute=period,
                blend=4,
                ankle_z_min=0.032,
            )
            previous = queue = Queue(pose, hands)
        for i in range(count):
            yield queue.pose[i : i + LOOKAHEAD + 1], queue.hands[i]


def rollout(
    scene, controller, renderer, client, case, max_steps, protocol, *, action_stats=None, rtc=None
):
    start = monotonic()
    reset_case(scene, controller, case)
    audited = AuditPolicy(client, action_stats)
    audit = [] if rtc else None
    steps = policy_steps(scene, renderer, audited, case, max_steps, protocol, rtc=rtc, audit_log=audit)
    metrics = evaluate(
        scene, controller, audited.track_executed(steps, audit), early_stop=True
    )
    return {
        "case": case["case"],
        "split": case["split"],
        "episode_index": case["episode_index"],
        "instruction": case["instruction"],
        "randomization": case["randomization"],
        "seed": seed_base(case),
        "metrics": metrics,
        "baseline": milestones(metrics),
        "queries": audited.queries,
        **({"rtc_audit": audit} if rtc else {}),
        "elapsed_s": round(monotonic() - start, 3),
    }


def milestones(metrics):
    """Last physical milestone, independent of the reason the episode ended.

    Use fields present in the first deployed T2 reports as well. This keeps
    historical outputs readable without guessing a stage from elapsed time.
    """
    failures = metrics["failures"]
    if "empty" in failures or "nonfinite" in failures:
        stage = "invalid"
    elif metrics["over_box_frame"] is not None:
        stage = "delivery"
    elif metrics["lift_frame"] is not None:
        stage = "carry"
    elif metrics["right_hand_peak_N"] > 0.1:
        stage = "grasp"
    else:
        stage = "approach"
    return {
        "success": metrics["accepted"],
        "stage": stage,
        "hold": metrics.get("released_on_bottom_ticks", 0),
        "fell": "standing" in failures,
    }


def progress(checkpoint, index, total, group_size, row):
    m = milestones(row["metrics"])
    return (
        f"{checkpoint} [{index}/{total}] {row['split']}{group_size} {row['case']} "
        f"success={int(m['success'])} stage={m['stage']} hold={m['hold']} fell={m['fell']}"
    )


def summarize(rows):
    result = {}
    for split in dict.fromkeys(r["split"] for r in rows):
        metrics = [r["metrics"] for r in rows if r["split"] == split]
        n = len(metrics)
        success = sum(m["accepted"] for m in metrics)
        result[split] = {
            "count": n,
            "success": success,
            "success_rate": success / n,
            "lift": sum(m.get("lift_frame") is not None for m in metrics),
            "over_box": sum(m.get("over_box_frame") is not None for m in metrics),
            "inside": sum(m.get("huscale", {}).get("passed", False) for m in metrics),
            "falls": sum("standing" in m["failures"] for m in metrics),
        }
    return result
