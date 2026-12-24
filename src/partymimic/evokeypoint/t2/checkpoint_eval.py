"""Autonomous T2 inference on the same Sparse5 stream as deployed L9."""

from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

import numpy as np

from ..l9.strict_eval.rollout import project_queue
from ..l9.strict_eval.stream import EXECUTE, LOOKAHEAD, Queue, predict
from ..l9.vla_eval import apply_chunk_handoff, extract_live_proprio46
from .metrics import evaluate
from .plan import reset_robot

PROTOCOLS = ("strict25", "legacy15")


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


class AuditPolicy:
    def __init__(self, client, action_stats=None):
        self.client = client
        self.queries = []
        self.ankle = None
        if action_stats is not None:
            self.ankle = tuple(
                np.asarray(action_stats[key][49:51], dtype=float)
                for key in ("q01", "scale")
            )
            if (
                any(v.shape != (2,) or not np.isfinite(v).all() for v in self.ankle)
                or (self.ankle[1] <= 0).any()
            ):
                raise ValueError("Invalid T2 right ankle normalization")

    def predict(self, rgb, proprio, instruction, *, ode_steps, seed):
        action, ms, memory = self.client.predict(
            rgb, proprio, instruction, ode_steps=ode_steps, seed=seed
        )
        if action.shape != (50, 53) or not np.isfinite(action).all():
            raise ValueError("Invalid Sparse5 prediction")
        self.queries.append(
            {
                "seed": seed,
                "inference_ms": ms,
                "vram_gb": memory,
                "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
                "state_sha256": sha256(proprio.tobytes()).hexdigest(),
                "prediction_sha256": sha256(action.tobytes()).hexdigest(),
            }
        )
        if self.ankle is not None:
            # The CUDA worker has already denormalized the 50x53 prediction.
            # These values describe the entire forecast, including unused rows.
            lo, scale = self.ankle
            z = (action[:, 49:51] - lo) / scale - 1
            self.queries[-1]["forecast_max_abs_z49_z50"] = np.max(
                abs(z), axis=0
            ).tolist()
        return action, ms, memory

    def track_executed(self, steps):
        """Audit only the current command after stitching and any FK projection."""
        for frame, (window, hands) in enumerate(steps):
            if self.ankle is not None:
                lo, scale = self.ankle
                w, x, y, z = window[0, 5, 3:]
                # R[2,0:2] is unchanged by the yaw-only chunk anchor.
                ankle = 2 * np.array([x * z - w * y, y * z + w * x])
                values = abs((ankle - lo) / scale - 1)
                query = self.queries[-1]
                query.setdefault("start_frame", frame)
                key = "executed_max_abs_z49_z50"
                query[key] = np.maximum(query.get(key, 0), values).tolist()
            yield window, hands


def policy_steps(scene, renderer, policy, case, max_steps, protocol):
    """No demonstration trajectory, planner or privileged state is sent to the VLA."""
    if protocol not in PROTOCOLS or max_steps < 1:
        raise ValueError("Invalid evaluation protocol or horizon")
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
    scene, controller, renderer, client, case, max_steps, protocol, *, action_stats=None
):
    start = monotonic()
    reset_case(scene, controller, case)
    audited = AuditPolicy(client, action_stats)
    steps = policy_steps(scene, renderer, audited, case, max_steps, protocol)
    metrics = evaluate(
        scene, controller, audited.track_executed(steps), early_stop=True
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
