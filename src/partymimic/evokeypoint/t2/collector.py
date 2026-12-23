"""Generate, execute and certify a T2 Sparse5 reference from a distilled demo."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..controller import Sparse5Controller
from ..l9.collector import _bounded_vector
from ..l9.replay import sliding_windows
from ..skill import FPS
from ..walking import _yaw
from . import DEFAULT_ONNX
from .demo import DEFAULT_SKILL, TASK, load_skill
from .layouts import PROFILES, moderate_layout
from .metrics import evaluate
from .plan import (
    CARRY_WALK_XY,
    PICK_WRIST_XYZ,
    Planner,
    Segment,
    combine,
    heading,
    reset_robot,
)
from .refine import Search
from .replay import STAGE_NAMES, certify, save_reference, verify_reference
from .scene import T2Scene


def layout(skill, seed=None):
    """Preserve the authored layout by default. Optionally perturb each station."""
    anchors = {name: np.array(p, dtype=float) for name, p in skill["anchors"].items()}
    spawn = np.array(skill["root_pose"], dtype=float)
    if seed is not None:
        rng = np.random.default_rng(seed)
        for surface, obj, limit in (
            ("source_table", "bottle", 0.025),
            ("target_table", "box", 0.055),
        ):
            offset = rng.uniform(-limit, limit, 2)
            anchors[surface][:2] += offset
            anchors[obj][:2] += offset
        # Keep the bottle base within the original tabletop margin.
        anchors["bottle"][:2] += rng.uniform(-0.012, 0.012, 2)
        spawn[:2] += rng.uniform(-0.03, 0.03, 2)
    return anchors, spawn


def _plan_layout(scene, controller, planner):
    """Calibrate a new layout offline. The archived trajectory is still open loop."""
    approach = planner.approach()

    def preview(segment, start):
        # Stop at the last window wholly contained in this reference. The
        # remaining steps require the next segment's real lookahead.
        windows = sliding_windows(segment.cmd, controller.future)
        for i in range(start, len(segment.cmd) - controller.future):
            scene.step(controller.act(windows[i]), segment.hand[i])
        return scene.keypoints()[0, :2]

    # Match the tracked station offsets of the successful deep grip demo,
    # rather than copying accumulated gait drift from its longer walk.
    pickup = preview(approach, 0)
    left = heading(_yaw(planner.pick)).apply([0, 0.020, 0])[:2]
    wrist_delta = _bounded_vector(left + planner.pick[:2] - pickup, 0.09)
    grasp = planner.grasp(approach, offset=PICK_WRIST_XYZ + np.r_[wrist_delta, 0.0])
    carry = planner.carry(grasp)
    drop = preview(
        combine(approach, grasp, carry), len(approach.cmd) - controller.future
    )
    error = drop - planner.drop[:2] - [0.0, 0.027]
    walk_delta = -_bounded_vector(1.12 * error, 0.33)
    if np.linalg.norm(error) > 0.035:
        carry = planner.carry(grasp, shift=CARRY_WALK_XY + walk_delta)
    else:
        walk_delta[:] = 0
    return (
        *planner.finish(approach, grasp, carry),
        {
            "wrist_delta_world_xy_m": wrist_delta.tolist(),
            "carry_delta_world_xy_m": walk_delta.tolist(),
        },
    )


def _rollout(scene, controller, initial, trajectory):
    scene.restore(initial)
    controller.reset()
    qpos = np.empty((len(trajectory.cmd), scene.model.nq))
    steps = zip(sliding_windows(trajectory.cmd), trajectory.hand, strict=True)
    trial = evaluate(scene, controller, steps, record=qpos)
    checks = {"accepted": False, "trial": trial}
    if trial["accepted"]:
        checks.update(
            certify(
                scene,
                controller,
                initial,
                trajectory.cmd,
                trajectory.hand,
                trajectory.q,
                evaluate,
                expected_qpos=qpos,
            )
        )
    return checks, qpos


def _needs_settling(checks):
    """Allow an extra hold only if the released bottle is still rolling inside the box."""
    if checks["accepted"]:
        return False
    if "vla_replay" not in checks:
        return checks["trial"]["failures"] == ["settled"]
    variants = checks["vla_replay"]["variants"].values()
    return (
        checks["deterministic"]
        and checks["reference_certificate"]["passed"]
        and checks["replay"]["accepted"]
        and all(
            v["representation_passed"] and v["task"]["failures"] in ([], ["settled"])
            for v in variants
        )
    )


def _validate_candidate(scene, controller, initial, trajectory, max_extra, min_extra=0):
    for extra in range(min_extra, max_extra + 1, FPS):
        candidate = trajectory
        if extra:
            # Rebuild the entire hold from the last FK witness and re-certify.
            tail = Segment(
                *(
                    np.repeat(x[-1:], extra, axis=0)
                    for x in (trajectory.cmd, trajectory.q, trajectory.hand)
                )
            )
            candidate = combine(trajectory, tail)
        checks, qpos = _rollout(scene, controller, initial, candidate)
        if not _needs_settling(checks):
            break
    return candidate, checks, qpos, extra


def collect(
    skill,
    out,
    *,
    onnx=DEFAULT_ONNX,
    seed=None,
    layout_index=None,
    refine_rounds=None,
    layout_profile="moderate",
):
    if layout_index is None and layout_profile != "moderate":
        raise ValueError("A layout profile requires a layout index")
    if refine_rounds is None:
        refine_rounds = 2 if layout_index is not None else 0
    if refine_rounds < 0:
        raise ValueError("Expected a nonnegative refinement budget")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty T2 output directory: {out}")
    if layout_index is None:
        anchors, spawn = layout(skill, seed)
    else:
        if seed is None:
            raise ValueError("A layout index requires a master seed")
        anchors, spawn, params = moderate_layout(
            skill, seed, layout_index, profile=layout_profile
        )
    scene = T2Scene(anchors=anchors)
    reset_robot(scene, spawn)
    controller = Sparse5Controller(onnx, scene)
    initial = scene.snapshot()
    planner = Planner(scene, skill)
    details = {}
    if layout_index is None:
        trajectory, stages = planner.plan()
    else:
        trajectory, stages, correction = _plan_layout(scene, controller, planner)
        details = {"randomization": params, "calibration": correction}
    max_extra = FPS * (2 if layout_index is not None else 1)
    if refine_rounds:
        search = Search(scene, controller, initial, trajectory)
        trials = search.proposals(trajectory, refine_rounds, max_extra)
        details["refinement"] = search.log
        search.log.update(rounds=refine_rounds, certificates=[])
    else:
        trials = [(None, trajectory, 0)]
    for index, candidate, min_extra in trials:
        trajectory, checks, qpos, extra = _validate_candidate(
            scene, controller, initial, candidate, max_extra, min_extra
        )
        if refine_rounds:
            search.log["certificates"].append(
                {
                    "delivery_round": index,
                    "original": index is None,
                    "accepted": checks["accepted"],
                    "extra": extra,
                    "failures": checks["trial"]["failures"],
                    "chunk_failures": {
                        k: v["task"]["failures"]
                        for k, v in checks.get("vla_replay", {})
                        .get("variants", {})
                        .items()
                    },
                }
            )
        if checks["accepted"]:
            if refine_rounds:
                search.log["selected"] = {
                    "pickup": 0 if index is None else search.log.get("pickup_round", 0),
                    "delivery": 0 if index is None else index,
                    "original": index is None,
                }
            break
    stages = np.pad(stages, (0, extra), mode="edge")
    n = len(stages)
    report = {
        "task": TASK,
        "source": skill["provenance"],
        "instruction": skill["provenance"]["instruction"],
        "seed": seed,
        "spawn": spawn.tolist(),
        "anchors": {name: p.tolist() for name, p in anchors.items()},
        "control_hz": FPS,
        "physics_hz": round(1 / scene.model.opt.timestep),
        "frames": n,
        "duration_s": n / FPS,
        "stage_frames": dict(
            zip(STAGE_NAMES, np.bincount(stages).tolist(), strict=True)
        ),
        "additional_settle_ticks": extra,
        **details,
        **checks,
    }
    if checks["accepted"]:
        save_reference(
            out / "reference_1d.npz",
            scene,
            initial,
            trajectory.cmd,
            trajectory.hand,
            trajectory.q,
            qpos,
            stages,
            checks,
        )
    (out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    return report


def verify(run, onnx=DEFAULT_ONNX):
    report = json.loads((run / "report.json").read_text())
    scene = T2Scene(anchors=report["anchors"])
    return verify_reference(
        run / "reference_1d.npz", scene, Sparse5Controller(onnx, scene), evaluate
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Empty or new episode directory")
    action.add_argument(
        "--verify", type=Path, help="Recheck an existing certified episode"
    )
    parser.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--seed", type=int, help="Optional layout perturbation seed")
    parser.add_argument(
        "--layout-index",
        type=int,
        help="Stratify bottle positions across six bins with --seed",
    )
    parser.add_argument(
        "--layout-profile",
        choices=PROFILES,
        default="moderate",
        help="Use extended for a wider spawn and 120 stratified lateral positions",
    )
    parser.add_argument(
        "--refine-rounds",
        type=int,
        help="Correction rounds per stage (default: 2 for indexed layouts, 0 otherwise)",
    )
    args = parser.parse_args()
    if args.refine_rounds is not None and (args.refine_rounds < 0 or args.verify):
        parser.error("--refine-rounds requires --out and a nonnegative value")
    if args.layout_index is not None and (args.seed is None or args.verify):
        parser.error("--layout-index requires --seed and --out")
    if args.layout_profile != "moderate" and args.layout_index is None:
        parser.error("--layout-profile requires --layout-index")
    if args.verify:
        report = verify(args.verify, args.onnx)
    else:
        report = collect(
            load_skill(args.skill),
            args.out,
            onnx=args.onnx,
            seed=args.seed,
            layout_index=args.layout_index,
            layout_profile=args.layout_profile,
            refine_rounds=args.refine_rounds,
        )
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if not report["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
