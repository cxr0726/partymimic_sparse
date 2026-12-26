"""Generate, execute and certify a T2 Sparse5 reference from a distilled demo."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from ..collection_runtime import Sparse5CollectionRuntime
from ..controller import Sparse5Controller
from ..l9.replay import sliding_windows
from ..skill import FPS
from ..station import StationPrefix, level_feet
from ..station import bounded_vector as _bounded_vector
from ..walking import _yaw, approach_preturn
from . import APPROACH_MODES, DEFAULT_APPROACH, DEFAULT_ONNX
from .approach import PickupRoutes
from .demo import DEFAULT_SKILL, TASK, load_skill
from .landing import measured_delivery, measured_pickup
from .layouts import PROFILES, moderate_layout
from .metrics import DELIVERY_GATES, evaluate
from .plan import (
    CARRY_WALK_XY,
    PICK_WALK_XY,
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


class T2CollectionRuntime(Sparse5CollectionRuntime):
    """The T2 workcell has fixed assets and geometry across all layouts."""

    def prepare(self, anchors, spawn, onnx, *, use_cpu=False):
        scene, controller = self.prepare_scene(T2Scene, anchors, onnx, use_cpu=use_cpu)
        reset_robot(scene, spawn)
        return scene, controller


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


def _plan_layout(scene, controller, planner, *, approach_mode=DEFAULT_APPROACH):
    """Calibrate a new layout offline. The archived trajectory is still open loop."""

    def preview(segment, start):
        # Stop at the last window wholly contained in this reference. The
        # remaining steps require the next segment's real lookahead.
        windows = sliding_windows(segment.cmd, controller.future)
        for i in range(start, len(segment.cmd) - controller.future):
            scene.step(controller.act(windows[i]), segment.hand[i])
        return scene.keypoints()[0, :2]

    left = heading(_yaw(planner.pick)).apply([0, 0.020, 0])[:2]
    if approach_mode in ("registered", "adaptive"):
        planner.start = level_feet(planner.start)
        opts = {}
        routes = None
        if approach_mode == "adaptive":
            routes = PickupRoutes(scene, planner.pick[:2] + left)
            opts["reuse"] = StationPrefix(scene, controller)
        approach, grasp, calibration = measured_pickup(
            scene, controller, planner, left, routes=routes, **opts
        )
        carry, place, delivery = measured_delivery(
            scene, controller, planner, approach, grasp, **opts
        )
        calibration.update(initial_feet=planner.start[4:].tolist(), delivery=delivery)
        return (*planner.finish(approach, grasp, carry, place=place), calibration)
    if approach_mode == "measured" and approach_preturn(
        planner.start, planner.pick[:2] + PICK_WALK_XY
    ):
        approach, grasp, calibration = measured_pickup(
            scene, controller, planner, left, legacy=True
        )
        start = 0
    else:
        approach = planner.approach()
        pickup = preview(approach, 0)
        wrist_delta = _bounded_vector(left + planner.pick[:2] - pickup, 0.09)
        grasp = planner.grasp(approach, offset=PICK_WRIST_XYZ + np.r_[wrist_delta, 0.0])
        calibration = {"wrist_delta_world_xy_m": wrist_delta.tolist()}
        start = len(approach.cmd) - controller.future
    carry = planner.carry(grasp)
    drop = preview(combine(approach, grasp, carry), start)
    error = drop - planner.drop[:2] - [0.0, 0.027]
    walk_delta = -_bounded_vector(1.12 * error, 0.33)
    if np.linalg.norm(error) > 0.035:
        carry = planner.carry(grasp, shift=CARRY_WALK_XY + walk_delta)
    else:
        walk_delta[:] = 0
    return (
        *planner.finish(approach, grasp, carry),
        {
            **calibration,
            "carry_delta_world_xy_m": walk_delta.tolist(),
        },
    )


def _rollout(scene, controller, initial, trajectory, *, delivery_gate):
    scene.restore(initial)
    controller.reset()
    assess = partial(evaluate, delivery_gate=delivery_gate)
    qpos = np.empty((len(trajectory.cmd), scene.model.nq))
    steps = zip(sliding_windows(trajectory.cmd), trajectory.hand, strict=True)
    trial = assess(scene, controller, steps, record=qpos)
    checks = {"accepted": False, "trial": trial, "delivery_gate": delivery_gate}
    if trial["accepted"]:
        checks.update(
            certify(
                scene,
                controller,
                initial,
                trajectory.cmd,
                trajectory.hand,
                trajectory.q,
                assess,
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


def _validate_candidate(
    scene, controller, initial, trajectory, max_extra, min_extra=0, *, delivery_gate
):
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
        checks, qpos = _rollout(
            scene, controller, initial, candidate, delivery_gate=delivery_gate
        )
        if delivery_gate != "strict" or not _needs_settling(checks):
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
    delivery_gate="retained",
    approach_mode=DEFAULT_APPROACH,
    runtime=None,
    cpu_fallback=False,
):
    if delivery_gate not in DELIVERY_GATES:
        raise ValueError(f"Unknown T2 delivery gate: {delivery_gate}")
    if approach_mode not in APPROACH_MODES:
        raise ValueError(f"Unknown T2 approach mode: {approach_mode}")
    if approach_mode == "measured" and layout_index is None:
        raise ValueError("Measured approach requires an indexed layout")
    if layout_index is None and layout_profile != "moderate":
        raise ValueError("A layout profile requires a layout index")
    if refine_rounds is None:
        refine_rounds = (
            2
            if layout_index is not None or approach_mode in ("registered", "adaptive")
            else 0
        )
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
    if runtime is None:
        runtime = T2CollectionRuntime()
    scene, controller = runtime.prepare(anchors, spawn, onnx, use_cpu=cpu_fallback)
    certifier = runtime.cpu_controller(onnx, scene)
    initial = scene.snapshot()
    planner = Planner(scene, skill)
    details = {
        "approach_mode": approach_mode,
        "search_backend": "cpu_onnx" if controller is certifier else "gpu_pt",
        "certification_backend": "cpu_onnx",
        "cpu_fallback": cpu_fallback,
    }
    if layout_index is None and approach_mode == "direct":
        trajectory, stages = planner.plan()
    else:
        trajectory, stages, correction = _plan_layout(
            scene, controller, planner, approach_mode=approach_mode
        )
        details["calibration"] = correction
        if layout_index is not None:
            details["randomization"] = params
    # Only the legacy terminal-speed check grows the reference by extra holds.
    max_extra = 0
    if delivery_gate == "strict":
        max_extra = FPS * (2 if layout_index is not None else 1)
    if refine_rounds:
        search = Search(
            scene, controller, initial, trajectory, delivery_gate=delivery_gate
        )
        trials = search.proposals(trajectory, refine_rounds, max_extra)
        details["refinement"] = search.log
        search.log.update(rounds=refine_rounds, certificates=[])
    else:
        trials = [(None, trajectory, 0)]
    for index, candidate, min_extra in trials:
        trajectory, checks, qpos, extra = _validate_candidate(
            scene,
            certifier,
            initial,
            candidate,
            max_extra,
            min_extra,
            delivery_gate=delivery_gate,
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
    # Archives predating this setting all required a strict terminal-speed check.
    gate = report.get("delivery_gate", "strict")
    scene = T2Scene(anchors=report["anchors"])
    return verify_reference(
        run / "reference_1d.npz",
        scene,
        Sparse5Controller(onnx, scene),
        partial(evaluate, delivery_gate=gate),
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
        "--approach-mode",
        choices=APPROACH_MODES,
        default=DEFAULT_APPROACH,
        help="Default registered: level feet, preturn when needed, re-solve IK at both tables",
    )
    parser.add_argument(
        "--delivery-gate",
        choices=DELIVERY_GATES,
        help="One second retained in the box (default) or the original strict speed test",
    )
    parser.add_argument(
        "--layout-index",
        type=int,
        help="Stratify bottle positions across six bins with --seed",
    )
    parser.add_argument(
        "--layout-profile",
        choices=PROFILES,
        default="moderate",
        help="extended and centered use 120 lateral strips. centered starts across from the table center",
    )
    parser.add_argument(
        "--refine-rounds",
        type=int,
        help="Correction rounds per stage (default: 2 except unindexed direct)",
    )
    args = parser.parse_args()
    if args.approach_mode == "measured" and args.layout_index is None:
        parser.error("Measured approach requires --layout-index")
    if args.delivery_gate and args.verify:
        parser.error("--verify always uses the archived delivery gate")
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
            delivery_gate=args.delivery_gate or "retained",
            approach_mode=args.approach_mode,
        )
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if not report["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
