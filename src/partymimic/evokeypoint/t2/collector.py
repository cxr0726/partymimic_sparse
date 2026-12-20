"""Generate, execute and certify a T2 Sparse5 reference from a distilled demo."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..controller import Sparse5Controller
from ..l9.replay import sliding_windows
from ..skill import FPS
from . import DEFAULT_ONNX
from .demo import DEFAULT_SKILL, TASK, load_skill
from .metrics import evaluate
from .plan import Planner, Segment, combine, reset_robot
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
    """Allow one extra hold only if the released bottle is still rolling inside the box."""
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


def collect(skill, out, *, onnx=DEFAULT_ONNX, seed=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty T2 output directory: {out}")
    anchors, spawn = layout(skill, seed)
    scene = T2Scene(anchors=anchors)
    reset_robot(scene, spawn)
    controller = Sparse5Controller(onnx, scene)
    initial = scene.snapshot()
    trajectory, stages = Planner(scene, skill).plan()
    checks, qpos = _rollout(scene, controller, initial, trajectory)
    extra = 0
    if _needs_settling(checks):
        # Repeat the terminal FK witness and both commands, then re-certify
        # every step including the lookahead into this new tail.
        extra = FPS  # One extra second for a rolling bottle to come to rest.
        tail = Segment(
            *(
                np.repeat(x[-1:], extra, axis=0)
                for x in (trajectory.cmd, trajectory.q, trajectory.hand)
            )
        )
        trajectory = combine(trajectory, tail)
        stages = np.pad(stages, (0, extra), mode="edge")
        checks, qpos = _rollout(scene, controller, initial, trajectory)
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
    args = parser.parse_args()
    if args.verify:
        report = verify(args.verify, args.onnx)
    else:
        report = collect(
            load_skill(args.skill), args.out, onnx=args.onnx, seed=args.seed
        )
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if not report["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
