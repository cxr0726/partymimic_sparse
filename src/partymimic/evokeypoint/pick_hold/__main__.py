"""Run a sampled right-hand pick from a planted reset and check both chunk clocks."""

import argparse
import json
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import numpy as np

from ..skill import compose, inverse
from .closure import ClosureLimits, validate_window
from .plan import APPLE_SOURCE, APPLE_WINDOW, approach_multiplier
from .replay import audit_stability, search, setup
from .sampling import sample_layouts
from .visibility import measure_visibility


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument(
        "--index", type=int, default=0, help="Zero-based row of the sampling CSV"
    )
    parser.add_argument(
        "--model", type=Path, default=Path("results/humano_a3/sparse5.onnx")
    )
    parser.add_argument("--out", type=Path, required=True)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument(
        "--approach-scale",
        type=float,
        default=1.0,
        help="Duration multiplier for the initial reach only (1.1 is slower)",
    )
    duration.add_argument(
        "--approach-range",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="Draw an initial duration multiplier deterministically per seed and index",
    )
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument(
        "--balanced",
        action="store_true",
        help="Probe all qualified candidates, balance worst push, nominal depth and slip against their physical limits",
    )
    scoring.add_argument(
        "--robust",
        action="store_true",
        help="Probe all qualified candidates and prefer smaller pushes",
    )
    parser.add_argument(
        "--repair-side",
        action="store_true",
        help="Retry early bottle collisions and asymmetric side-grasp failures using measured feedback",
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Require 4/4 perturbations instead of 3/4",
    )
    parser.add_argument(
        "--max-cavity-m",
        type=float,
        help="Maximum cavity-to-grasp-band distance before closure",
    )
    parser.add_argument(
        "--max-attitude-deg",
        type=float,
        help="Maximum wrist angle error before closure",
    )
    parser.add_argument(
        "--max-relative-m-s", type=float, help="Maximum relative speed before closure"
    )
    parser.add_argument(
        "--max-shift-m", type=float, help="Optional stricter pre-closure push limit"
    )
    parser.add_argument(
        "--close-window",
        type=int,
        default=0,
        help="Look for a feasible open-hand state within +/- N ticks on a missed gate (0..9)",
    )
    parser.add_argument(
        "--audit-stability",
        action="store_true",
        help="Check the frozen wrist reference at 1 and 2 cm on six axes and four diagonals",
    )
    parser.add_argument(
        "--visibility", action="store_true", help="Render 18 ego segmentation checks"
    )
    args = parser.parse_args()
    if args.index < 0 or args.seed < 0:
        parser.error("--index and --seed must be nonnegative")
    try:
        limits = ClosureLimits(
            cavity_m=args.max_cavity_m,
            attitude_deg=args.max_attitude_deg,
            relative_m_s=args.max_relative_m_s,
            shift_m=args.max_shift_m,
        )
        validate_window(limits, args.close_window)
        bounds = args.approach_range or (args.approach_scale, args.approach_scale)
        scale = approach_multiplier(args.seed, args.index, *bounds)
    except ValueError as exc:
        parser.error(str(exc))
    layouts = sample_layouts(args.index + 1, args.seed)
    layout = next(islice(layouts, args.index, None))
    scene, controller = setup(layout, args.model)
    initial = scene.snapshot()
    state0 = scene.data.qpos.copy()
    plan, trial, logs = search(
        scene,
        controller,
        layout,
        approach_scale=scale,
        robust=args.robust,
        balanced=args.balanced,
        require_all=args.require_all,
        repair_side=args.repair_side,
        closure=limits,
        close_window=args.close_window,
    )
    accepted = logs[-1]["ok"]
    report = {
        "seed": args.seed,
        "index": args.index,
        "layout": asdict(layout),
        "accepted": accepted,
        "logs": logs,
        "selected": logs[-1]["name"],
        "probe_minimum": logs[-1]["probe_minimum"],
        "robust": args.robust,
        "balanced": args.balanced,
        "repair_side": args.repair_side,
        "approach_range": bounds,
        "approach_scale": scale,
        "closure_limits": asdict(limits),
        "close_window": args.close_window,
    }
    if layout.asset == "apple":
        report["source"] = {"skill": APPLE_SOURCE.name, "window": APPLE_WINDOW}
    if args.audit_stability:
        report["wrist_audit"] = audit_stability(scene, controller, initial, plan, trial)
    pre = np.vstack([state0] + [row["state"] for row in trial.rows[:-1]])
    if args.visibility:
        frames = (
            np.linspace(plan.reach, plan.close - 11, 16).round().astype(int).tolist()
        )
        report["visibility"] = measure_visibility(
            scene, layout.asset, pre, frames + [plan.close - 1, plan.close + 10]
        )
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not accepted:
        raise SystemExit("Pickup failed. See report.json for all trials.")
    before = trial.rows[plan.close - 1]
    np.savez_compressed(
        args.out / "pick_hold.npz",
        initial=initial,
        pre=pre,
        cmd=plan.cmd,
        hand=plan.hand,
        witness=plan.q,
        relative_wrist=plan.relative_wrist,
        measured_relative_wrist=compose(inverse(before["obj"]), before["actual"][3]),
        reach=plan.reach,
        close=plan.close,
        ready=plan.ready,
    )
    print(
        f"{layout.asset} passed, {len(plan.cmd)} control ticks, {len(logs)} candidates, "
        f"{logs[-1]['name']} with {logs[-1]['passed_2cm']}/4 probes"
    )


if __name__ == "__main__":
    main()
