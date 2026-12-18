"""L-9 Module 3 steps 1-4, isolated from the demonstration collector and training."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.l9.recovery import Recovery
from partymimic.evokeypoint.l9.recovery_utils.parallel import shared_rollouts
from partymimic.evokeypoint.l9.recovery_utils.rollout import Engine
from partymimic.evokeypoint.l9.recovery_utils.verify import (
    render_rgb,
    save_failure,
    write_json,
)
from partymimic.evokeypoint.l9.vla_eval import (
    DEFAULT_L9_INSTRUCTION,
    Lambda0Sparse5Client,
    build_l9_scene_from_case,
)


def read(file):
    return json.loads(file.read_text())


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stream_hash(trace):
    """Identity of the whole committed command stream including the last preview."""
    from partymimic.evokeypoint.l9.recovery_utils.stream import LOOKAHEAD

    queue = trace.arrays()
    h = hashlib.sha256()
    for data in (
        queue.pose,
        trace.tail.pose[:LOOKAHEAD],
        queue.hands,
        trace.tail.hands[:LOOKAHEAD],
    ):
        h.update(data.tobytes())
    return h.hexdigest()


def baseline(engine, policy, renderer, args, folder, meta):
    name = meta["case"]
    if args.native_archive:
        base = args.native_archive / name
        if read(base / "initial.json")["seed_base"] != engine.seed:
            raise ValueError("Manifest order does not match historical seed")
        with np.load(base / "telemetry.npz") as data:
            return engine.archived(
                data["labels"],
                native=True,
                steps=len(data["poses"]),
                expected=data["poses"],
            )
    if args.cache:
        path = args.cache / name
        old = read(path / "metadata.json")
        for key in (
            "case",
            "layout",
            "seed_base",
            "model",
            "stats_sha256",
            "onnx_sha256",
            "mode",
            "instruction",
            "max_steps",
        ):
            if old[key] != meta[key]:
                raise ValueError(f"Baseline and requested run differ in {key}")
        if old.get("interior_blend", False) != getattr(engine, "interior_blend", False):
            raise ValueError("Baseline and recovery chunk blending differ")
        if old.get("execute", 15) != engine.period:
            raise ValueError("Baseline and recovery VLA periods differ")
        with np.load(path / "baseline.npz") as data:
            trace = engine.archived(
                data["labels"], native=False, steps=len(data["kp"]), expected=data["kp"]
            )
        if old.get("stream_sha256") and old["stream_sha256"] != stream_hash(trace):
            raise ValueError("Cached student commands or terminal preview changed")
        if trace.monitor.summary() != old["baseline"]:
            raise ValueError("Cached physics predicates changed")
        return trace
    labels = []
    trace = engine.student(
        engine.start(), policy, renderer, args.max_steps, record=labels
    )
    np.savez_compressed(
        folder / "baseline.npz", labels=labels, kp=[x.actual for x in trace.rows]
    )
    return trace


def run_case(args, policy, case, seed):
    name = case["case"]
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    skill = read(args.data_root / "skills" / f"episode_{case['episode']:06d}.json")
    scene, layout = build_l9_scene_from_case(skill, case, args.data_root)
    engine = Engine(
        scene,
        args.onnx,
        seed=seed,
        certify=not args.native_archive,
        period=args.execute,
        interior_blend=getattr(args, "interior_blend", False),
    )
    print("running", name, seed, flush=True)
    meta = {
        "case": name,
        "split": args.split,
        "layout": layout,
        "seed_base": seed,
        "model": str(args.model),
        "instruction": DEFAULT_L9_INSTRUCTION,
        "max_steps": args.max_steps,
        "budget": args.budget,
        "delivery_mode": "handback"
        if args.native_archive
        else getattr(args, "delivery_mode", "teacher"),
        "max_repairs": args.max_repairs,
        "stats_sha256": digest(args.stats),
        "onnx_sha256": digest(args.onnx),
        "hz": 50,
        "execute": args.execute,
        "interior_blend": engine.interior_blend,
        "batch_inference": getattr(args, "batch_inference", False),
        "mode": "native_diagnostic" if args.native_archive else "certified_stream",
        "p0_passed": False,
        "handback": False,
        "segments": [],
    }
    with mj.Renderer(scene.model, 360, 640) as renderer:
        trace = baseline(engine, policy, renderer, args, out, meta)
        meta["baseline"] = trace.monitor.summary()
        meta["baseline_delivery_contacts"] = trace.monitor.delivery_contacts.summary()
        if engine.certify:
            meta["stream_sha256"] = stream_hash(trace)
        # A task success is immutable. A transient success can still fail the
        # separate terminal replay filter and must not be counted as a rescue.
        valid = trace.monitor.success
        meta["baseline_terminal_ok"] = bool(
            meta["baseline"]["ok"] and trace.monitor.hold >= 10
        )
        meta["outcome"] = "student_success" if valid else "unresolved"
        if not valid and not args.baseline_only:
            rec = Recovery(
                engine,
                policy,
                renderer,
                skill,
                case,
                args.data_root,
                args.onnx,
                out,
                budget=args.budget,
                max_repairs=args.max_repairs,
                max_steps=args.max_steps,
                delivery_mode=meta["delivery_mode"],
            )
            meta["event"] = vars(trace.event())
            print(name, meta["event"], flush=True)
            result = rec.search(trace)
            meta.update(
                handbacks=rec.calls,
                terminal_trials=rec.terminal_trials,
                attempts=len(rec.attempts),
            )
            if result is None:
                # A failed search still has useful negative evidence. Keep it
                # outside any training index, together with the attempted fork.
                for _, node, stage in trace.candidates():
                    if not node.monitor.gates()[stage]:
                        save_failure(out / "D_f" / "unresolved", trace, node, stage)
                        break
            else:
                _, checks, pack = rec.best
                meta.update(checks)
                meta.update(result.spans[0])
                handbacks = sum(s["handback_t"] is not None for s in result.spans)
                meta.update(
                    segments=result.spans,
                    terminal=result.spans[-1].get("terminal", False),
                    accepted_handbacks=handbacks,
                    final_stream_sha256=stream_hash(result),
                    repair_spans=[
                        [s["takeover_t"], s.get("end_t", s["handback_t"])]
                        for s in result.spans
                    ],
                    handback=bool(handbacks),
                    live=result.monitor.summary(),
                    outcome="p0_passed" if checks["p0_passed"] else "diagnostic_only",
                )
                np.savez_compressed(
                    out / "live.npz",
                    cmd=[x.pose for x in result.rows],
                    hands=[x.hands for x in result.rows],
                    post_measured=[x.actual for x in result.rows],
                    apple=[x.apple for x in result.rows],
                    basket=[x.basket for x in result.rows],
                )
                if meta["p0_passed"]:
                    np.savez_compressed(out / "trajectory.npz", **pack)
    if meta["p0_passed"] and args.render:
        render_rgb(scene, pack["state"], out)
    meta["elapsed_s"] = time.monotonic() - start
    write_json(out / "metadata.json", meta)
    print(name, meta["outcome"], round(meta["elapsed_s"], 1), flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--stats", type=Path)
    p.add_argument(
        "--openlambda", type=Path, default=Path.home() / "workspace/openlambda"
    )
    p.add_argument("--data-root", type=Path, default=Path("data/humano_l9"))
    p.add_argument("--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", nargs="+")
    p.add_argument(
        "--workers", type=int, default=1, help="Simulators sharing one policy"
    )
    p.add_argument(
        "--batch-inference",
        action="store_true",
        help="Group independent VLA requests. BF16 batch numerics can differ from single-query evaluation.",
    )
    p.add_argument(
        "--target-passed", type=int, help="Stop after this many P0 train recoveries"
    )
    p.add_argument("--split", choices=["train", "test"], default="test")
    p.add_argument(
        "--budget", type=int, default=5, help="VLA handback attempts per scene"
    )
    p.add_argument(
        "--delivery-mode",
        choices=("teacher", "handback"),
        default="teacher",
        help="Finish failed certified deliveries with WB-IK or use the legacy VLA handback",
    )
    p.add_argument(
        "--interior-blend",
        action="store_true",
        help="Sample ordinary student seams strictly inside (0,1)",
    )
    p.add_argument("--execute", type=int, choices=[15, 25], default=15)
    p.add_argument(
        "--baseline-only",
        action="store_true",
        help="Record autonomous episodes without intervention",
    )
    p.add_argument("--max-repairs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=1600)
    p.add_argument(
        "--render", action="store_true", help="save pre-action RGB for FM scoring"
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--native-archive", type=Path, help="original 50/15 evaluation, diagnostic only"
    )
    src.add_argument(
        "--cache",
        type=Path,
        help="reuse recorded causal baseline labels and verify actual states",
    )
    args = p.parse_args()
    if min(args.max_steps, args.budget, args.max_repairs) < 1:
        p.error("All budgets must be positive")
    if args.workers < 1 or (args.batch_inference and args.workers < 2):
        p.error("Use positive --workers, at least 2 with --batch-inference")
    if args.target_passed is not None and (
        args.target_passed < 1
        or args.baseline_only
        or args.split != "train"
        or args.native_archive
    ):
        p.error(
            "--target-passed requires certified train recovery and a positive count"
        )
    args.model = args.model.resolve()
    matches = list((args.model / "data_bundle/stats").glob("*p0*.json"))
    if len(matches) != 1 or (args.stats and digest(args.stats) != digest(matches[0])):
        p.error("Expected the single full L-9 P0 normalization file in this checkpoint")
    args.stats = matches[0]
    cases = read(args.manifest)
    index = {case["case"]: (case, i * 10000) for i, case in enumerate(cases, 1)}
    names = args.cases or list(index)
    if (
        not names
        or len(index) != len(cases)
        or not set(names) <= index.keys()
        or len(set(names)) != len(names)
    ):
        p.error("Unknown or duplicate case")
    if args.native_archive and args.interior_blend:
        p.error("Native diagnostics use their original chunk blending")
    if args.native_archive and args.execute != 15:
        p.error("The historical native archive requires 50/15")
    if args.native_archive and args.split != "test":
        p.error("Historical replay is diagnostic only")
    if args.native_archive:
        worker = read(args.native_archive / "summary.json")["worker"]
        if Path(worker["model"]).resolve() != args.model or digest(
            Path(worker["stats"])
        ) != digest(args.stats):
            p.error("Native archive must match the checkpoint and normalization")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error("Use a fresh output directory to avoid mixing runs")
    results = {}
    accepted = 0
    with Lambda0Sparse5Client(
        model=args.model,
        stats=args.stats,
        openlambda_root=args.openlambda,
        require_fast_linear_attention=True,
    ) as policy:
        if policy.info["mock"] or digest(Path(policy.info["stats"])) != digest(
            args.stats
        ):
            raise ValueError("Invalid worker")
        write_json(args.out / "worker.json", policy.info)
        jobs = [index[name] for name in names]
        stream = (
            shared_rollouts(policy, run_case, args, jobs)
            if args.workers > 1
            else (run_case(args, policy, *job) for job in jobs)
        )
        for row in stream:
            results[row["case"]] = row
            accepted += int(row["p0_passed"])
            write_json(
                args.out / "summary.json", [results[n] for n in names if n in results]
            )
            print(
                f"Completed {len(results)} layouts, {accepted} verified recoveries",
                flush=True,
            )
            if args.workers == 1 and accepted == args.target_passed:
                break
    if args.target_passed and accepted < args.target_passed:
        raise RuntimeError(
            f"Ran out of layouts at {accepted}/{args.target_passed} recoveries"
        )


if __name__ == "__main__":
    main()
