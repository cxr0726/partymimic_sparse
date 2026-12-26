"""Collect one certified T2 episode per lateral strip and publish OpenLambda data."""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from ..collection_pool import accepted_layouts, add_gpu_options, sparse5_service
from . import (
    APPROACH_MODES,
    BATCH_PROFILES,
    DEFAULT_APPROACH,
    DEFAULT_ONNX,
    EXTENDED_SLOTS,
)


def _save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(path)


def _load(path):
    return json.loads(path.read_text())


def _check_case(
    report, seed, slot, index, delivery_gate=None, approach_mode=None, profile=None
):
    params = report["randomization"]
    if (
        params["profile"] not in BATCH_PROFILES
        or (profile is not None and params["profile"] != profile)
        or params["seed"] != seed
        or params["index"] != index
        or params["slot"] != slot
        or report["refinement"]["rounds"] != 2
        or report.get("certification_backend", "cpu_onnx") != "cpu_onnx"
        or report.get("approach_mode", "direct") not in APPROACH_MODES
        or (
            approach_mode is not None
            and report.get("approach_mode", "direct") != approach_mode
        )
        or (
            delivery_gate is not None
            and report.get("delivery_gate", "strict") != delivery_gate
        )
    ):
        raise ValueError(f"Unexpected configuration for T2 case {index}")


_skill = _runtime = None


def _init_worker(skill, gpu_args):
    from .collector import T2CollectionRuntime

    predictor = None
    if gpu_args is not None:
        from ..sparse5_gpu import connect_gpu_worker

        predictor = connect_gpu_worker(gpu_args)
    global _skill, _runtime
    _skill, _runtime = skill, T2CollectionRuntime(predictor)


def _attempt(
    root,
    seed,
    index,
    cpu_fallback=False,
    *,
    gpu=False,
    retry=False,
    gate=None,
    approach_mode=None,
    profile="extended",
):
    """Commit exactly one layout. GPU rejects awaiting a CPU retry stay separate."""
    from .collector import collect
    from .demo import load_skill

    slot = index % EXTENDED_SLOTS
    run = root / "runs" / f"case_{index:04d}"
    rejected = root / "gpu_rejected" / run.name
    timing = root / "timings" / f"{run.name}.json"
    if not run.exists():
        if rejected.exists():
            old = _load(rejected / "report.json")
            _check_case(old, seed, slot, index, gate, approach_mode, profile)
            if old["accepted"]:
                raise ValueError(f"Unexpected accepted GPU rejection: {rejected}")
            if gpu and not cpu_fallback:
                if not retry:
                    raise ValueError("Pending GPU rejection requires CPU fallback")
                return False
            cpu_fallback = True
        start = time.time()
        with TemporaryDirectory(dir=run.parent) as tmp:
            staged = Path(tmp) / run.name
            opts = {}
            if _runtime is not None or cpu_fallback:
                opts.update(runtime=_runtime, cpu_fallback=cpu_fallback)
            if gate is not None:
                opts["delivery_gate"] = gate
            if approach_mode is not None:
                opts["approach_mode"] = approach_mode
            report = collect(
                _skill if _skill is not None else load_skill(),
                staged,
                seed=seed,
                layout_index=index,
                layout_profile=profile,
                refine_rounds=2,
                **opts,
            )
            _check_case(report, seed, slot, index, gate, approach_mode, profile)
            end = time.time()
            use_gpu = gpu and not cpu_fallback
            backend = "gpu_pt" if use_gpu else "cpu_onnx"
            if report.get("search_backend", backend) != backend:
                raise ValueError(f"Unexpected search backend for layout {index}")
            record = {
                "index": index,
                "slot": slot,
                "accepted": report["accepted"],
                "start": start,
                "end": end,
                "elapsed_s": end - start,
                "reason": report["trial"]["failures"],
                "search_backend": backend,
                "worker_pid": os.getpid(),
            }
            if cpu_fallback:
                previous = _load(rejected / "attempt.json")
                record.update(
                    gpu_attempt=previous,
                    cpu_elapsed_s=record["elapsed_s"],
                    elapsed_s=record["elapsed_s"] + previous["elapsed_s"],
                    start=previous["start"],
                )
            _save(staged / "attempt.json", record)
            if use_gpu and retry and not report["accepted"]:
                rejected.parent.mkdir(exist_ok=True)
                staged.rename(rejected)
                return False
            staged.rename(run)
    report = _load(run / "report.json")
    _check_case(report, seed, slot, index, gate, approach_mode, profile)
    if not timing.exists():
        _save(timing, _load(run / "attempt.json"))
    return report["accepted"]


def _batch_rules(root, seed, gate=None, approach=None, profile=None):
    """Only an empty batch can silently take the new collection defaults."""
    for folder in ("runs", "gpu_rejected"):
        for run in (root / folder).glob("case_*"):
            report = _load(run / "report.json")
            if gate is None:
                gate = report.get("delivery_gate", "strict")
            if approach is None:
                approach = report.get("approach_mode", "direct")
            if profile is None:
                profile = report["randomization"]["profile"]
            index = int(run.name.removeprefix("case_"))
            _check_case(
                report, seed, index % EXTENDED_SLOTS, index, gate, approach, profile
            )
    return gate or "retained", approach or DEFAULT_APPROACH, profile or "extended"


def collect_slot(root, seed, slot, max_attempts):
    """Sequential CPU entry point for a single strip, with the same retry indices."""
    gate, approach, profile = _batch_rules(root, seed)
    for attempt in range(max_attempts):
        index = slot + attempt * EXTENDED_SLOTS
        if _attempt(
            root, seed, index, gate=gate, approach_mode=approach, profile=profile
        ):
            return root / "runs" / f"case_{index:04d}"
    raise RuntimeError(f"No accepted T2 run for slot {slot} in {max_attempts} attempts")


def _effort(skill, seed, index, *, profile="extended"):
    """Estimate approach and loaded walk length, without constructing a scene."""
    import math

    from ..skill import compose
    from ..walking import _yaw
    from .layouts import moderate_layout
    from .plan import PICK_WALK_XY, heading

    anchors, spawn, _ = moderate_layout(skill, seed, index, profile=profile)
    event = skill["keyframes"]["grasp"]
    pickup = compose(anchors[event["anchor"]], event["relative_poses"])[0, :2]
    table = anchors["source_table"]
    corner = table[:2] + heading(_yaw(table)).apply([-0.76, -0.79, 0.0])[:2]
    return math.dist(spawn[:2], pickup + PICK_WALK_XY) + math.dist(pickup, corner)


def render_slot(root, out, slot, run):
    from .export import export_one

    start = time.time()
    episode = export_one(run, out, slot)
    end = time.time()
    timing = root / "renders" / f"{slot}.json"
    if not timing.exists():
        _save(
            timing,
            {"start": start, "end": end, "elapsed_s": end - start, "episode": episode},
        )


def _inventory(root, seed):
    """Reject gaps, stale runs and duplicates before publishing metadata."""
    attempts = []
    selected = {}
    strips = set()
    by_slot = {}
    gate = approach_mode = profile = None
    for run in sorted((root / "runs").glob("case_*")):
        timing = _load(root / "timings" / f"{run.name}.json")
        slot, index = timing["slot"], timing["index"]
        report = _load(run / "report.json")
        gate = gate or report.get("delivery_gate", "strict")
        profile = profile or report["randomization"]["profile"]
        approach_mode = approach_mode or report.get("approach_mode", "direct")
        _check_case(report, seed, slot, index, gate, approach_mode, profile)
        if (
            run.name != f"case_{index:04d}"
            or index < 0
            or index % EXTENDED_SLOTS != slot
            or timing["accepted"] != report["accepted"]
        ):
            raise ValueError(f"Inconsistent attempt record in {run}")
        attempts.append(timing)
        by_slot.setdefault(slot, []).append(index)
        if report["accepted"]:
            if slot in selected:
                raise ValueError(f"Multiple successful runs for slot {slot}")
            selected[slot] = run
            strips.add(report["randomization"]["lateral_strip"])
    if strips != set(range(EXTENDED_SLOTS)) or len(selected) != EXTENDED_SLOTS:
        raise ValueError("Expected one success in each T2 bottle strip")
    for slot, run in selected.items():
        last = int(run.name.removeprefix("case_"))
        if sorted(by_slot[slot]) != list(range(slot, last + 1, EXTENDED_SLOTS)):
            raise ValueError(f"Missing or extra attempts for slot {slot}")
    return attempts, [selected[i] for i in range(EXTENDED_SLOTS)]


def publish(root, out, seed):
    from ..skill import FPS
    from .export import finalize

    attempts, runs = _inventory(root, seed)
    result = finalize(runs, out)
    _save(root / "export.json", result)
    start = min(a["start"] for a in attempts)
    finish = max(a["end"] for a in attempts)
    path = root / "summary.json"
    published = _load(path)["published_at"] if path.exists() else time.time()
    first = _load(runs[0] / "report.json")
    stats = {
        "seed": seed,
        "layout_profile": first["randomization"]["profile"],
        "approach_mode": first.get("approach_mode", "direct"),
        "delivery_gate": first.get("delivery_gate", "strict"),
        "accepted": len(runs),
        "attempts": len(attempts),
        "first_try_successes": sum(
            a["accepted"] and a["index"] < EXTENDED_SLOTS for a in attempts
        ),
        "success_rate": len(runs) / len(attempts),
        "failed_cases": sorted(a["index"] for a in attempts if not a["accepted"]),
        "total_frames": result["total_frames"],
        "demo_duration_s": result["total_frames"] / FPS,
        "collection_started_at": start,
        "collection_finished_at": finish,
        "published_at": published,
        "collection_wall_s": finish - start,
        "mean_attempt_s": sum(a["elapsed_s"] for a in attempts) / len(attempts),
        "collection_and_export_wall_s": published - start,
    }
    _save(path, stats)
    return stats


def _run(args, slots):
    from .demo import load_skill

    root = args.root
    for name in ("runs", "timings", "renders"):
        (root / name).mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    todo, resumed, exhausted = [], [], []
    for slot in slots:
        for index in range(slot, EXTENDED_SLOTS * args.max_attempts, EXTENDED_SLOTS):
            if not (root / "runs" / f"case_{index:04d}").exists():
                todo.append(index)
                break
            if _attempt(
                root,
                args.seed,
                index,
                gate=args.delivery_gate,
                approach_mode=args.approach_mode,
                profile=args.layout_profile,
            ):
                resumed.append(index)
                break
        else:
            exhausted.append(index)

    def redraw(index):
        if index // EXTENDED_SLOTS + 1 >= args.max_attempts:
            exhausted.append(index)
            return None
        return index + EXTENDED_SLOTS

    ctx = mp.get_context("spawn")
    workers = min(args.workers, len(todo))
    gpu = args.sparse5_pt is not None
    fallback = gpu and args.gpu_cpu_fallback
    service = sparse5_service(ctx, workers, DEFAULT_ONNX, args) if todo else None
    complete, exports = [], []
    with (
        nullcontext()
        if args.collect_only
        else ProcessPoolExecutor(args.render_workers, mp_context=ctx)
    ) as renderers:

        def accept(index):
            run = root / "runs" / f"case_{index:04d}"
            complete.append(index)
            if renderers is not None:
                exports.append(
                    renderers.submit(
                        render_slot, root, args.out, index % EXTENDED_SLOTS, run
                    )
                )
            print(f"Accepted {len(complete)}/{len(slots)} ({run.name})", flush=True)

        for index in resumed:
            accept(index)
        if todo:
            skill = load_skill()
            worker = partial(
                _attempt,
                root,
                args.seed,
                gpu=gpu,
                retry=fallback,
                gate=args.delivery_gate,
                approach_mode=args.approach_mode,
                profile=args.layout_profile,
            )
            with (
                service as server,
                ProcessPoolExecutor(
                    workers,
                    mp_context=ctx,
                    initializer=_init_worker,
                    initargs=(skill, None if server is None else server.worker_args),
                ) as pool,
            ):
                for index in accepted_layouts(
                    pool,
                    worker,
                    todo,
                    workers=workers,
                    effort=partial(
                        _effort, skill, args.seed, profile=args.layout_profile
                    ),
                    redraw=redraw,
                    cpu_fallback=fallback,
                ):
                    accept(index)
        elapsed = time.monotonic() - start
        for export in as_completed(exports):
            export.result()

    attempts = [
        _load(root / "timings" / f"case_{index:04d}.json")
        for last in sorted(complete + exhausted)
        for index in range(last % EXTENDED_SLOTS, last + 1, EXTENDED_SLOTS)
    ]
    retries = [row for row in attempts if "gpu_attempt" in row]
    stats = {
        "seed": args.seed,
        "delivery_gate": args.delivery_gate,
        "approach_mode": args.approach_mode,
        "layout_profile": args.layout_profile,
        "workers": workers,
        "slots": sorted(slots),
        "accepted": len(complete),
        "resumed": len(resumed),
        "attempts": len(attempts),
        "success_rate": len(complete) / len(attempts),
        "accepted_indices": sorted(complete),
        "exhausted_slots": sorted(index % EXTENDED_SLOTS for index in exhausted),
        "failed_cases": sorted(row["index"] for row in attempts if not row["accepted"]),
        "first_try_successes": sum(
            row["accepted"] and row["index"] < EXTENDED_SLOTS for row in attempts
        ),
        "search_attempts": len(attempts) + len(retries),
        "collection_wall_s": elapsed,
        "gpu_cpu_fallback": {
            "attempts": len(retries),
            "accepted": sum(row["accepted"] for row in retries),
        },
    }
    if gpu and todo:
        stats["gpu_inference"] = {
            "checkpoint": str(args.sparse5_pt),
            "device": args.gpu_device,
            "batch_wait_us": args.gpu_batch_wait_us,
            "service_stats": service.stats,
        }
    # A renderer-only pass may revisit one slot from a much larger GPU run.
    # Preserve the timings of that run even when the requested subset differs.
    if todo:
        _save(root / "collection_summary.json", stats)
    return stats


def main():
    from .metrics import DELIVERY_GATES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Run and timing records"
    )
    parser.add_argument("--out", type=Path, help="OpenLambda dataset directory")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--render-workers", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=12, help="Per strip")
    parser.add_argument(
        "--delivery-gate",
        choices=DELIVERY_GATES,
        help="Default retained for new batches; resume the existing gate otherwise",
    )
    parser.add_argument(
        "--layout-profile",
        choices=BATCH_PROFILES,
        help="Default extended for new batches. centered aligns the lateral spawn with the pickup table.",
    )
    parser.add_argument(
        "--approach-mode",
        choices=APPROACH_MODES,
        help="Default registered for new batches. Resume the existing approach otherwise.",
    )
    parser.add_argument(
        "--slots",
        nargs="+",
        help="Specific strips for a pilot; no metadata publication",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish-only", action="store_true")
    mode.add_argument(
        "--collect-only", action="store_true", help="Skip rendering and publication"
    )
    add_gpu_options(parser)
    args = parser.parse_args()
    if args.seed < 0 or min(args.workers, args.render_workers, args.max_attempts) < 1:
        parser.error("Expected nonnegative seed and positive worker and attempt counts")
    if not args.collect_only and args.out is None:
        parser.error("--out is required unless --collect-only is selected")
    if args.slots and args.publish_only:
        parser.error("--publish-only requires a complete batch")
    if not 0 <= args.gpu_batch_wait_us <= 1000:
        parser.error("--gpu-batch-wait-us must be in [0, 1000]")
    if args.sparse5_pt is not None and not args.sparse5_pt.is_file():
        parser.error("--sparse5-pt must exist")
    try:
        slots = (
            list(range(EXTENDED_SLOTS))
            if not args.slots
            else [int(i) for item in args.slots for i in item.split(",")]
        )
    except ValueError:
        parser.error("Expected integer slots")
    if len(set(slots)) != len(slots) or min(slots) < 0 or max(slots) >= EXTENDED_SLOTS:
        parser.error(f"Expected distinct slot indices in [0, {EXTENDED_SLOTS})")

    args.delivery_gate, args.approach_mode, args.layout_profile = _batch_rules(
        args.root,
        args.seed,
        args.delivery_gate,
        args.approach_mode,
        args.layout_profile,
    )
    if not args.publish_only:
        stats = _run(args, slots)
        if stats["exhausted_slots"]:
            print(json.dumps(stats, indent=2))
            raise SystemExit("Some T2 slots exhausted their layout budget")
        if args.collect_only or args.slots:
            print(json.dumps(stats, indent=2))
            return
    print(json.dumps(publish(args.root, args.out, args.seed), indent=2))


if __name__ == "__main__":
    main()
