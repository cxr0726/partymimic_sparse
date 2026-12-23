"""Collect one certified T2 episode per lateral strip and publish OpenLambda data."""

import argparse
import gc
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

from . import EXTENDED_SLOTS


def _save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(path)


def _load(path):
    return json.loads(path.read_text())


def _check_case(report, seed, slot, index):
    params = report["randomization"]
    if (
        params["profile"] != "extended"
        or params["seed"] != seed
        or params["index"] != index
        or params["slot"] != slot
        or report["refinement"]["rounds"] != 2
    ):
        raise ValueError(f"Unexpected configuration for T2 case {index}")


def collect_slot(root, seed, slot, max_attempts):
    """A failed draw only advances this slot. Keep the failed report for statistics."""
    from .collector import collect
    from .demo import load_skill

    for attempt in range(max_attempts):
        index = slot + attempt * EXTENDED_SLOTS
        run = root / "runs" / f"case_{index:04d}"
        timing = root / "timings" / f"{run.name}.json"
        if not run.exists():
            start = time.time()
            with TemporaryDirectory(dir=run.parent) as tmp:
                staged = Path(tmp) / run.name
                report = collect(
                    load_skill(),
                    staged,
                    seed=seed,
                    layout_index=index,
                    layout_profile="extended",
                    refine_rounds=2,
                )
                # The controller and its bound predictor form a cycle. Release
                # native model memory before this worker takes its next draw.
                gc.collect()
                end = time.time()
                # Publish a complete attempt atomically, including its timing.
                _save(
                    staged / "attempt.json",
                    {
                        "index": index,
                        "slot": slot,
                        "accepted": report["accepted"],
                        "start": start,
                        "end": end,
                        "elapsed_s": end - start,
                        "reason": report["trial"]["failures"],
                    },
                )
                staged.rename(run)
        report = _load(run / "report.json")
        _check_case(report, seed, slot, index)
        if not timing.exists():
            _save(timing, _load(run / "attempt.json"))
        if report["accepted"]:
            return run
    raise RuntimeError(f"No accepted T2 run for slot {slot} in {max_attempts} attempts")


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
    for run in sorted((root / "runs").glob("case_*")):
        timing = _load(root / "timings" / f"{run.name}.json")
        slot, index = timing["slot"], timing["index"]
        report = _load(run / "report.json")
        _check_case(report, seed, slot, index)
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
    stats = {
        "seed": seed,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Run and timing records"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="OpenLambda dataset directory"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--render-workers", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=12, help="Per strip")
    parser.add_argument("--publish-only", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or min(args.workers, args.render_workers, args.max_attempts) < 1:
        parser.error("Expected nonnegative seed and positive worker and attempt counts")
    root, out = args.root, args.out
    if not args.publish_only:
        for name in ("runs", "timings", "renders"):
            (root / name).mkdir(parents=True, exist_ok=True)
        # EGL contexts, simulator states and controller histories are process-local.
        ctx = mp.get_context("spawn")
        with (
            ProcessPoolExecutor(args.render_workers, mp_context=ctx) as renderers,
            ProcessPoolExecutor(args.workers, mp_context=ctx) as workers,
        ):
            pending = {
                workers.submit(collect_slot, root, args.seed, i, args.max_attempts): i
                for i in range(EXTENDED_SLOTS)
            }
            exports = []
            for item in as_completed(pending):
                slot, run = pending[item], item.result()
                exports.append(renderers.submit(render_slot, root, out, slot, run))
                print(
                    f"Accepted {len(exports)}/{EXTENDED_SLOTS} ({run.name})", flush=True
                )
            for export in as_completed(exports):
                export.result()
    print(json.dumps(publish(root, out, args.seed), indent=2))


if __name__ == "__main__":
    main()
