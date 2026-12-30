"""Collect stratified Pick-and-Hold physics sources with an independent CPU gate."""

import argparse
import csv
import fcntl
import gc
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

from ..collection_pool import accepted_layouts, add_gpu_options, sparse5_service


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda a: a.tolist()) + "\n"
    )
    tmp.replace(path)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=16)
def _grid(seed, per_asset):
    from .layouts import proposals
    from .plan import approach_multiplier

    return [
        dict(
            row,
            source_index=i,
            layout_seed=seed,
            approach_scale=approach_multiplier(seed, i, 0.90, 1.15),
        )
        for i, row in enumerate(proposals(per_asset, seed))
    ]


def _proposal(seed, per_asset, slot, attempt):
    # Each fresh grid has exactly the same asset, near/far, distance bin and
    # right third at this slot. A failed layout never changes another slot.
    return dict(_grid(seed + attempt, per_asset)[slot], redraw=attempt)


def _init_worker(gpu_args):
    global _predictor
    _predictor = None
    if gpu_args is not None:
        from ..sparse5_gpu import connect_gpu_worker

        _predictor = connect_gpu_worker(gpu_args)


def _reject_path(meta, row, backend):
    return meta / "rejects" / f"{row['proposal_id']}_{row['redraw']}_{backend}.json"


def _validate(report, row, settings):
    from ..t2.replay import require_accepted

    win = report["logs"][-1]
    require_accepted(win["certificates"])
    if not (
        report["accepted"]
        and report["proposal"] == row
        and report["settings"] == settings
        and report["certification_backend"] == "cpu_onnx"
        and (report["search_backend"] == "cpu" or win["cpu_recheck"] is True)
        and win["ok"]
        and win["selected"]
        and win["nominal_ok"]
        and win["certificates"]["max_qpos_error"] == 0
        and win["hold"] >= 100
        and len(win["probes_2cm"]) == win["passed_2cm"] == 4
        and all(p["retained"] for p in win["probes_2cm"].values())
        and (win["station"]["walk_ticks"] > 0) == (row["group"] == "far")
    ):
        raise ValueError(f"Invalid physics certificate for {row['proposal_id']}")


def _attempt(row, cpu_fallback, *, root, onnx, settings):
    import numpy as np

    from ..controller import Sparse5Controller
    from ..ik import rotation
    from ..skill import compose, inverse
    from . import plan, replay

    start = time.perf_counter()
    gpu = _predictor is not None and not cpu_fallback
    backend = "gpu" if gpu else "cpu"
    meta = root / "collection"
    rejected = _reject_path(meta, row, backend)
    if rejected.exists():
        doc = json.loads(rejected.read_text())
        if doc["proposal"] != row or doc["settings"] != settings or doc["accepted"]:
            raise ValueError(f"Incompatible previous rejection {rejected}")
        return False

    ident = row["proposal_id"]
    layout = plan.Layout(**{f.name: row[f.name] for f in fields(plan.Layout)})
    station = None
    if row["group"] == "far":
        station = replace(layout, gap=row["goal_gap"], pelvis_y=row["goal_pelvis_y"])
    # A new model also resets object qpos0, collision caches, and the authored
    # object frame. In particular, no failed candidate crosses a layout boundary.
    gc.collect()
    level = settings.get("level_near_reset", False) and station is None
    scene, cpu = replay.setup(layout, onnx, level_reset=level)
    controller = Sparse5Controller(onnx, scene, predictor=_predictor) if gpu else cpu
    initial = scene.snapshot()
    q0 = scene.data.qpos.copy()
    motion, trial, logs = replay.search(
        scene,
        controller,
        layout,
        station=station,
        level_reset=level,
        reuse_apple_prefix=settings.get("reuse_apple_prefix", False),
        certifier=cpu if gpu else None,
        approach_scale=row["approach_scale"],
        rounds=settings["rounds"],
        balanced=settings["balanced"],
        require_all=settings["require_all"],
        repair_side=settings["repair_side"],
        close_window=settings["close_window"],
    )
    win = logs[-1]
    ok = win["ok"]
    report = {
        "layout": asdict(layout),
        "proposal": row,
        "accepted": ok,
        "selected": win["name"],
        "settings": settings,
        "search_backend": backend,
        "certification_backend": "cpu_onnx",
        "cpu_fallback": cpu_fallback,
        "logs": logs,
        "station": win["station"],
    }
    if not ok:
        # Keep diagnostic evidence only. Never publish a rejected NPZ or video.
        report["seconds"] = time.perf_counter() - start
        _save(rejected, report)
        print(
            f"Rejected {ident} draw={row['redraw']} {backend} "
            f"nominal={win['nominal_ok']} probes={win.get('passed_2cm', 0)} "
            f"cpu_recheck={win['cpu_recheck']} {win['failures']}",
            flush=True,
        )
        return False

    _validate(report, row, settings)
    n = len(motion.cmd)
    walk = win["station"]["walk_ticks"]
    if not (
        0 <= walk < motion.reach < motion.close < motion.ready < n
        and motion.close == np.flatnonzero(motion.hand[:, 1] > 0)[0]
    ):
        raise ValueError(f"Wrong event clock in {ident}")
    post = np.stack([r["state"] for r in trial.rows])
    pre = np.vstack((q0, post[:-1]))
    if not (
        len(pre) == n == len(post)
        and np.isfinite(post).all()
        and np.isfinite(trial.loads).all()
    ):
        raise ValueError(f"Invalid measured states in {ident}")
    before = trial.rows[motion.close - 1]
    state = trial.rows[motion.reach - 1]
    pelvis = state["actual"][0]
    yaw = rotation(pelvis[3:]).as_euler("ZYX")[0]
    fwd, left = replay.Rotation.from_euler("z", -yaw).apply(
        state["obj"][:3] - pelvis[:3]
    )[:2]
    summary = dict(
        id=ident,
        slot=row["source_index"],
        asset=layout.asset,
        group=row["group"],
        draw=row["redraw"],
        backend=backend,
        cpu_fallback=cpu_fallback,
        gap_cm=layout.gap * 100,
        right_cm=row["right"] * 100,
        station_gap_cm=win["pelvis_gap"] * 100,
        station_right_cm=-100 * left,
        station_forward_cm=100 * fwd,
        approach_scale=row["approach_scale"],
        walk_ticks=walk,
        reach=motion.reach,
        close=motion.close,
        ready=motion.ready,
        ticks=n,
        candidate=win["name"],
        hold=win["hold"],
        probes=win["passed_2cm"],
        palm_mm=1000 * win["palm_p90_m"],
        slip_mm=1000 * win["slip_p90_m"],
        shift_mm=1000 * win["preclose_shift_m"],
        worst_shift_mm=1000 * win["worst_preclose_shift_m"],
        peak_speed_ratio=win["peak_speed_ratio"],
        peak_ratio_ref=win["peak_ratio_ref"],
        **{k: v for k, v in win["search_summary"].items() if k != "accepted"},
    )
    if settings.get("reuse_apple_prefix"):
        summary["reused_probe_ticks"] = sum(
            probe.get("resumed_at", 0)
            for log in logs
            for probe in log.get("search_result", log).get("probes_2cm", {}).values()
        )
    with TemporaryDirectory(dir=meta, prefix=".writing-") as temp:
        dest = Path(temp) / ident
        dest.mkdir()
        archive = dest / "pick_hold.npz"
        np.savez_compressed(
            archive,
            initial=initial,
            pre=pre,
            post=post,
            cmd=motion.cmd,
            witness=motion.q,
            hand=motion.hand,
            control_hz=50,
            relative_wrist=motion.relative_wrist,
            measured_relative_wrist=compose(
                inverse(before["obj"]), before["actual"][3]
            ),
            reach=motion.reach,
            close=motion.close,
            ready=motion.ready,
            walk_ticks=walk,
            loads=trial.loads,
            measured=np.stack([x["actual"] for x in trial.rows]),
            object_pose=np.stack([x["obj"] for x in trial.rows]),
            clearance=np.array([x["clearance"] for x in trial.rows]),
        )
        summary["seconds"] = round(time.perf_counter() - start, 3)
        report.update(summary=summary, source_npz_sha256=_digest(archive))
        _save(dest / "report.json", report)
        dest.rename(root / "episodes" / ident)
    return True


def _run(args, meta):
    root, seed, per_asset = args.root, args.seed, args.per_asset
    model = args.model.resolve()
    grid = _grid(seed, per_asset)
    slots = args.slots if args.slots is not None else list(range(len(grid)))
    if len(set(slots)) != len(slots) or min(slots) < 0 or max(slots) >= len(grid):
        raise ValueError("Expected unique valid grid indices")
    settings = {
        "seed": seed,
        "per_asset": per_asset,
        "balanced": args.balanced,
        "require_all": args.require_all,
        "repair_side": args.repair_side,
        "approach_range": [0.90, 1.15],
        "close_window": 0,
        "rounds": 2,
        "onnx": _digest(model),
        "yaml": _digest(model.with_suffix(".yaml")),
        "gpu_checkpoint": _digest(args.sparse5_pt) if args.sparse5_pt else None,
        "gpu_cpu_fallback": args.gpu_cpu_fallback,
    }
    # Keep existing batches resumable but never mix two reset contracts.
    if args.level_near_reset:
        settings["level_near_reset"] = True
    if args.reuse_apple_prefix:
        settings["reuse_apple_prefix"] = True
    config = meta / "settings.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError(f"Different batch settings at {config}")
    _save(config, settings)
    episodes = root / "episodes"
    episodes.mkdir(exist_ok=True)
    (meta / "rejects").mkdir(exist_ok=True)
    unknown = {p.name for p in episodes.iterdir()} - {r["proposal_id"] for r in grid}
    if unknown:
        raise ValueError(f"Unrecognized episode directories {unknown}")
    todo, done, exhausted = [], [], []

    def check(slot):
        path = episodes / grid[slot]["proposal_id"]
        doc = json.loads((path / "report.json").read_text())
        attempt = doc["proposal"]["redraw"]
        row = _proposal(seed, per_asset, slot, attempt)
        _validate(doc, row, settings)
        if _digest(path / "pick_hold.npz") != doc["source_npz_sha256"]:
            raise ValueError(f"Damaged archive {path}")
        return doc["summary"]

    for slot in slots:
        if (episodes / grid[slot]["proposal_id"]).exists():
            done.append(check(slot))
        else:
            todo.append(_proposal(seed, per_asset, slot, 0))

    def redraw(previous):
        attempt = previous["redraw"] + 1
        if attempt >= args.max_attempts:
            exhausted.append(previous["proposal_id"])
            return None
        return _proposal(seed, per_asset, previous["source_index"], attempt)

    start = time.time()
    print(
        f"Resume {len(done)}/{len(slots)}. GPU: {bool(args.sparse5_pt)}. CPU certification.",
        flush=True,
    )
    if todo:
        workers = min(args.workers, len(todo))
        ctx = mp.get_context("spawn")
        worker = partial(_attempt, root=root, onnx=model, settings=settings)
        with (
            sparse5_service(ctx, workers, model, args) as server,
            ProcessPoolExecutor(
                workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(server.worker_args if server else None,),
            ) as pool,
        ):
            for row in accepted_layouts(
                pool,
                worker,
                todo,
                workers=workers,
                # Exercise all eight strata early, then schedule longer jobs first.
                effort=lambda r: (
                    r["source_index"] % (per_asset // 2) == 0,
                    r["nominal_approach"] + (0.45 if r["asset"] == "apple" else 0),
                ),
                redraw=redraw,
                cpu_fallback=args.sparse5_pt is not None and args.gpu_cpu_fallback,
            ):
                summary = check(row["source_index"])
                done.append(summary)
                print(
                    time.strftime("%F %T"),
                    f"Accepted {len(done)}/{len(slots)}",
                    summary["id"],
                    summary["backend"],
                    f"draw={summary['draw']}",
                    f"ticks={summary['ticks']} hold={summary['hold']} {summary['seconds']}s",
                    flush=True,
                )
        _save(
            meta / f"session_{int(start)}.json",
            {
                "start": start,
                "end": time.time(),
                "workers": workers,
                "slots": [r["source_index"] for r in todo],
                "gpu": server.stats if server else None,
            },
        )
    if exhausted or len(done) != len(slots):
        raise RuntimeError(f"Exhausted layout budget for {exhausted}")
    done.sort(key=lambda r: r["slot"])
    summary = {
        "accepted": len(done),
        "frames": sum(r["ticks"] for r in done),
        "accepted_by_search": Counter(r["backend"] for r in done),
        "redraws": sum(r["draw"] for r in done),
        "accepted_by_group": Counter((r["asset"] + "_" + r["group"]) for r in done),
        "reused_candidates": sum(r["resumed_candidates"] for r in done),
    }
    if len(done) == len(grid):
        with (meta / "episodes.tmp").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(done[0]))
            writer.writeheader()
            writer.writerows(done)
        (meta / "episodes.tmp").replace(meta / "episodes.csv")
        _save(meta / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument(
        "--model", type=Path, default=Path("results/humano_a3/sparse5.onnx")
    )
    parser.add_argument("--seed", type=int, default=2026123001)
    parser.add_argument("--per-asset", type=int, default=120)
    parser.add_argument(
        "--slots",
        type=int,
        nargs="+",
        help="Zero-based pilot indices, keeps the full grid intact",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--reuse-apple-prefix",
        action="store_true",
        help="Reuse exact pre-reach packets separately per apple offset during search",
    )
    parser.add_argument(
        "--level-near-reset",
        action="store_true",
        help="Use a level double-support IK reset for near layouts in a new batch",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=16,
        help="Layout draws per slot, excluding CPU retries",
    )
    parser.add_argument(
        "--balanced", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        default=True,
        help="All four probes are mandatory in this collector",
    )
    parser.add_argument(
        "--repair-side", action=argparse.BooleanOptionalAction, default=True
    )
    add_gpu_options(parser)
    args = parser.parse_args()
    if (
        min(args.max_attempts, args.workers) < 1
        or args.seed < 0
        or not 0 <= args.gpu_batch_wait_us <= 1000
    ):
        parser.error("Invalid workers, attempts, seed or GPU batch wait")
    meta = args.root / "collection"
    meta.mkdir(exist_ok=True, parents=True)
    lock = os.open(meta, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args, meta)
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()
