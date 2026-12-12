#!/usr/bin/env python3
"""Resume L-9 Plan A collection with persistent, isolated MuJoCo workers."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

if __package__:
    from .validate_humano_l9 import LAYOUT_FIELDS, load_cases
else:
    from validate_humano_l9 import LAYOUT_FIELDS, load_cases

REPO = Path(__file__).resolve().parents[2]


def layout_options(case):
    options = {
        key: tuple(case[key]) if key.endswith("_xy") else case[key]
        for key in LAYOUT_FIELDS
        if key in case
    }
    if "seed" in case:
        options.update(seed=case["seed"], randomize_scene=True)
    return options


def estimated_effort(layout):
    # Scale the turn in radians to the same order as a meter-scale walk.
    return (
        math.hypot(*layout.get("start_offset_xy", (0.0, 0.0)))
        + math.hypot(*layout.get("table_offset_xy", (0.0, 0.0)))
        + abs(math.radians(layout.get("start_yaw_deg", 0.0)))
    )


def is_vla_accepted(run_dir: Path) -> tuple[bool, dict[str, Any] | None, str]:
    report_path = run_dir / "report.json"
    ref_path = run_dir / "reference_1d.npz"
    if not report_path.is_file():
        return False, None, "missing_report"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, None, f"corrupt_report:{exc}"
    if not report.get("accepted"):
        failed = [
            k for k, v in (report.get("replay", {}).get("checks") or {}).items() if not v
        ]
        return False, report, f"not_accepted:{','.join(failed) or 'gate'}"
    if not report.get("deterministic"):
        return False, report, "non_deterministic"
    if not report.get("reference_certificate", {}).get("passed"):
        return False, report, "fk_failed"
    if float(report.get("interfoot_peak_200hz_N", 999.0)) > 1.0:
        return False, report, "interfoot_gt_1N"
    vla = report.get("vla_replay") or {}
    variants = vla.get("variants") or {}
    if not (
        vla.get("evaluated")
        and vla.get("passed")
        and variants.get("50_15", {}).get("passed")
        and variants.get("50_20", {}).get("passed")
    ):
        return False, report, "vla_replay_failed"
    if not report.get("cpu_certification", {}).get("passed", True):
        return False, report, "cpu_certification_failed"
    if not ref_path.is_file():
        return False, report, "missing_reference_npz"
    return True, report, "ok"


class _CaseTimeout(TimeoutError):
    pass


def _on_deadline(_signum, _frame):
    raise _CaseTimeout


def _init_worker(skills, gpu_args):
    from partymimic.evokeypoint.l9.collector import L9CollectionRuntime

    predictor = None
    if gpu_args is not None:
        from partymimic.evokeypoint.sparse5_gpu import connect_gpu_worker

        predictor = connect_gpu_worker(gpu_args)
    global _skills, _runtime
    _skills, _runtime = skills, L9CollectionRuntime(predictor)
    signal.signal(signal.SIGALRM, _on_deadline)


def run_one_case(
    case: dict[str, Any],
    *,
    plan_dir: Path,
    data_root: Path,
    onnx: Path,
    timeout: float,
    foot_audit: bool,
    save_rejected_reference: bool,
    cpu_fallback: bool = False,
    basket_arrival_tol_m: float | None = None,
    settled_delivery: bool = False,
    terminal_stance_check: bool = True,
    long_delivery_audit: bool = False,
    center_apple_grasp: bool = False,
    robust_apple_grasp: bool = False,
    apple_stage_rollback: bool = False,
) -> dict[str, Any]:
    from partymimic.evokeypoint.l9.collector import (
        SETTLED_DELIVERY_AUDIT_ONLY_TICKS,
        SETTLED_DELIVERY_EXTRA_TICKS,
        _collect_with_basket_fallback,
        collect_l9,
    )
    from partymimic.evokeypoint.l9.placement import APPLE_GRASP_CENTERING_METHOD

    name = case["case"]
    out_dir = plan_dir / name
    logfile = plan_dir / f"{name}.log"
    started = time.monotonic()

    def result(ok, report, reason, *, resumed=False):
        report = report or {}
        fallback = report.get("basket_arrival_fallback", False)
        return {
            "case": name,
            "resumed": resumed,
            "vla_accepted": ok,
            "reason": reason,
            "elapsed_s": float(report.get("elapsed_s", 0.0)),
            "wall_time_s": 0.0 if resumed else round(time.monotonic() - started, 2),
            "worker_pid": os.getpid(),
            "run_dir": str(out_dir),
            "interfoot_peak_200hz_N": float(report.get("interfoot_peak_200hz_N", -1.0)),
            "basket_arrival_fallback": bool(
                fallback.get("selected") if isinstance(fallback, dict) else fallback
            ),
        }

    if (out_dir / "report.json").is_file():
        ok, report, reason = is_vla_accepted(out_dir)
        if report is not None:
            is_cuda = report.get("search_backend") == "torch_cuda_fp32"
            if is_cuda != (_runtime.predictor is not None and not cpu_fallback):
                return result(False, report, "existing_report_has_different_backend", resumed=True)
            expected_hold_ticks = SETTLED_DELIVERY_EXTRA_TICKS if settled_delivery else 0
            expected_audit_ticks = SETTLED_DELIVERY_AUDIT_ONLY_TICKS if long_delivery_audit else 0
            if (
                bool(report.get("settled_delivery")) != settled_delivery
                or bool(report.get("short_delivery_audit")) != (settled_delivery and not long_delivery_audit)
                or report.get("delivery_hold_ticks", 0) != expected_hold_ticks
                or report.get("delivery_audit_only_ticks", 0) != expected_audit_ticks
            ):
                return result(False, report, "existing_report_has_different_delivery_gate", resumed=True)
            if bool(report.get("center_apple_grasp")) != center_apple_grasp:
                return result(False, report, "existing_report_has_different_apple_centering", resumed=True)
            if bool(report.get("robust_apple_grasp")) != robust_apple_grasp:
                return result(False, report, "existing_report_has_different_grasp_scoring", resumed=True)
            centering = report.get("apple_grasp_centering") or {}
            if center_apple_grasp and centering.get("method") != APPLE_GRASP_CENTERING_METHOD:
                return result(False, report, "existing_report_has_different_apple_centering_method", resumed=True)
            if bool(report.get("terminal_stance", {}).get("enabled")) != (settled_delivery and terminal_stance_check):
                return result(False, report, "existing_report_has_different_stance_gate", resumed=True)
            rollback = report.get("apple_stage_rollback") or {}
            if bool(rollback.get("enabled")) != apple_stage_rollback:
                return result(False, report, "existing_report_has_different_apple_stage_rollback", resumed=True)
            if (
                basket_arrival_tol_m is not None
                and report.get("arrival", {}).get("xy_tolerance_m") != basket_arrival_tol_m
            ):
                return result(False, report, "existing_report_has_different_basket_radius", resumed=True)
            return result(ok, report, reason, resumed=True)

    # A worker may have been interrupted before finishing the archive.
    if out_dir.exists():
        shutil.rmtree(out_dir)

    run = partial(
        collect_l9, _skills[case["episode"]], onnx, data_root, runtime=_runtime,
        use_cpu=cpu_fallback, basket_arrival_tol_m=basket_arrival_tol_m,
        settled_delivery=settled_delivery,
        terminal_stance_check=terminal_stance_check,
        long_delivery_audit=long_delivery_audit,
        center_apple_grasp=center_apple_grasp,
        robust_apple_grasp=robust_apple_grasp,
        apple_stage_rollback=apple_stage_rollback,
        mode="plan_a", local_recovery=True, vla_check=True,
        save_reference=True, foot_audit=foot_audit,
        save_rejected_reference=save_rejected_reference, **layout_options(case),
    )
    with logfile.open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            try:
                # Publish only after both the standard attempt and any basket
                # fallback finish. A timeout can never expose a half-run report.
                with TemporaryDirectory(prefix=f".{name}.", dir=plan_dir) as directory:
                    rollout = Path(directory) / "rollout"
                    if basket_arrival_tol_m is None:
                        _collect_with_basket_fallback(run, rollout)
                    else:
                        run(rollout)
                    rollout.replace(out_dir)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except _CaseTimeout:
            print(f"Collection timed out after {timeout:g} seconds")
            return result(False, None, f"timeout_{timeout:g}s")
        except Exception as exc:
            traceback.print_exc()
            return result(False, None, f"exception:{exc}")
        ok, report, reason = is_vla_accepted(out_dir)
        print(f"{name}: {reason}")
        return result(ok, report, reason)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12, help="Total environment workers, including CPU retries.")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--data-root", type=Path, default=REPO / "data/humano_l9")
    parser.add_argument("--onnx", type=Path, default=REPO / "results/humano_a3/sparse5.onnx")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--foot-audit", action="store_true", help="Also save per-frame sole diagnostics.")
    parser.add_argument("--save-rejected-reference", action="store_true")
    parser.add_argument(
        "--settled-delivery", action="store_true",
        help="Append 50 recorded ticks and require sustained, hand-free containment in the basket.",
    )
    parser.add_argument(
        "--no-terminal-stance-check", dest="terminal_stance_check", action="store_false",
        help="Disable Plan A terminal stance admission and recovery with --settled-delivery.",
    )
    parser.add_argument(
        "--center-apple-grasp", action="store_true",
        help="Test Dex3 planar centering and apple-relative approach candidates before closure.",
    )
    parser.add_argument(
        "--long-delivery-audit", action="store_true",
        help="Restore 70 extra ticks and the legacy speed, excursion and contact-gap checks. Requires --settled-delivery.",
    )
    parser.add_argument(
        "--robust-apple-grasp", action="store_true",
        help="Rank wrist candidates by grip retention after local apple position perturbations. Requires --center-apple-grasp.",
    )
    parser.add_argument(
        "--apple-stage-rollback", action="store_true",
        help="Retry a failed apple stage from a saved simulation and tracker state.",
    )
    parser.add_argument(
        "--basket-arrival-tol-m", type=float,
        help="Fix the XY arrival radius at the basket, skipping the optional wider-radius retry.",
    )
    parser.add_argument(
        "--sparse5-pt", type=Path,
        help="Use a resident FP32 CUDA tracker for search, with independent CPU ONNX admission.",
    )
    parser.add_argument("--gpu-device", default="cuda:0")
    parser.add_argument("--gpu-batch-wait-us", type=float, default=100.0)
    parser.add_argument("--gpu-eager-geometry", action="store_true", help="Capture unfused geometry in CUDA Graph.")
    parser.add_argument(
        "--gpu-cpu-fallback", action="store_true",
        help="Give rejected CUDA layouts to idle workers for CPU collection within the same worker limit.",
    )
    args = parser.parse_args()
    if min(args.target, args.workers, args.timeout) <= 0 or not math.isfinite(args.timeout):
        parser.error("--target, --workers and --timeout must be positive")
    if args.basket_arrival_tol_m is not None and (
        not math.isfinite(args.basket_arrival_tol_m) or args.basket_arrival_tol_m <= 0
    ):
        parser.error("--basket-arrival-tol-m must be positive and finite")
    if args.long_delivery_audit and not args.settled_delivery:
        parser.error("--long-delivery-audit requires --settled-delivery")
    if args.robust_apple_grasp and not args.center_apple_grasp:
        parser.error("--robust-apple-grasp requires --center-apple-grasp")
    if not 0 <= args.gpu_batch_wait_us <= 1000:
        parser.error("--gpu-batch-wait-us must be in [0, 1000]")
    if args.gpu_cpu_fallback and args.sparse5_pt is None:
        parser.error("--gpu-cpu-fallback requires --sparse5-pt")
    if args.sparse5_pt is not None:
        args.sparse5_pt = args.sparse5_pt.resolve()
        if not args.sparse5_pt.is_file():
            parser.error("--sparse5-pt must exist")

    cases = load_cases(args.manifest, None)
    if len(cases) < args.target:
        raise ValueError(f"Manifest has {len(cases)} cases < target {args.target}")

    started = time.monotonic()
    sys.path.insert(0, str(REPO / "src"))
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        MUJOCO_GL="disable", MPLCONFIGDIR="/tmp/mpl",
    )
    import numpy as np
    from partymimic.evokeypoint.l9.collector import _sample_random_scene, load_l9_skill

    data_root, onnx = args.data_root.resolve(), args.onnx.resolve()
    if not data_root.is_dir() or not onnx.is_file():
        parser.error("The L-9 data directory and sparse5 ONNX must exist")
    skills = {episode: load_l9_skill(data_root, episode) for episode in {c["episode"] for c in cases}}
    effort = {}
    for case in cases:
        layout = case
        if "seed" in case:
            initial = skills[case["episode"]]["initial"]
            layout = _sample_random_scene(
                np.random.default_rng(case["seed"]), initial["anchors"], initial["scene"]["table_size"]
            )
        effort[case["case"]] = estimated_effort(layout)

    out_root = args.out.resolve()
    plan_dir = out_root / "plan_a"
    plan_dir.mkdir(parents=True, exist_ok=True)

    return collect_waves(
        args, cases, skills, effort, plan_dir, data_root, onnx, started,
    )


def collect_waves(args, cases, skills, effort, plan_dir, data_root, onnx, started):
    results_by_case: dict[str, dict[str, Any]] = {}
    cursor = 0
    wave = 0

    workers = min(args.workers, args.target)
    ctx = get_context("spawn")
    fallback_dir = plan_dir.parent / "cpu_fallback" / "plan_a"
    gpu_accepted = fallback_attempted = fallback_accepted = peak_in_flight = 0
    last_search_finished = last_fallback_finished = 0.0
    first_fallback_submitted = None

    service = nullcontext()
    if args.sparse5_pt is not None:
        import yaml

        from partymimic.evokeypoint.l9.collector import FUTURE
        from partymimic.evokeypoint.sparse5_gpu import Sparse5GpuService

        cfg = yaml.safe_load(onnx.with_suffix(".yaml").read_text())
        history = cfg["observation"]["proprio"]["proprio"]["history_steps"]
        widths = (history * 93, history * 8, (FUTURE + 1) * 42)
        service = Sparse5GpuService(
            ctx, workers, args.sparse5_pt, onnx, args.gpu_device, widths,
            args.gpu_batch_wait_us * 1e-6, not args.gpu_eager_geometry,
        )
    with service as gpu, ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=_init_worker,
        initargs=(skills, None if gpu is None else gpu.worker_args),
    ) as pool:
        while cursor < len(cases):
            accepted = sum(r["vla_accepted"] for r in results_by_case.values())
            deficit = args.target - accepted
            if deficit <= 0:
                break
            wave += 1
            batch = cases[cursor : cursor + deficit]
            cursor += len(batch)
            batch = sorted(batch, key=lambda case: effort[case["case"]], reverse=True)
            print(
                f"=== Wave {wave}: submitting {len(batch)} cases "
                f"(accepted so far: {accepted}/{args.target}, workers={args.workers}) ===",
                flush=True,
            )
            queue = deque((case, False) for case in batch)
            pending = {}
            while queue or pending:
                # Keep the executor queue short so a retry can take the next free slot.
                while queue and len(pending) < workers:
                    case, retry = queue.popleft()
                    submitted = time.monotonic() - started
                    if retry:
                        fallback_dir.mkdir(parents=True, exist_ok=True)
                        if first_fallback_submitted is None:
                            first_fallback_submitted = submitted
                        fallback_attempted += 1
                        print(f"[{submitted:6.1f}s] CPU fallback submitted for {case['case']}", flush=True)
                    future = pool.submit(
                        run_one_case, case, plan_dir=fallback_dir if retry else plan_dir,
                        data_root=data_root, onnx=onnx, timeout=args.timeout,
                        foot_audit=args.foot_audit, save_rejected_reference=args.save_rejected_reference,
                        cpu_fallback=retry, basket_arrival_tol_m=args.basket_arrival_tol_m,
                        settled_delivery=args.settled_delivery,
                        terminal_stance_check=args.terminal_stance_check,
                        long_delivery_audit=args.long_delivery_audit,
                        center_apple_grasp=args.center_apple_grasp,
                        robust_apple_grasp=args.robust_apple_grasp,
                        apple_stage_rollback=args.apple_stage_rollback,
                    )
                    pending[future] = (case, retry, submitted)
                peak_in_flight = max(peak_in_flight, len(pending))
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    case, retry, submitted = pending.pop(future)
                    res = future.result()
                    elapsed = time.monotonic() - started
                    name = res["case"]
                    res.update(submitted_at_s=round(submitted, 2), finished_at_s=round(elapsed, 2))
                    if retry:
                        res["gpu_attempt"] = results_by_case[name]
                        fallback_accepted += int(res["vla_accepted"])
                        last_fallback_finished = elapsed
                    else:
                        last_search_finished = elapsed
                        gpu_accepted += int(res["vla_accepted"])
                        if args.gpu_cpu_fallback and not res["vla_accepted"]:
                            queue.appendleft((case, True))
                    results_by_case[name] = res
                    total_done = len(results_by_case)
                    total_ok = sum(r["vla_accepted"] for r in results_by_case.values())
                    print(
                        f"[{total_done:3d} done | pass={total_ok:3d}/{args.target} | "
                        f"elapsed={elapsed:6.1f}s] {'CPU fallback ' if retry else ''}{name} -> "
                        f"{'PASS' if res['vla_accepted'] else 'FAIL'} ({res['reason']}, {res['wall_time_s']:.1f}s)",
                        flush=True,
                    )

    ordered_results = [results_by_case[c["case"]] for c in cases[:cursor]]
    accepted_ordered = [r for r in ordered_results if r["vla_accepted"]][: args.target]
    rejected_ordered = [r for r in ordered_results if not r["vla_accepted"]]

    summary = {
        "manifest": str(args.manifest.resolve()),
        "target": args.target,
        "attempted": len(ordered_results),
        "accepted_count": len(accepted_ordered),
        "rejected_count": len(rejected_ordered),
        "pass_rate": round(len(accepted_ordered) / max(len(ordered_results), 1), 4),
        "workers": args.workers,
        "peak_in_flight_workers": peak_in_flight,
        "foot_audit": args.foot_audit,
        "basket_arrival_tol_m": args.basket_arrival_tol_m,
        "settled_delivery": args.settled_delivery,
        "terminal_stance_check": args.settled_delivery and args.terminal_stance_check,
        "short_delivery_audit": args.settled_delivery and not args.long_delivery_audit,
        "center_apple_grasp": args.center_apple_grasp,
        "robust_apple_grasp": args.robust_apple_grasp,
        "apple_stage_rollback": args.apple_stage_rollback,
        "wall_time_s": round(time.monotonic() - started, 2),
        "accepted_cases": [r["case"] for r in accepted_ordered],
        "accepted_run_dirs": [r["run_dir"] for r in accepted_ordered],
        "rejected_cases": [
            {"case": r["case"], "reason": r["reason"], "wall_time_s": r["wall_time_s"]}
            for r in rejected_ordered
        ],
        "results": ordered_results,
    }
    if args.sparse5_pt is not None:
        summary["gpu_inference"] = {
            "checkpoint": str(args.sparse5_pt),
            "device": args.gpu_device,
            "batch_wait_us": args.gpu_batch_wait_us,
            "service_stats": service.stats,
        }
    if args.gpu_cpu_fallback:
        summary["gpu_cpu_fallback"] = {
            "gpu_accepted": gpu_accepted,
            "attempted": fallback_attempted,
            "accepted": fallback_accepted,
            "first_submitted_at_s": (
                None if first_fallback_submitted is None else round(first_fallback_submitted, 2)
            ),
            "last_search_finished_at_s": round(last_search_finished, 2),
            "wall_time_s": (
                0.0 if first_fallback_submitted is None
                else round(last_fallback_finished - first_fallback_submitted, 2)
            ),
            "tail_wall_time_s": round(max(0.0, last_fallback_finished - last_search_finished), 2),
        }
    name = "collection_summary_fallback.json" if args.gpu_cpu_fallback else "collection_summary.json"
    summary_path = plan_dir.parent / name
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "attempted": summary["attempted"],
                "accepted_count": summary["accepted_count"],
                "rejected_count": summary["rejected_count"],
                "pass_rate": summary["pass_rate"],
                "wall_time_s": summary["wall_time_s"],
                "summary_path": str(summary_path),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if len(accepted_ordered) >= args.target else 1


if __name__ == "__main__":
    raise SystemExit(main())
