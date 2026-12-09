#!/usr/bin/env python3
"""Resumable wave-based parallel collector for dual-horizon validated L-9 plan_a runs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
LAYOUT_FIELDS = (
    "start_offset_xy",
    "start_yaw_deg",
    "table_offset_xy",
    "table_yaw_deg",
    "basket_offset_xy",
    "basket_yaw_deg",
    "apple_offset_xy",
)


def layout_args(case: dict[str, Any]) -> list[str]:
    args = ["--episode", str(case["episode"])]
    for name in LAYOUT_FIELDS:
        if name in case:
            val = case[name]
            vals = val if isinstance(val, list) else [val]
            args += ["--" + name.replace("_", "-"), *map(str, vals)]
    return args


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
    if not ref_path.is_file():
        return False, report, "missing_reference_npz"
    return True, report, "ok"


def run_one_case(
    case: dict[str, Any],
    *,
    plan_dir: Path,
    data_root: Path,
    onnx: Path,
    timeout: float,
    env: dict[str, str],
) -> dict[str, Any]:
    name = case["case"]
    out_dir = plan_dir / name
    logfile = plan_dir / f"{name}.log"

    # Resumable: if report.json already exists, evaluate it directly.
    if (out_dir / "report.json").is_file():
        ok, report, reason = is_vla_accepted(out_dir)
        return {
            "case": name,
            "resumed": True,
            "vla_accepted": ok,
            "reason": reason,
            "elapsed_s": float((report or {}).get("elapsed_s", 0.0)),
            "wall_time_s": 0.0,
            "run_dir": str(out_dir),
            "interfoot_peak_200hz_N": float((report or {}).get("interfoot_peak_200hz_N", -1.0)),
            "basket_arrival_fallback": bool((report or {}).get("basket_arrival_fallback", False)),
        }

    # Clean partial directory if previous attempt crashed mid-run.
    if out_dir.exists():
        shutil.rmtree(out_dir)

    cmd = [
        sys.executable,
        "-m",
        "partymimic.evokeypoint.l9.collector",
        "--data-root",
        str(data_root),
        "--onnx",
        str(onnx),
        *layout_args(case),
        "--mode",
        "plan_a",
        "--local-recovery",
        "--vla-check",
        "--foot-audit",
        "--save-reference",
        "--out",
        str(out_dir),
    ]
    t0 = time.monotonic()
    try:
        with logfile.open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                cmd,
                cwd=REPO,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        wall = round(time.monotonic() - t0, 2)
        if proc.returncode not in (0, 2):
            return {
                "case": name,
                "resumed": False,
                "vla_accepted": False,
                "reason": f"exit_code_{proc.returncode}",
                "wall_time_s": wall,
                "run_dir": str(out_dir),
            }
        ok, report, reason = is_vla_accepted(out_dir)
        return {
            "case": name,
            "resumed": False,
            "vla_accepted": ok,
            "reason": reason,
            "elapsed_s": float((report or {}).get("elapsed_s", wall)),
            "wall_time_s": wall,
            "run_dir": str(out_dir),
            "interfoot_peak_200hz_N": float((report or {}).get("interfoot_peak_200hz_N", -1.0)),
            "basket_arrival_fallback": bool((report or {}).get("basket_arrival_fallback", False)),
        }
    except subprocess.TimeoutExpired:
        return {
            "case": name,
            "resumed": False,
            "vla_accepted": False,
            "reason": f"timeout_{timeout:.0f}s",
            "wall_time_s": round(time.monotonic() - t0, 2),
            "run_dir": str(out_dir),
        }
    except Exception as exc:
        return {
            "case": name,
            "resumed": False,
            "vla_accepted": False,
            "reason": f"exception:{exc}",
            "wall_time_s": round(time.monotonic() - t0, 2),
            "run_dir": str(out_dir),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--data-root", type=Path, default=REPO / "data/humano_l9")
    parser.add_argument("--onnx", type=Path, default=REPO / "results/humano_a3/sparse5.onnx")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cases: list[dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))
    if len(cases) < args.target:
        raise ValueError(f"Manifest has {len(cases)} cases < target {args.target}")

    out_root = args.out.resolve()
    plan_dir = out_root / "plan_a"
    plan_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    pythonpath = [str(REPO / "src")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MUJOCO_GL="disable",
        MPLCONFIGDIR="/tmp/mpl",
    )

    t_start = time.monotonic()
    results_by_case: dict[str, dict[str, Any]] = {}
    cursor = 0
    wave = 0

    while True:
        accepted_cases = [
            c["case"]
            for c in cases[:cursor]
            if results_by_case.get(c["case"], {}).get("vla_accepted")
        ]
        deficit = args.target - len(accepted_cases)
        if deficit <= 0:
            break
        if cursor >= len(cases):
            break
        wave += 1
        batch = cases[cursor : cursor + deficit]
        cursor += len(batch)
        print(
            f"=== Wave {wave}: submitting {len(batch)} cases "
            f"(accepted so far: {len(accepted_cases)}/{args.target}, workers={args.workers}) ===",
            flush=True,
        )
        done_in_wave = 0
        with ThreadPoolExecutor(max_workers=min(args.workers, len(batch))) as pool:
            futs = [
                pool.submit(
                    run_one_case,
                    case,
                    plan_dir=plan_dir,
                    data_root=args.data_root.resolve(),
                    onnx=args.onnx.resolve(),
                    timeout=args.timeout,
                    env=env,
                )
                for case in batch
            ]
            for fut in as_completed(futs):
                res = fut.result()
                results_by_case[res["case"]] = res
                done_in_wave += 1
                total_done = len(results_by_case)
                total_ok = sum(1 for r in results_by_case.values() if r["vla_accepted"])
                elapsed = time.monotonic() - t_start
                print(
                    f"[{total_done:3d} done | pass={total_ok:3d}/{args.target} | "
                    f"elapsed={elapsed:6.1f}s] {res['case']} -> "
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
        "wall_time_s": round(time.monotonic() - t_start, 2),
        "accepted_cases": [r["case"] for r in accepted_ordered],
        "accepted_run_dirs": [r["run_dir"] for r in accepted_ordered],
        "rejected_cases": [
            {"case": r["case"], "reason": r["reason"], "wall_time_s": r["wall_time_s"]}
            for r in rejected_ordered
        ],
        "results": ordered_results,
    }
    summary_path = out_root / "collection_summary.json"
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
