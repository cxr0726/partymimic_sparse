"""Run the fixed L-9 rollout panel with up to six simulator subprocesses."""

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "manifests/humano_l9_module1_validation.json"
PLAN_A_MODES = ("plan_a", "plan_a_rigid")
LAYOUT_FIELDS = (
    "start_offset_xy",
    "start_yaw_deg",
    "table_offset_xy",
    "table_yaw_deg",
    "basket_offset_xy",
    "basket_yaw_deg",
    "apple_offset_xy",
)


def layout_args(case):
    args = ["--episode", str(case["episode"])]
    if "seed" in case:
        args += ["--seed", str(case["seed"]), "--randomize-scene"]
    for name in LAYOUT_FIELDS:
        if name in case:
            value = case[name]
            values = value if isinstance(value, list) else [value]
            args += ["--" + name.replace("_", "-"), *map(str, values)]
    return args


def load_cases(path, selected):
    cases = json.loads(path.read_text())
    names = [case["case"] for case in cases]
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) for name in names
    ):
        raise ValueError("Case names must be unique, safe directory names.")
    if selected and set(selected) - set(names):
        raise ValueError(f"Unknown cases: {sorted(set(selected) - set(names))}")
    return [case for case in cases if not selected or case["case"] in selected]


def compare_online(report, output, old_case):
    old = json.loads((old_case / "report.json").read_text())
    differences = [
        key
        for key, value in old.items()
        if key not in ("elapsed_s", "accepted") and report.get(key) != value
    ]
    source_passed = (
        report["replay"]["passed"]
        and report["deterministic"]
        and report["reference_certificate"]["passed"]
        and report["interfoot_peak_200hz_N"] <= 1.0
    )
    if source_passed != old["accepted"]:
        differences.append("online_accepted")
    request = old_case / "foot_frames.csv.gz"
    if request.is_file():
        actual = output / request.name
        if not actual.is_file() or gzip.decompress(
            actual.read_bytes()
        ) != gzip.decompress(request.read_bytes()):
            differences.append(request.name)
    return differences


def summarize(case, mode, report):
    sliding = report.get("sliding_window") or {}
    checks = {
        key: result["passed"]
        for key, result in sliding.items()
        if isinstance(result, dict) and "passed" in result
    }
    return {
        "case": case["case"],
        "mode": mode,
        "stratum": case.get("stratum"),
        "accepted": report["accepted"],
        "deterministic": report["deterministic"],
        "fk_passed": report["reference_certificate"]["passed"],
        "interfoot_peak_200hz_N": report["interfoot_peak_200hz_N"],
        "failed_task_checks": [
            key for key, passed in report["replay"]["checks"].items() if not passed
        ],
        "sliding_window_checks": checks,
        "sliding_window_gate": sliding.get("gate_passed"),
        "selected_method": sliding.get("selected_method"),
        "wrist_candidates": [
            (v["method"], v["passed"]) for v in sliding.get("wrist_candidates", [])
        ],
        "vla_replay": report.get("vla_replay"),
        "report": f"{mode}/{case['case']}/report.json",
    }


def collect(command, logfile, env, timeout):
    with logfile.open("w") as log:
        proc = subprocess.run(
            command,
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if proc.returncode not in (0, 2):
        raise RuntimeError(f"collector exit status {proc.returncode}: {logfile}")


def run_case(case, mode, args, env):
    name = case["case"]
    folder = args.out / mode
    output = folder / name
    logfile = folder / (name + ".log")
    command = [
        sys.executable,
        "-m",
        "partymimic.evokeypoint.l9.collector",
        "--data-root",
        str(args.data_root),
        "--onnx",
        str(args.onnx),
    ]
    setup = [*command, *layout_args(case)]
    started = time.monotonic()
    result = {"case": name, "mode": mode}
    try:
        source = None
        if mode == "plan_b":
            source = (args.archive_root or args.out / "plan_b_online") / name
            archive = source / "online_reference.npz"
            if args.archive_root is None:
                collect(
                    [
                        *setup,
                        "--mode",
                        "online",
                        "--record-online",
                        "--foot-audit",
                        "--out",
                        str(source),
                    ],
                    source.parent / (name + ".log"),
                    env,
                    args.timeout,
                )
            collect(
                [
                    *command,
                    "--mode",
                    mode,
                    "--archive",
                    str(archive),
                    "--save-reference",
                    *(["--refine-wrist"] if args.refine_wrist else []),
                    *(["--refine-dock"] if args.refine_dock else []),
                    "--out",
                    str(output),
                ],
                logfile,
                env,
                args.timeout,
            )
        else:
            options = ["--mode", mode]
            if mode == "online" and args.record_online:
                options.append("--record-online")
            if mode in PLAN_A_MODES and args.legacy_source is None:
                options.append("--save-reference")
                if args.save_rejected_reference:
                    options.append("--save-rejected-reference")
                if args.vla_check:
                    options.append("--vla-check")
                if args.corrective_dock:
                    options.append("--corrective-dock")
                if args.dock_first and mode == "plan_a_rigid":
                    options.append("--dock-first")
                if args.local_recovery and mode == "plan_a":
                    options.append("--local-recovery")
                if args.basket_arrival_tol_m is not None:
                    options.extend(("--basket-arrival-tol-m", str(args.basket_arrival_tol_m)))
            if args.foot_audit or (
                args.online_baseline is not None and mode == "online"
            ):
                options.append("--foot-audit")
            collect(
                [*setup, *options, "--out", str(output)], logfile, env, args.timeout
            )
        report = json.loads((output / "report.json").read_text())
        result = summarize(case, mode, report)
        if args.online_baseline is not None and mode in ("online", "plan_b"):
            source = source or output
            online_report = json.loads((source / "report.json").read_text())
            result["online_baseline_differences"] = compare_online(
                online_report, source, args.online_baseline / name
            )
    except (
        OSError,
        subprocess.TimeoutExpired,
        RuntimeError,
        ValueError,
        KeyError,
    ) as error:
        result["error"] = str(error)
        result["log"] = str(logfile.relative_to(args.out))
    result["wall_time_s"] = round(time.monotonic() - started, 2)
    return result


def summarize_mode(items):
    sliding_checks, strata, vla_variants = {}, {}, {}
    vla = {"requested": 0, "evaluated": 0, "passed": 0, "variants": vla_variants}
    for task in items:
        for key, passed in task.get("sliding_window_checks", {}).items():
            count = sliding_checks.setdefault(key, {"evaluated": 0, "passed": 0})
            count["evaluated"] += 1
            count["passed"] += int(passed)
        if task.get("stratum"):
            count = strata.setdefault(
                task["stratum"], {"total": 0, "accepted": 0, "vla_passed": 0}
            )
            count["total"] += 1
            count["accepted"] += int(task.get("accepted", False))
            count["vla_passed"] += int(
                (task.get("vla_replay") or {}).get("passed", False)
            )
        report = task.get("vla_replay")
        if report is not None:
            vla["requested"] += 1
            vla["evaluated"] += int(report["evaluated"])
            vla["passed"] += int(report["passed"])
            for key, run in report["variants"].items():
                count = vla_variants.setdefault(key, {"evaluated": 0, "passed": 0})
                count["evaluated"] += 1
                count["passed"] += int(run["passed"])
    return {
        "total": len(items),
        "accepted": sum(task.get("accepted", False) for task in items),
        "errors": sum("error" in task for task in items),
        "sliding_window_checks": sliding_checks,
        "online_baseline_matches": sum(
            task.get("online_baseline_differences") == [] for task in items
        ),
        "strata": strata,
        "vla_replay": vla,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--case", action="append", help="Run one named case; repeat as needed."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("online", *PLAN_A_MODES, "plan_b"),
        default=["plan_a", "plan_b"],
    )
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    parser.add_argument(
        "--timeout", type=float, default=300, help="Seconds per rollout."
    )
    parser.add_argument("--data-root", type=Path, default=REPO / "data/humano_l9")
    parser.add_argument(
        "--onnx", type=Path, default=REPO / "results/humano_a3/sparse5.onnx"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--online-baseline", type=Path, help="Directory with historical case reports."
    )
    parser.add_argument(
        "--refine-dock",
        action="store_true",
        help="Also recover docking error with measured offline grasp adjustment.",
    )
    parser.add_argument(
        "--corrective-dock",
        action="store_true",
        help="Try offline measured-stance correction in Plan A.",
    )
    parser.add_argument(
        "--dock-first",
        action="store_true",
        help="Try measured docking before rigid Plan A lead retries.",
    )
    parser.add_argument(
        "--local-recovery", action="store_true",
        help="Try additional short measured corrections in historical Plan A.",
    )
    parser.add_argument(
        "--basket-arrival-tol-m", type=float,
        help="Override the Plan A basket station XY radius in meters (default 0.08).",
    )
    parser.add_argument(
        "--save-rejected-reference", action="store_true",
        help="Save rejected Plan A references for diagnostic replay.",
    )
    parser.add_argument("--foot-audit", action="store_true")
    parser.add_argument(
        "--vla-check",
        action="store_true",
        help="Replay Plan A using the VLA chunk handoff and command encoding.",
    )
    parser.add_argument(
        "--legacy-source",
        type=Path,
        help="Path to an archived cb27584 src tree for the original online or Plan A evaluator.",
    )
    parser.add_argument(
        "--refine-wrist",
        action="store_true",
        help="Test offline Plan B wrist refinements.",
    )
    parser.add_argument(
        "--record-online",
        action="store_true",
        help="Archive online commands for offline reuse.",
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        help="Replay existing per-case online archives instead of recording them for Plan B.",
    )
    args = parser.parse_args()
    if args.refine_dock and not args.refine_wrist:
        parser.error("--refine-dock requires --refine-wrist")
    if args.dock_first and "plan_a_rigid" not in args.modes:
        parser.error("--dock-first requires plan_a_rigid in --modes")
    if args.local_recovery and "plan_a" not in args.modes:
        parser.error("--local-recovery requires plan_a in --modes")
    if args.basket_arrival_tol_m is not None and (
        args.legacy_source or not any(mode in PLAN_A_MODES for mode in args.modes)
    ):
        parser.error("--basket-arrival-tol-m requires a current Plan A mode")
    if args.save_rejected_reference and (
        args.legacy_source or not any(mode in PLAN_A_MODES for mode in args.modes)
    ):
        parser.error("--save-rejected-reference requires a current Plan A mode")
    if args.legacy_source:
        args.legacy_source = args.legacy_source.resolve()
        if not (
            args.legacy_source / "partymimic/evokeypoint/l9/collector.py"
        ).is_file():
            parser.error("--legacy-source must point to the archived src directory.")
        if set(args.modes) - {"online", "plan_a"} or (
            args.vla_check or args.corrective_dock or args.record_online or args.local_recovery
        ):
            parser.error(
                "The archived collector supports only the original online and Plan A replays."
            )

    try:
        cases = load_cases(args.manifest, args.case)
    except ValueError as error:
        parser.error(str(error))
    if not cases or args.timeout <= 0:
        parser.error("At least one case and a positive timeout are required.")
    args.data_root = args.data_root.resolve()
    args.onnx = args.onnx.resolve()
    args.out = args.out.resolve()
    if not args.data_root.is_dir() or not args.onnx.is_file():
        parser.error("The L-9 data directory and sparse5 ONNX must exist.")
    if args.online_baseline:
        args.online_baseline = args.online_baseline.resolve()
    if args.archive_root:
        args.archive_root = args.archive_root.resolve()
        missing = [
            x["case"]
            for x in cases
            if not (args.archive_root / x["case"] / "online_reference.npz").is_file()
        ]
        if "plan_b" in args.modes and missing:
            parser.error(f"Online archives missing for: {', '.join(missing)}")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    modes = list(dict.fromkeys(args.modes))
    for mode in modes:
        (args.out / mode).mkdir(parents=True)
    if "plan_b" in modes and args.archive_root is None:
        (args.out / "plan_b_online").mkdir()

    env = os.environ.copy()
    pythonpath = [str(args.legacy_source or REPO / "src")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.setdefault("MUJOCO_GL", "egl")

    jobs = [(case, mode) for case in cases for mode in modes]
    started = time.monotonic()
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(run_case, case, mode, args, env) for case, mode in jobs
        ]
        for job in as_completed(futures):
            item = job.result()
            label = (item["mode"], item["case"])
            results[label] = item
            print(*label, item.get("error", item.get("accepted")), flush=True)

    tasks = [results[mode, case["case"]] for case, mode in jobs]
    totals = {
        mode: summarize_mode([task for task in tasks if task["mode"] == mode])
        for mode in modes
    }
    summary = {
        "wall_time_s": round(time.monotonic() - started, 2),
        "workers": args.workers,
        "collector_source": str(args.legacy_source or REPO / "src"),
        "totals": totals,
        "tasks": tasks,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(totals, indent=2))
    return int(
        any(
            "error" in task or task.get("online_baseline_differences") for task in tasks
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
