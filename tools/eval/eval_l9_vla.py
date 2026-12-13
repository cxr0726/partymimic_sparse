#!/usr/bin/env python3
"""Closed-loop MuJoCo evaluation CLI for non-RTC Lambda0 Sparse5 (id=6) checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from partymimic.evokeypoint.l9.vla_eval import (
    DEFAULT_L9_INSTRUCTION,
    Lambda0Sparse5Client,
    evaluate_l9_episode,
    load_eval_cases,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MANIFESTS = (
    REPO / "manifests/humano_l9_module1_validation.json",
    REPO / "manifests/humano_l9_extended_validation.json",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        help="Layout manifest JSON (repeatable; defaults to the 21 unseen ep2 validation layouts).",
    )
    parser.add_argument("--case", action="append", help="Evaluate specific case name(s).")
    parser.add_argument(
        "--include-ep1", action="store_true", help="Include ep1 cases (default: ep2 only)."
    )
    parser.add_argument("--model", type=Path, required=False, default=None)
    parser.add_argument(
        "--stats",
        type=Path,
        default=REPO / "data_vla/l9_stage3_bundle/stats/humano_l9_ep2_sparse5_100.json",
    )
    parser.add_argument(
        "--openlambda-root", type=Path, default=Path("/home/cxr0726/workspace/openlambda")
    )
    parser.add_argument("--data-root", type=Path, default=REPO / "data/humano_l9")
    parser.add_argument("--onnx", type=Path, default=REPO / "results/humano_a3/sparse5.onnx")
    parser.add_argument("--execute", type=int, default=15, help="Chunk execution horizon (15 or 20).")
    parser.add_argument(
        "--blend",
        type=int,
        default=4,
        help="Cross-chunk cosine/SLERP blend frames (0 disables blending; typical 4..8).",
    )
    parser.add_argument(
        "--ankle-z-min",
        type=float,
        default=0.032,
        help="Minimum commanded ankle Z in meters (0 disables clamping).",
    )
    parser.add_argument("--ode-steps", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=1600)
    parser.add_argument("--early-stop-hold", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--require-fast-linear-attention", action="store_true")
    parser.add_argument("--mock-policy", action="store_true")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--save-trace", action="store_true", help="Save per-step wrist/apple trace.npy.")
    parser.add_argument(
        "--legacy-appearance",
        action="store_true",
        help="Use pre-9787b76 visual appearance (white hands, grey floor, brown table, no shadow).",
    )
    parser.add_argument("--instruction", type=str, default=DEFAULT_L9_INSTRUCTION)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not args.mock_policy and args.model is None:
        parser.error("--model is required unless --mock-policy is set.")

    manifests = list(args.manifest) if args.manifest else list(DEFAULT_MANIFESTS)
    cases = load_eval_cases(
        manifests, selected_cases=args.case, ep2_only=not args.include_ep1
    )
    if not cases:
        raise SystemExit("No matching evaluation cases found.")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    results = []
    with Lambda0Sparse5Client(
        openlambda_root=args.openlambda_root,
        model=args.model,
        stats=args.stats,
        device=args.device,
        dtype=args.dtype,
        ode_steps=args.ode_steps,
        require_fast_linear_attention=args.require_fast_linear_attention,
        mock_policy=args.mock_policy,
    ) as client:
        print(
            f"Worker ready: device={client.info.get('device')} "
            f"fla_fast_path={client.info.get('fla_fast_path')} "
            f"dual_path_id6={client.info.get('dual_path_id6')} "
            f"rtc={client.info.get('rtc')} vram={client.info.get('vram_gb')} GiB",
            flush=True,
        )
        for i, case in enumerate(cases, start=1):
            case_dir = out_dir / case["case"]
            case_dir.mkdir(parents=True, exist_ok=True)
            vid = case_dir / "rollout.mp4" if args.record_video else None
            trace_rows = [] if args.save_trace else None
            rep = evaluate_l9_episode(
                case,
                client,
                data_root=args.data_root,
                onnx=args.onnx,
                execute=args.execute,
                blend=args.blend,
                ankle_z_min=args.ankle_z_min,
                ode_steps=args.ode_steps,
                max_steps=args.max_steps,
                early_stop_hold=args.early_stop_hold,
                instruction=args.instruction,
                video_path=vid,
                seed_base=args.seed + i * 10000,
                trace=trace_rows,
                legacy_appearance=args.legacy_appearance,
            )
            if trace_rows is not None:
                np.save(case_dir / "trace.npy", np.asarray(trace_rows, dtype=np.float64))
            (case_dir / "eval_report.json").write_text(
                json.dumps(rep, indent=2) + "\n", encoding="utf-8"
            )
            results.append(rep)
            m = rep["milestones"]
            print(
                f"[{i:2d}/{len(cases)}] {case['case']:18s} | "
                f"{'SUCCESS' if rep['success'] else rep['termination'].upper():7s} | "
                f"steps={rep['steps_executed']:4d} | bsk_lift={int(m['basket_lifted'])} "
                f"bsk_tbl={int(m['basket_on_table'])} apl_in={int(m['apple_in_basket'])} | "
                f"infer={rep['timing']['mean_infer_ms']:.1f}ms | "
                f"interfoot={rep['physics']['interfoot_peak_200hz_N']:.1f}N",
                flush=True,
            )
        worker_info = dict(client.info)

    n = len(results)
    summary = {
        "worker": worker_info,
        "eval_config": {
            "execute": args.execute,
            "blend": args.blend,
            "ankle_z_min_m": args.ankle_z_min,
            "ode_steps": args.ode_steps,
            "max_steps": args.max_steps,
            "rtc": False,
        },
        "total": n,
        "success": sum(int(r["success"]) for r in results),
        "success_rate": round(sum(int(r["success"]) for r in results) / n, 4),
        "fell": sum(int(r["fell"]) for r in results),
        "milestones": {
            "basket_lifted": sum(int(r["milestones"]["basket_lifted"]) for r in results),
            "basket_on_table": sum(int(r["milestones"]["basket_on_table"]) for r in results),
            "apple_lifted": sum(int(r["milestones"]["apple_lifted"]) for r in results),
            "apple_in_basket": sum(int(r["milestones"]["apple_in_basket"]) for r in results),
        },
        "mean_infer_ms": round(
            sum(r["timing"]["mean_infer_ms"] for r in results) / n, 2
        ),
        "wall_time_s": round(time.monotonic() - t0, 2),
        "cases": results,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "cases"},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
