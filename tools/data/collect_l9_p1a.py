#!/usr/bin/env python3
"""Generate paired tabletop clips with independently shifted apples and baskets."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents-from-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/humano_l9"))
    parser.add_argument(
        "--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx")
    )
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--parents", type=int, default=50)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-attempts", type=int, default=8)
    args = parser.parse_args()
    runs = json.loads(args.parents_from_summary.read_text())["accepted_run_dirs"]
    if len({Path(p).name for p in runs}) != len(runs):
        parser.error("Parent cases must be unique")
    if not 0 < args.parents <= len(runs) or args.workers < 1 or args.max_attempts < 2:
        parser.error("Check --parents, --workers and --max-attempts")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    os.environ.setdefault("MUJOCO_GL", "egl")
    from partymimic.evokeypoint.l9.p1a import APPLE_RANGE, BASKET_RANGE, collect_pair
    from partymimic.evokeypoint.l9.tabletop import TABLETOP_MODE

    order = np.random.default_rng(args.seed).permutation(len(runs)).tolist()
    worker = partial(
        collect_pair,
        out=args.out,
        data_root=args.data_root,
        onnx=args.onnx,
        seed=args.seed,
        max_attempts=args.max_attempts,
    )
    accepted, cases = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while order and len(accepted) < 2 * args.parents:
            deficit = args.parents - len(accepted) // 2
            batch, order = order[:deficit], order[deficit:]
            futures = {pool.submit(worker, runs[i], i): i for i in batch}
            results = {}
            for future in as_completed(futures):
                rec = future.result()
                results[futures[future]] = rec
                print(
                    f"[{time.monotonic() - started:.1f}s] {rec['parent']} "
                    f"paired={bool(rec['accepted_run_dirs'])} "
                    f"trials={[x['reason'] for x in rec['attempts']]}",
                    flush=True,
                )
                (args.out / (rec["parent"] + ".json")).write_text(
                    json.dumps(rec, indent=2) + "\n"
                )
            for i in batch:
                cases.append(results[i])
                accepted.extend(results[i]["accepted_run_dirs"])
    trials = Counter(a["reason"] for c in cases for a in c["attempts"])
    summary = {
        "mode": TABLETOP_MODE,
        "apple_shift_range_m": APPLE_RANGE,
        "basket_shift_range_m": BASKET_RANGE,
        "parents_from_summary": str(args.parents_from_summary.resolve()),
        "seed": args.seed,
        "workers": args.workers,
        "max_attempts_per_parent": args.max_attempts,
        "target": args.parents * 2,
        "parents_tried": len(cases),
        "parents_paired": len(accepted) // 2,
        "attempted": sum(trials.values()),
        "physical_successes": trials["ok"],
        "outcomes": dict(trials),
        "pre_simulation_rejections": dict(
            sum((Counter(c["filtered"]) for c in cases), Counter())
        ),
        "accepted_count": len(accepted),
        "wall_time_s": round(time.monotonic() - started, 2),
        "accepted_run_dirs": accepted,
        "families": cases,
    }
    (args.out / "collection_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("families", "accepted_run_dirs")
            }
        )
    )
    return int(len(accepted) != 2 * args.parents)


if __name__ == "__main__":
    raise SystemExit(main())
