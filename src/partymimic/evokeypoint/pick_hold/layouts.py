"""Write balanced near and far reset proposals, in metres and radians.

The goal fields describe a planned station, never a second reset. Replay any
walk and the pickup continuously before accepting a training demonstration.
"""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .sampling import _sample_pair
from .scene import ASSETS

FAR_EDGES = tuple(cm / 100 for cm in range(25, 61, 5))
RIGHT_EDGES = np.linspace(0.05, 0.25, 4)


def proposals(per_asset=120, seed=20261230):
    """Split each asset equally and balance 5 cm far bins and right thirds."""
    if per_asset <= 0 or per_asset % 2:
        raise ValueError("per_asset must be a positive even integer")
    half = per_asset // 2
    rng = np.random.default_rng(seed)
    for index, asset in enumerate(ASSETS):
        for group in ("near", "far"):
            for i in range(half):
                # Cycling independently over seven and three bins visits all
                # 21 combinations before repeating. Carry the far remainder
                # across assets so global bin counts also differ by at most one.
                j = (index * half + i) % (len(FAR_EDGES) - 1)
                k = i % (len(RIGHT_EDGES) - 1)
                gap_range = FAR_EDGES[j : j + 2] if group == "far" else None
                reset, station = _sample_pair(
                    rng, asset, gap_range=gap_range, right_range=RIGHT_EDGES[k : k + 2]
                )
                forward, left = reset.relative()
                goal_forward = station.relative()[0]
                yield {
                    "proposal_id": f"{asset}_{group}_{i:02d}",
                    "group": group,
                    **asdict(reset),
                    "goal_gap": station.gap,
                    "goal_pelvis_y": station.pelvis_y,
                    "right": -left,
                    "reset_forward": forward,
                    "goal_forward": goal_forward,
                    "nominal_approach": forward - goal_forward,
                    "appearance_a": 0,
                    "appearance_b": int(rng.integers(1, 1_000_000)),
                    "appearance_c": int(rng.integers(1_000_000, 2_000_000)),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-asset", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = proposals(args.per_asset, args.seed)
    try:
        first = next(rows)
    except ValueError as e:
        parser.error(str(e))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
