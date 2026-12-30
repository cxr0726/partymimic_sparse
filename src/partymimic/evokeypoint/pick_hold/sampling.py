"""Reproducible proposals for single-target pick-and-hold. SI units in CSV."""

import argparse
import csv
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from .plan import Layout
from .scene import ASSETS, TABLE_SIZE


def _sample_pair(rng, asset, *, gap_range=None, right_range=(0.05, 0.25)):
    """Sample a reset and a nominal station on the robot's forward axis.

    The object is fixed in world coordinates throughout. Only the station must
    be reachable with planted feet. The actual arrival still needs measuring.
    """
    yaw_limit = {"apple": 180, "can": 180, "milk": 12, "bottle": 15}[asset]
    for _ in range(1000):
        goal = rng.uniform(0.21, 0.25)
        gap = rng.uniform(*gap_range) if gap_range is not None else goal
        y = rng.uniform(-0.08, 0.08)
        heading = np.deg2rad(rng.uniform(-3, 3))
        depth = rng.uniform(0.10, 0.14)
        right = rng.uniform(*right_range)
        lateral = y + (gap + depth) * np.tan(heading) - right / np.cos(heading)
        yaw = np.deg2rad(rng.uniform(-yaw_limit, yaw_limit))
        # Reserve 6 cm on each side for the target footprint.
        goal_y = y + (gap - goal) * np.tan(heading)
        if abs(lateral) + 0.06 > TABLE_SIZE[1] / 2 or abs(goal_y) > 0.08:
            continue
        reset = Layout(
            asset,
            depth=depth,
            lateral=lateral,
            gap=gap,
            pelvis_y=y,
            heading=heading,
            yaw=yaw,
        )
        station = replace(reset, gap=goal, pelvis_y=goal_y)
        if 0.305 <= station.relative()[0] <= 0.37:
            return reset, station
    raise RuntimeError(
        f"Cannot sample a feasible {asset} layout within the supplied bounds"
    )


def sample_layouts(count, seed=20261229):
    """Planted resets only, in the same seeded order as the pick CLI."""
    if count <= 0:
        raise ValueError("Expected a positive layout count")
    rng = np.random.default_rng(seed)
    for i in range(count):
        reset, _ = _sample_pair(rng, ASSETS[i % len(ASSETS)])
        yield reset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=480)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, [field.name for field in fields(Layout)])
        writer.writeheader()
        writer.writerows(
            asdict(layout) for layout in sample_layouts(args.count, args.seed)
        )


if __name__ == "__main__":
    main()
