"""Generate the fixed 50-case autonomous panel, independent of all 480 sources.

Only initial layout parameters and seeds are exported. There are no teacher
commands, station targets, demonstrations or solved post-walk states.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from partymimic.evokeypoint.pick_hold.layouts import RIGHT_EDGES
from partymimic.evokeypoint.pick_hold.plan import READY, reset_station
from partymimic.evokeypoint.pick_hold.sampling import _sample_pair
from partymimic.evokeypoint.pick_hold.scene import ASSETS, SingleScene

DATASET = "pick_and_hold_sparse5"
NOUN = {"apple": "apple", "can": "can", "milk": "milk carton", "bottle": "bottle"}
SEED = 2026123050


def layouts(seed=SEED):
    """Alternate distance groups. Vary both right-offset third and distance."""
    rng = np.random.default_rng(seed)
    for i in range(25):
        for idx, group in enumerate(("near", "far")):
            asset = ASSETS[(i + idx) % 4]
            third = (i + 2 * idx) % 3
            # Rotate through seven distance bins separately from the four assets.
            dist = (i * 3) % 7
            low = 0.25 + 0.05 * dist
            layout, _ = _sample_pair(
                rng,
                asset,
                gap_range=(low, low + 0.05) if idx else None,
                right_range=RIGHT_EDGES[third : third + 2],
            )
            yield group, layout


def build(root):
    bundle = root / "pick_hold_480_bundle"
    prior = set()
    for split in ("train", "validation"):
        data = json.loads((bundle / split / f"{DATASET}.json").read_text())
        prior.update(json.dumps(r["layout"], sort_keys=True) for r in data["datalist"])
    if len(prior) != 480:
        raise ValueError("Expected 480 distinct original layouts")
    cases = []
    for i, (group, layout) in enumerate(layouts()):
        asset = layout.asset
        key = json.dumps(asdict(layout), sort_keys=True)
        if key in prior:
            raise ValueError("Duplicate layout")
        prior.add(key)
        scene = SingleScene(asset, layout.height, layout.object_xy(), layout.yaw)
        reset_station(scene, layout)
        d = scene.data
        np.testing.assert_array_equal(d.qpos[scene.q_indices], READY)
        if d.time or d.qvel.any():
            raise ValueError("Unexpected simulation before first observation")
        cases.append(
            {
                "case": f"pick_{group}_{asset}_{i // 2:02d}",
                "group": group,
                "asset": asset,
                "height": layout.height,
                "gap": layout.gap,
                "right": float(-layout.relative()[1]),
                "layout": asdict(layout),
                "object_xy": layout.object_xy().tolist(),
                "yaw": layout.yaw,
                "spawn": d.qpos[scene.root_qadr : scene.root_qadr + 7].tolist(),
                "training_start": 0,
                "instruction": f"pick up the {NOUN[asset]} with your right hand and hold it steady",
                "seed_base": 297 + i * 10000,
            }
        )
    return {
        "dataset_name": DATASET,
        "seed": SEED,
        "training_start": 0,
        "max_steps": 650,
        "ready_joints": READY.tolist(),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data_vla/pick_and_hold_480"))
    parser.add_argument(
        "--out", type=Path, default=Path("results/pick_hold_reset0/pick_hold_eval.json")
    )
    args = parser.parse_args()
    result = build(args.root)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Verified 50 independent reset layouts at {args.out}")
