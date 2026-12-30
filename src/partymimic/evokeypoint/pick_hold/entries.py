"""Disjoint scene resets for Pick-and-Hold evaluation from the very first tick."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .scene import ASSETS, TABLE_SIZE

DATASET = "pick_and_hold_sparse5"
NORMALIZATION = "pick_hold_480_reset0_t2_v1_l9_v2_p0_p1a"
PANEL = Path(__file__).resolve().parents[4] / "manifests/pick_hold_eval.json"
EDGE = -TABLE_SIZE[0] / 2


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def layout_key(layout):
    """Use geometric inputs, independent of episode IDs, names and visual seeds."""
    keys = ("height", "depth", "lateral", "gap", "pelvis_y", "heading", "yaw")
    values = np.asarray([layout[k] for k in keys], dtype=float)
    require(values.shape == (7,) and np.isfinite(values).all(), "Invalid layout")
    return (layout["asset"], *values.round(9))


def check_split(rows, split, count):
    sources = {}
    seeds = set()
    for row in rows:
        source = row["source_episode_index"]
        view = (source, row["seed"])
        key = layout_key(row["layout"])
        require(
            row["split"] == split
            and row["asset"] == key[0]
            and row["training_start"] == 0
            and row["training_length"] == row["ready"] + 50
            and row["valid_sample_indices"] == list(range(row["training_length"] - 4))
            and sources.setdefault(source, key) == key
            and view not in seeds,
            f"Invalid reset-to-hold sample in {split}: {source}",
        )
        seeds.add(view)
    require(
        len(sources) == count
        and len(set(sources.values())) == count
        and set(Counter(source for source, _ in seeds).values()) == {3},
        f"Expected {count} physical layouts with three appearances in {split}",
    )
    return sources


def valid_spawn(case):
    """Reconstruct geometric metadata from the actual scene and pelvis reset."""
    layout = case["layout"]
    spawn = np.asarray(case["spawn"], dtype=float)
    xy = np.asarray(case["object_xy"], dtype=float)
    if spawn.shape != (7,) or xy.shape != (2,) or not np.isfinite(spawn).all():
        return False
    h = layout["heading"]
    dx, dy = xy - spawn[:2]
    right = dx * np.sin(h) - dy * np.cos(h)
    low, high = (0.21, 0.25) if case["group"] == "near" else (0.25, 0.60)
    return (
        low <= case["gap"] <= high
        and np.isclose(right, case["right"], atol=1e-8, rtol=0)
        and np.allclose(
            xy, [EDGE + layout["depth"], layout["lateral"]], atol=1e-8, rtol=0
        )
        and np.allclose(
            spawn[:2], [EDGE - layout["gap"], layout["pelvis_y"]], atol=1e-8, rtol=0
        )
        and np.allclose(
            spawn[3:], [np.cos(h / 2), 0, 0, np.sin(h / 2)], atol=1e-8, rtol=0
        )
    )


def check_panel(panel, used, instructions):
    cases = panel["cases"]
    joints = np.asarray(panel["ready_joints"], dtype=float)
    require(
        panel["dataset_name"] == DATASET
        and panel["training_start"] == 0
        and panel["max_steps"] == 650
        and joints.shape == (29,)
        and np.isfinite(joints).all(),
        "Unexpected Pick-and-Hold reset protocol",
    )
    groups = Counter(c["group"] for c in cases)
    assets = Counter(c["asset"] for c in cases)
    pairs = Counter((c["asset"], c["group"]) for c in cases)
    require(
        groups == {"near": 25, "far": 25}
        and set(assets) == set(ASSETS)
        and all(
            assets[a] in (12, 13) and pairs[a, g] in (6, 7)
            for a in ASSETS
            for g in groups
        )
        and len({c["case"] for c in cases}) == len(cases)
        and len({c["seed_base"] for c in cases}) == len(cases),
        "Expected 50 distinct, balanced evaluation layouts",
    )
    seen = set(used)
    for c in cases:
        name = c["case"]
        layout = c["layout"]
        key = layout_key(layout)
        require(key not in seen, f"Duplicate or dataset layout: {name}")
        seen.add(key)
        require(
            name
            and Path(name).name == name
            and name not in {"inputs", "summary", "worker"}
            and type(c["seed_base"]) is int
            and c["seed_base"] >= 0
            and c["training_start"] == 0
            and (c["asset"], c["instruction"]) in instructions
            and all(c[k] == layout[k] for k in ("height", "gap", "asset", "yaw"))
            and valid_spawn(c),
            f"Invalid reset for {name}",
        )
    return [{**case, "ready_joints": panel["ready_joints"]} for case in cases]


def load_panel(root, bundle):
    """Validate calibration and prevent physical overlap with either offline split."""
    train, val = (
        read(bundle / split / f"{DATASET}.json")["datalist"]
        for split in ("train", "validation")
    )
    training = check_split(train, "train", 456)
    validation = check_split(val, "validation", 24)
    used = set(training.values()) | set(validation.values())
    require(
        not training.keys() & validation.keys()
        and len(used) == 480
        and len({row["episode_index"] for row in train + val}) == 1440,
        "Unexpected or overlapping physical split",
    )
    stats = bundle / "stats" / f"{DATASET}.json"
    meta = read(stats)
    require(
        meta["dataset_name"] == DATASET
        and meta["action_space"] == "robot_partymimic_sparse5"
        and meta["normalization_group"] == NORMALIZATION
        and meta["calibration"]["pick_training_start"] == 0
        and meta["calibration"]["ankle_scale_policy"]["factors"] == [1, 1, 4, 1]
        and meta["coordinate_contract"] == "sparse5_chunk_xy_quotient_v1"
        and meta["normalization_contract"] == "quantile_q01_q99_v1"
        and meta["training_episodes"][DATASET] == [r["episode_index"] for r in train]
        and meta == read(root / "pick_hold_480_bundle/stats" / stats.name),
        "Expected the published three-dataset reset normalization",
    )
    for key, width in (("action", 53), ("proprio", 46)):
        lo, scale = [np.asarray(meta[key][k], dtype=float) for k in ("q01", "scale")]
        require(
            lo.shape == scale.shape == (width,)
            and np.isfinite([lo, scale]).all()
            and np.all(scale > 0),
            f"Invalid {key} normalization",
        )
    instructions = {(r["asset"], r["tasks"][0]) for r in train}
    return check_panel(read(PANEL), used, instructions), stats
