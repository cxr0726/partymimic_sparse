"""Read-only 50 Hz ankle, contact and start audit of the 480 archived teachers.

Run from PartyMimic with .venv/bin/python tools/data/analyze_pick_hold_start.py
The published +20 normalization is read from its immutable offline audit.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "results/pick_and_hold_480_review"
DIMS = [40, 41, 49, 50]


def ankle(poses):
    """Return world R[2,0:2] for both feet. Chunk yaw rebasing preserves row 2."""
    q = poses[:, 4:6, 3:]
    length = np.linalg.norm(q, axis=-1)
    if not np.allclose(length, 1, rtol=0, atol=1e-6):
        raise ValueError("Invalid ankle quaternion")
    w, x, y, z = (q / length[..., None]).transpose(2, 0, 1)
    return np.stack([2 * (x * z - w * y), 2 * (y * z + w * x)], axis=-1).reshape(-1, 4)


def edges(active):
    """First true and first false tick for each contiguous run."""
    change = np.diff(np.r_[0, active, 0])
    return np.flatnonzero(change == 1), np.flatnonzero(change == -1)


def bounds(values):
    a = np.asarray(values)
    return np.stack((a.min(0), np.median(a, axis=0), a.max(0))).tolist()


def ranges(a):
    return {
        "min": a.min(0).tolist(),
        "max": a.max(0).tolist(),
        "p99_abs": np.quantile(abs(a), 0.99, axis=0).tolist(),
        "max_abs": abs(a).max(0).tolist(),
        "max_tilt_deg": np.rad2deg(
            np.arcsin(np.linalg.norm(a.reshape(-1, 2, 2), axis=2).max(0).clip(0, 1))
        ).tolist(),
    }


def analyze(rows, archive, origin, scale):
    phases = defaultdict(list)
    first = defaultdict(list)
    walk_histogram = Counter()
    side = Counter()
    violations = defaultdict(Counter)
    early = Counter()
    time = defaultdict(list)
    totals = Counter()
    for row in rows:
        path = archive / "episodes" / row["case"] / "pick_hold.npz"
        with path.open("rb") as fp:
            if (
                hashlib.file_digest(fp, "sha256").hexdigest()
                != row["source_npz_sha256"]
            ):
                raise ValueError(f"Unexpected teacher: {path}")
        with np.load(path, allow_pickle=False) as f:
            w, r, c, h = [int(f[k]) for k in ("walk_ticks", "reach", "close", "ready")]
            cmd, post = f["cmd"], f["measured"]
            force = f["loads"][:, :, 6:8].mean(1)
            if not (
                int(f["control_hz"]) == 50
                and (w > 0) == (row["group"] == "far")
                and w + 48 == r < c < h < len(cmd) == len(post) == len(force)
            ):
                raise ValueError(f"Unexpected event clock: {path}")
        a, b = ankle(cmd), ankle(post)
        early.update(
            np.flatnonzero((np.abs((a[:20] - origin) / scale) > 3).any(1)).tolist()
        )
        values = np.column_stack((a, b, force))
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite value: {path}")
        walk_histogram[w] += 1
        for t in [0, 10, 12, 15, 19, 20, 25, 26, 30]:
            time[str(t)].append(values[t])
        time["W"].append(values[w])
        time["W+20"].append(values[w + 20])
        spans = {
            "reset_0_20": slice(20),
            "W_W20": slice(w, w + 20),
            "W20_reach": slice(w + 20, r),
            "reach_close": slice(r, c),
            "close_ready": slice(c, h),
            "hold": slice(h, None),
        }
        if w:
            spans["20_W"] = slice(20, w)
            start, end = edges((cmd[:w, 4:, 2] > 0.04).any(1))
            actual, land = edges((post[:w, 4:, 2] > 0.04).any(1))
            off, on = edges((force[:w] < 1).any(1))
            if (
                not len(start)
                or len(actual) != len(start)
                or len(off) == 0
                or min(start[0], actual[0], off[0]) < 2
                or max(end[-1], land[-1], on[-1]) + 2 >= w
            ):
                raise ValueError(f"Expected complete gait events: {path}")
            foot = int(cmd[start[0], 4:, 2].argmax())
            if not foot == post[actual[0], 4:, 2].argmax() == force[off[0]].argmin():
                raise ValueError(f"First foot ambiguous: {path}")
            side["right" if foot else "left"] += 1
            totals["ref_swings"] += len(start)
            totals["unloaded_intervals"] += len(off)
            totals["fewer_unloads_than_swings"] += int(len(off) < len(start))
            for name, ticks in (
                ("cmd_up", start),
                ("cmd_down", end),
                ("post_up", actual),
                ("post_down", land),
                ("unload", off),
                ("reload", on),
            ):
                first[name].append(ticks[0])
                spans[name + "_pm2"] = (ticks[:, None] + np.arange(-2, 3)).ravel()
            for name, data in (("cmd", cmd), ("post", post)):
                first[name + "_pelvis_xy_mm_20"].append(
                    1000 * np.linalg.norm(data[20, 0, :2] - cmd[0, 0, :2])
                )
            first["swing_foot_force_N_20"].append(force[20, foot])
            first["support_foot_force_N_20"].append(force[20, 1 - foot])
        for name, idx in spans.items():
            phases[name].append(values[idx])
        for name, idx in (
            ("from_reset", 0),
            ("from_20", 20),
            ("at_station", w),
            ("published", w + 20),
        ):
            z = np.abs((a[idx : h + 50] - origin) / scale)
            for j, dim in enumerate(DIMS):
                violations[name][str(dim)] += int((z[:, j] > 3).any())
            violations[name]["any"] += int((z > 3).any())
        phases["from_20_to_mask_end"].append(values[20 : h + 50])

    def summary(samples):
        x = np.concatenate(samples)
        return {
            "rows": len(x),
            "cmd": ranges(x[:, :4]),
            "post": ranges(x[:, 4:8]),
            "cmd_max_abs_z_plus20": np.abs((x[:, :4] - origin) / scale).max(0).tolist(),
            "min_force_N": x[:, 8:].min(0).tolist(),
            "max_force_N": x[:, 8:].max(0).tolist(),
            "ticks_any_foot_lt_1N": int((x[:, 8:] < 1).any(1).sum()),
        }

    return {
        "episodes": len(rows),
        "walk_ticks": dict(walk_histogram),
        "first_foot": dict(side),
        "gait_counts": dict(totals),
        "first_step": {k: bounds(v) for k, v in first.items()},
        "events": {k: bounds(v) for k, v in time.items()},
        "reset_tick_sources_abs_z_gt_3_plus20": dict(early),
        "sources_any_abs_z_gt_3_plus20": dict(violations),
        "phase": {k: summary(v) for k, v in phases.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "results/pick_and_hold_480_source"
    )
    parser.add_argument(
        "--audit", type=Path, default=REVIEW / "normalization_audit.json"
    )
    parser.add_argument("--output", type=Path, default=REVIEW / "pick_hold_start.json")
    args = parser.parse_args()
    stats = json.loads(args.audit.read_text())
    if stats["pick_start_offset_from_walk_ticks"] != 20:
        raise ValueError("Expected +20 baseline for counterfactual z scores")
    transform = stats["transforms"]["pooled"]["action"]
    lo, scale = (np.array(transform[k])[DIMS] for k in ("q01", "scale"))
    rows = []
    for split in ("train", "validation"):
        path = args.source / "sparse5/bundle" / split / "pick_and_hold_sparse5.json"
        rows.extend(
            r for r in json.loads(path.read_text())["datalist"] if r["seed"] == 0
        )
    if len({r["case"] for r in rows}) != 480 or Counter(r["group"] for r in rows) != {
        "far": 240,
        "near": 240,
    }:
        raise ValueError("Expected 480 different teachers with 240 far starts")
    result = {
        "fps": 50,
        "zero_based_channels": DIMS,
        "channel_order": ["left_R20", "left_R21", "right_R20", "right_R21"],
        "event_columns": [
            "cmd_40",
            "cmd_41",
            "cmd_49",
            "cmd_50",
            "post_40",
            "post_41",
            "post_49",
            "post_50",
            "left_force_N",
            "right_force_N",
        ],
        "event_and_first_step_rows": ["min", "median", "max"],
        "event_clock": "zero-based. W=walk_ticks. cmd[t] is reference. post[t] is measured after step t, not proprio[t].",
        "gait": "up/down: ankle z crosses 40 mm. unload/reload: mean of four substeps crosses below/back to 1 N. pm2: ±2 ticks per event.",
        "normalization": "Archived pooled +20 scales applied to reference only. Counterfactual, not a from-reset refit.",
        "location": (lo + scale).tolist(),
        "scale": scale.tolist(),
    }
    for group in ("near", "far"):
        result[group] = analyze(
            [r for r in rows if r["group"] == group], args.source, lo + scale, scale
        )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
