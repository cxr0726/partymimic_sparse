"""Reproducible train-only full episodes and post-placement P1-A evaluations."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from statistics import median

from .vla_eval import DEFAULT_L9_INSTRUCTION, evaluate_l9_episode

LIMITS = {"full": 1600, "p1a": 450}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_panel(bundle: Path, layouts: Path, seed=297, full_count=50, clip_count=25):
    """Use the saved training split, never the first N layouts or validation rows."""
    manifest = read(bundle / "manifest.json")
    excluded = set(manifest["validation_parents"])
    cases = {c["case"]: c for c in read(layouts)}
    full, clips, stats = {}, {}, {}
    for path in sorted((bundle / "train").glob("*.json")):
        meta = read(path)
        name = meta["dataset_name"]
        rows = meta["datalist"]
        ids = sorted(r["episode_index"] for r in rows)
        if ids != sorted(manifest["datasets"][name]["train"]) or len(ids) != len(set(ids)):
            raise ValueError(f"Train split mismatch: {name}")
        stat = (path.parent / meta["normalization_path"]).resolve()
        if stat.parent != (bundle / "stats").resolve():
            raise ValueError(f"Stats must be inside this checkpoint: {stat}")
        stats[name] = stat
        for row in rows:
            if not row["case"] or Path(row["case"]).name != row["case"]:
                raise ValueError("Invalid episode name")
            pair = row.get("p1a")
            parent = pair["parent_case"] if pair else row["case"]
            if parent in excluded or parent not in cases or row["source_episode_index"] != 2:
                raise ValueError(f"Unexpected training layout: {parent}")
            if row["tasks"] != [DEFAULT_L9_INSTRUCTION]:
                raise ValueError(f"Unexpected task: {row['tasks']}")
            if pair:
                clips.setdefault(parent, []).append(row)
            else:
                full[parent] = row

    if len(stats) != 2 or not clips.keys() <= full.keys():
        raise ValueError("Expected full + paired P1-A train data with matching parents")
    if len(full) + sum(map(len, clips.values())) != sum(
        len(d["train"]) for d in manifest["datasets"].values()
    ):
        raise ValueError("Duplicate or missing train rows")
    a, b = map(read, stats.values())
    for key in ("action", "proprio", "training_episodes", "normalization_group"):
        if a[key] != b[key]:
            raise ValueError(f"Inconsistent normalization: {key}")
    for name, split in manifest["datasets"].items():
        if sorted(a["training_episodes"][name]) != sorted(split["train"]):
            raise ValueError("Stats do not match the training split")
    rng = random.Random(seed)
    chosen = [full[k] for k in rng.sample(sorted(full), full_count)]
    # One random variant per randomly selected parent avoids duplicate initial poses.
    for parent in rng.sample(sorted(clips), clip_count):
        chosen.append(rng.choice(sorted(clips[parent], key=lambda row: row["case"])))

    panel = []
    for i, row in enumerate(chosen, 1):
        pair = row.get("p1a")
        parent = pair["parent_case"] if pair else row["case"]
        case = dict(cases[parent], case=row["case"])
        case.pop("t0_visibility", None)
        if pair:
            case["p1a"] = {
                key: pair[key] for key in ("parent_case", "parent_frame", "apple_delta_table_xy_m")
            }
            case["apple_offset_xy"] = [
                x + dx
                for x, dx in zip(case["apple_offset_xy"], pair["apple_delta_table_xy_m"], strict=True)
            ]
        group = "p1a" if pair else "full"
        panel.append({"case": case, "group": group, "seed_base": i * 10000, "max_steps": LIMITS[group]})
    if len({p["case"]["case"] for p in panel}) != len(panel):
        raise ValueError("Duplicate case in eval panel")
    return panel, next(iter(stats.values()))


def progress(i, n, report):
    m = report["milestones"]
    status = "SUCCESS" if report["success"] else report["termination"].upper()
    lift = "-" if report["group"] == "p1a" else int(m["basket_lifted"])
    events = report["hand_events"]
    closes = events["right_close"]
    gap = events["open_to_close_frames"]
    return (
        f"[{i:2d}/{n}] {report['case']:20s} | {status:9s} | "
        f"steps={report['steps_executed']:4d} | bsk_lift={lift} "
        f"bsk_tbl={int(m['basket_on_table'])} apl_in={int(m['apple_in_basket'])} | "
        f"infer={report['timing']['mean_infer_ms']:.1f}ms | "
        f"interfoot={report['physics']['interfoot_peak_200hz_N']:.1f}N | "
        f"apl_lift={int(m['apple_lifted'])} | {report['group']} "
        f"close={closes[0] if closes else '-'} gap={gap if gap is not None else '-'}"
    )


def run_panel(panel, directory, client, root, onnx, log):
    """Cache only complete episodes. A worker/asset error is not a failed rollout."""
    results = []
    for i, item in enumerate(panel, 1):
        case = item["case"]
        target = directory / (case["case"] + ".json")
        if target.exists():
            rep = read(target)
        else:
            rep = evaluate_l9_episode(
                case,
                client,
                data_root=root,
                onnx=onnx,
                seed_base=item["seed_base"],
                max_steps=item["max_steps"],
                execute=15,
                blend=4,
                ode_steps=10,
            )
            rep.update(group=item["group"], seed_base=item["seed_base"])
            save(target, rep)
            log(progress(i, len(panel), rep))
        results.append(rep)

    summary = {}
    for group in LIMITS:
        rows = [r for r in results if r["group"] == group]
        wins = sum(r["success"] for r in rows)
        events = [r["hand_events"] for r in rows]
        intervals = [
            (e["right_close"][0] if e["right_close"] else None)
            if group == "p1a"
            else e["open_to_close_frames"]
            for e in events
        ]
        frames = [f for f in intervals if f is not None]
        summary[group] = {
            "count": len(rows),
            "success": wins,
            "rate": wins / len(rows),
            "apple_lifted": sum(r["milestones"]["apple_lifted"] for r in rows),
            "fell": sum(r["fell"] for r in rows),
            "close_from": "clip_start" if group == "p1a" else "basket_open_after_lift",
            "close_count": len(frames),
            "median_frames_to_close": median(frames) if frames else None,
            "wall_time_s": round(sum(r["timing"]["wall_time_s"] for r in rows), 2),
        }
        log(
            f"{directory.name} train/{group}: {wins}/{len(rows)} ({wins / len(rows):.1%}) "
            f"apple_lift={summary[group]['apple_lifted']} fell={summary[group]['fell']}"
        )
    save(directory / "summary.json", summary)
    return summary
