"""Publish only the program entry, S0 preview and layout for 24 validation cases."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from partymimic.evokeypoint.pick_hold.plan import Layout

DATASET = "pick_and_hold_sparse5"
LOOKAHEAD = 10


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def prefix(source, row, output):
    case = row["case"]
    if not case or Path(case).name != case or case in (".", ".."):
        raise ValueError(f"Invalid case name: {case}")
    folder = source / "episodes" / case
    report = read(folder / "report.json")
    file = folder / "pick_hold.npz"
    layout = Layout(**report["layout"])
    start = row["training_start"]
    stop = start + LOOKAHEAD
    if not (
        report["accepted"]
        and report["proposal"]["proposal_id"] == case
        and report["proposal"]["group"] == row["group"]
        and layout.asset == row["asset"]
        and digest(file) == report["source_npz_sha256"] == row["source_npz_sha256"]
        and row["split"] == "validation"
        and row["seed"] == 0
        and row["valid_sample_indices"][0] == start
        and start == row["walk_ticks"] + 20
        and row["reach"] == start + 28
    ):
        raise ValueError(f"Inconsistent physical source: {case}")
    dest = output / f"{case}.npz"
    with np.load(file, allow_pickle=False) as data:
        if not (
            int(data["walk_ticks"]) == row["walk_ticks"]
            and int(data["reach"]) == row["reach"] > stop
            and not np.any(data["hand"][:stop])
        ):
            raise ValueError(f"Entry includes a grasp or an incorrect walk: {case}")
        # Keep only the commands consumed by the last S0 window. No teacher
        # continuation, future images, object trajectory or grip time is stored.
        np.savez_compressed(
            dest,
            initial=data["initial"],
            commands=data["cmd"][:stop],
            hands=data["hand"][:stop],
            locked_q=data["witness"][start:stop],
            expected_entry_qpos=data["pre"][start],
        )
    return {
        "case": case,
        "asset": layout.asset,
        "group": row["group"],
        "height": layout.height,
        "object_xy": layout.object_xy().tolist(),
        "yaw": layout.yaw,
        "source_episode_index": row["source_episode_index"],
        "episode_index": row["episode_index"],
        "walk_ticks": row["walk_ticks"],
        "training_start": start,
        "instruction": row["tasks"][0],
        "source_npz_sha256": row["source_npz_sha256"],
        "prefix_sha256": digest(dest),
    }


def publish(source, root):
    bundle = root / "pick_hold_480_bundle"
    validation = read(bundle / "validation" / f"{DATASET}.json")["datalist"]
    training = read(bundle / "train" / f"{DATASET}.json")["datalist"]
    ids = {row["source_episode_index"] for row in validation}
    chosen = [row for row in validation if row["seed"] == 0]
    groups = Counter((row["asset"], row["group"]) for row in chosen)
    if (
        len(ids) != 24
        or len(chosen) != 24
        or len(groups) != 8
        or set(groups.values()) != {3}
        or {r["source_episode_index"] for r in chosen} != ids
        or ids.intersection(row["source_episode_index"] for row in training)
    ):
        raise ValueError("Expected 24 independent, stratified validation sources")
    # Round-robin by stratum so --limit 8 contains all four objects at both distances.
    chosen.sort(key=lambda row: row["source_episode_index"])
    strata = {group: [] for group in sorted(groups)}
    for row in chosen:
        strata[row["asset"], row["group"]].append(row)
    ordered = [row for batch in zip(*strata.values(), strict=True) for row in batch]
    dest = root / "pick_hold_480/meta/eval"
    with TemporaryDirectory(dir=dest.parent, prefix=".entry-") as work:
        out = Path(work) / "eval"
        out.mkdir()
        cases = [prefix(source, row, out) for row in ordered]
        manifest = {
            "dataset_name": DATASET,
            "lookahead": LOOKAHEAD,
            "entry_offset": 20,
            "cases": cases,
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        if dest.exists():
            if not (
                read(dest / "manifest.json") == manifest
                and all(
                    digest(dest / (r["case"] + ".npz")) == r["prefix_sha256"]
                    for r in cases
                )
            ):
                raise ValueError(f"Refusing to replace mismatched entries at {dest}")
        else:
            out.rename(dest)
    print(f"Verified {len(cases)} S0 entries at {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("results/pick_and_hold_480_source")
    )
    parser.add_argument("--root", type=Path, default=Path("data_vla/pick_and_hold_480"))
    args = parser.parse_args()
    publish(args.source, args.root)
