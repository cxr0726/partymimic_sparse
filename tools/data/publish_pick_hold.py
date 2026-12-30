"""Publish the audited Pick-and-Hold 480 release to a new, movable directory.

From PartyMimic run .venv/bin/python tools/data/publish_pick_hold.py after
archiving the original collection in results/pick_and_hold_480_source.
Only the two directories under the output root are required for training.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .pick_hold_clock import supervision
else:
    from pick_hold_clock import supervision

ID = "pick_and_hold_sparse5"
DATA = "pick_hold_480"
GROUP = "pick_hold_480_reset0_t2_v1_l9_v2_p0_p1a"
T2 = "huscale_t2_sparse5"
P0 = "humano_l9_ep2_sparse5_v2_p0_100"
P1A = "humano_l9_ep2_sparse5_v2_p1a_100"

# This release pins the exact split, source digests, old T2 + L9 fit and the
# reset-to-hold raw-row audit. A new collection needs its own audit and provenance.
AUDIT_SHA = "23db7118186b2edd2f26794778e8a4057d1b74aa03428d8ed3c736135a677f0e"
LEGACY_SHA = "e9cef89e7e6790c97ffd2c47709b4f441a886d62e080438783508f51dbe39dfc"
SOURCE = {
    "manifest.json": "0017af3347fbe320441224226b5b7af8a83e849f60c46f67f0c29959691b9e15",
    f"train/{ID}.json": "fd60dca6212e270a85cf6f43b78206f858ae6c4ec873beeab5fe94b6b9ef1c53",
    f"validation/{ID}.json": "67786c3668c34c22dce67755f925a939d9e9ee6788c7e1c920d35cc41ec4d3f1",
    f"stats/{ID}.json": "0894ebf54655bca328f59756bd35fa2764d14462716858d33651339fa0653f88",
}


def read_pinned(path, expected):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Wrong input for this release: {path}")
    return json.loads(content)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def expand_ankle_scale(action, bounds):
    """Select minimum whole multiples using only reset-to-hold training rows.

    The normalizer uses (x-q01)/scale-1. Keep its center fixed, preserving
    the observed quantiles separately. No reference values are clipped.
    """
    axes = [40, 41, 49, 50]
    limit = 2.5
    raw = {k: [action[k][i] for i in axes] for k in ("q01", "q99", "scale", "location")}
    factors = []
    for i in axes:
        center, scale = action["location"][i], action["scale"][i]
        peak = max(abs(bounds[k][i] - center) for k in ("min", "max"))
        factor = max(1, math.ceil(peak / (limit * scale)))
        delta = scale * (factor - 1)
        action["q01"][i] -= delta
        action["q99"][i] += delta
        action["scale"][i] *= factor
        factors.append(factor)
    return {"indices": axes, "target_max_abs": limit, "factors": factors, "raw": raw}


def calibration(stats, train, audit, legacy):
    counts = audit["training_counts"]
    episodes = {**legacy["training_episodes"], **stats["training_episodes"]}
    reps = [r["episode_index"] for r in train if r["episode_index"] % 3 == 0]
    if (
        not audit.get("from_reset")
        or audit["pick_start_tick"] != 0
        or any(r["training_start"] != 0 for r in train)
        or episodes[ID] != [r["episode_index"] for r in train]
        or len(reps) != counts[ID]["episodes"]
        or any(len(episodes[k]) != counts[k]["episodes"] for k in (T2, P0, P1A))
        or any(audit["published_max_abs_difference"]["published_pick_plus20"].values())
        or any(
            audit["transforms"]["legacy"][k] != legacy[k] for k in ("proprio", "action")
        )
    ):
        raise ValueError(
            "Expected audited reset-to-hold training split and historical transforms"
        )
    pooled = deepcopy(audit["transforms"]["pooled"])
    policy = expand_ankle_scale(
        pooled["action"], audit["pick_train_bounds_by_dim"]["action"]
    )
    return {
        **stats,
        **pooled,
        "normalization_group": GROUP,
        "valid_action_rows": counts[ID]["action"],
        "valid_proprio_rows": counts[ID]["proprio"],
        "training_episodes": episodes,
        "calibration": {
            "transform": "pooled",
            "audit_sha256": AUDIT_SHA,
            "legacy_stats_sha256": LEGACY_SHA,
            "pick_training_start": 0,
            "ankle_scale_policy": policy,
            "pick_representative_episodes": reps,
            "training_counts": counts,
            "pooled_rows": {
                k: sum(v[k] for v in counts.values()) for k in ("proprio", "action")
            },
            "fit_rule": audit["fit_rule"],
        },
    }


def retime(table, row):
    """The physical data and timeline stay byte-identical at array level."""
    stop, starts, mask, stages = supervision(
        row["length"], row["walk_ticks"], row["reach"], row["close"], row["ready"]
    )
    if row["training_length"] != stop or not np.array_equal(
        table["meta.stage_id"].to_numpy(), stages
    ):
        raise ValueError(f"Changed source timeline: {row['case']}")
    row.update(training_start=0, valid_sample_indices=starts, repair_spans=[[0, stop]])
    index = table.schema.get_field_index("meta.valid_mask")
    if index < 0:
        raise ValueError("Missing source mask")
    return table.set_column(
        index,
        "meta.valid_mask",
        pa.FixedSizeListArray.from_arrays(pa.array(mask.ravel()), mask.shape[1]),
    )


def copy_rows(source, dataset, rows):
    for row in rows:
        for field in ("parquet", "video"):
            rel = Path(row[field])
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe dataset path: {rel}")
            path = (source / "sparse5" / rel).resolve(strict=True)
            if not path.is_relative_to(source):
                raise ValueError(f"File outside source tree: {path}")
            dest = dataset / rel
            dest.parent.mkdir(exist_ok=True, parents=True)
            if field == "video":
                shutil.copyfile(path, dest)
            else:
                if (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    != row["parquet_sha256"]
                ):
                    raise ValueError(f"Changed source {path}")
                table = retime(pq.read_table(path, use_threads=False), row)
                pq.write_table(table, dest, compression="zstd")
                row["parquet_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()


def build(source, audit, legacy, stage):
    raw = source / "sparse5"
    dataset = stage / DATA
    bundle = stage / f"{DATA}_bundle"
    files = {
        name: read_pinned(raw / "bundle" / name, sha) for name, sha in SOURCE.items()
    }
    manifest = files["manifest.json"]
    manifest["datasets"][ID]["normalization_group"] = GROUP
    dump(bundle / "manifest.json", manifest)
    rows = []
    for split in ("train", "validation"):
        name = f"{split}/{ID}.json"
        meta = files[name]
        meta["root_path"] = DATA
        copy_rows(source, dataset, meta["datalist"])
        rows.extend(meta["datalist"])
        dump(bundle / name, meta)
    stats = calibration(
        files[f"stats/{ID}.json"], files[f"train/{ID}.json"]["datalist"], audit, legacy
    )
    stats_path = bundle / "stats" / f"{ID}.json"
    dump(stats_path, stats)
    info = json.loads((raw / "meta/info.json").read_text())
    info.update(
        normalization_group=GROUP,
        normalization_sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),
        entry_settle_ticks=0,
        training_start=0,
        training_starts=stats["valid_proprio_rows"],
        training_action_rows=stats["valid_action_rows"],
    )
    dump(dataset / "meta/info.json", info)
    shutil.copyfile(raw / "meta/tasks.jsonl", dataset / "meta/tasks.jsonl")
    with (dataset / "meta/episodes.jsonl").open("w") as stream:
        for row in sorted(rows, key=lambda r: r["episode_index"]):
            print(json.dumps(row, allow_nan=False), file=stream)
    # Rescaling around the original center simply divides each absolute
    # z-score by the same factor. Keep raw quantiles for reproducibility.
    policy = stats["calibration"]["ankle_scale_policy"]
    diagnostics = audit["diagnostics"]["pooled"]
    effective = {}
    for split in ("train", "validation"):
        key = f"pick_{split}_max_abs_by_dim"
        effective[key] = deepcopy(diagnostics[key])
        for i, factor in zip(policy["indices"], policy["factors"], strict=True):
            effective[key]["action"][i] /= factor
    dump(
        dataset / "meta/normalization_audit.json",
        {
            "normalization_group": GROUP,
            "audit_sha256": AUDIT_SHA,
            "training_counts": audit["training_counts"],
            "indices_zero_based": audit["indices_zero_based"],
            "raw_pooled_diagnostics": diagnostics,
            "ankle_scale_policy": policy,
            "diagnostics": effective,
        },
    )


def publish(source, audit_path, legacy_path, output, openlambda_python):
    source = source.resolve(strict=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(source):
        raise ValueError("Publish outside the archived source tree")
    audit = read_pinned(audit_path, AUDIT_SHA)
    legacy = read_pinned(legacy_path, LEGACY_SHA)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".publish-pick-") as temp:
        stage = Path(temp) / "release"
        build(source, audit, legacy, stage)
        subprocess.run(
            [
                openlambda_python,
                Path(__file__).with_name("verify_pick_hold.py"),
                "--root",
                stage,
                "--source",
                source,
            ],
            check=True,
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    print(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("results/pick_and_hold_480_source")
    )
    parser.add_argument(
        "--audit-path",
        type=Path,
        default=Path("results/pick_and_hold_480_review/normalization_reset.json"),
    )
    parser.add_argument(
        "--legacy-path",
        type=Path,
        default=Path(f"data_vla/t2_v1/t2_120_l9norm_bundle/stats/{T2}.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data_vla/pick_and_hold_480")
    )
    parser.add_argument(
        "--openlambda-python", type=Path, default=Path("../openlambda/.venv/bin/python")
    )
    publish(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
