"""Publish the audited Pick-and-Hold 480 release to a new, movable directory.

From PartyMimic run .venv/bin/python tools/data/publish_pick_hold.py after
archiving the original collection in results/pick_and_hold_480_source.
Only the two directories under the output root are required for training.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ID = "pick_and_hold_sparse5"
DATA = "pick_hold_480"
GROUP = "pick_hold_480_t2_v1_l9_v2_p0_p1a"
T2 = "huscale_t2_sparse5"
P0 = "humano_l9_ep2_sparse5_v2_p0_100"
P1A = "humano_l9_ep2_sparse5_v2_p1a_100"

# This release pins the exact split, source digests, old T2 + L9 fit and the
# +20 raw-row audit. A new collection needs its own audit and provenance.
AUDIT_SHA = "bfb34878e7bee50da8050b6eb9af49704e8b8421be0552da8c00cfd51253d5ca"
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


def calibration(stats, train, audit, legacy):
    counts = audit["training_counts"]
    episodes = {**legacy["training_episodes"], **stats["training_episodes"]}
    reps = [r["episode_index"] for r in train if r["episode_index"] % 3 == 0]
    if (
        audit["include_entry"]
        or audit["pick_start_offset_from_walk_ticks"] != 20
        or any(r["training_start"] != r["walk_ticks"] + 20 for r in train)
        or episodes[ID] != [r["episode_index"] for r in train]
        or len(reps) != counts[ID]["episodes"]
        or any(len(episodes[k]) != counts[k]["episodes"] for k in (T2, P0, P1A))
    ):
        raise ValueError("Expected the audited +20 training split")
    for label, original in (("pick_only", stats), ("legacy", legacy)):
        if any(
            audit["transforms"][label][k] != original[k] for k in ("proprio", "action")
        ):
            raise ValueError(f"Audit does not reproduce {label}")
    return {
        **stats,
        **audit["transforms"]["pooled"],
        "normalization_group": GROUP,
        "training_episodes": episodes,
        "calibration": {
            "transform": "pooled",
            "audit_sha256": AUDIT_SHA,
            "legacy_stats_sha256": LEGACY_SHA,
            "pick_start_offset_from_walk_ticks": 20,
            "pick_representative_episodes": reps,
            "training_counts": counts,
            "pooled_rows": {
                k: sum(v[k] for v in counts.values()) for k in ("proprio", "action")
            },
            "fit_rule": audit["fit_rule"],
        },
    }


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
            # Materialize MP4s, even if their input paths are relative symlinks.
            shutil.copyfile(path, dest)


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
    stats = calibration(
        files[f"stats/{ID}.json"], files[f"train/{ID}.json"]["datalist"], audit, legacy
    )
    stats_path = bundle / "stats" / f"{ID}.json"
    dump(stats_path, stats)
    info = json.loads((raw / "meta/info.json").read_text())
    info.update(
        normalization_group=GROUP,
        normalization_sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),
    )
    dump(dataset / "meta/info.json", info)
    for name in ("tasks.jsonl", "episodes.jsonl"):
        shutil.copyfile(raw / "meta" / name, dataset / "meta" / name)
    dump(
        dataset / "meta/normalization_audit.json",
        {
            "normalization_group": GROUP,
            "audit_sha256": AUDIT_SHA,
            "training_counts": audit["training_counts"],
            "indices_zero_based": audit["indices_zero_based"],
            "diagnostics": audit["diagnostics"]["pooled"],
        },
    )
    for split in ("train", "validation"):
        name = f"{split}/{ID}.json"
        meta = files[name]
        meta["root_path"] = DATA
        dump(bundle / name, meta)
        copy_rows(source, dataset, meta["datalist"])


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
        default=Path("results/pick_and_hold_480_review/normalization_audit.json"),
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
