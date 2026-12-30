"""Audit a Pick-and-Hold bundle on CPU using the training host's OpenLambda.

    ../openlambda/.venv/bin/python tools/data/verify_pick_hold.py --root ROOT

The original collection and the two-directory portable release are both
accepted. The latter needs no source files. Provide --source to additionally
compare its commands, event boundaries and appearance hashes with the archive.
Checks every label window, group, file digest and one actual RGB-conditioned
sample per video. Exercises entry, closure and the last valid start across
the three appearances of each physical source.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lambda0.data.bundle import verify_bundle
from lambda0.data.domain_handler.sparse5 import (
    Sparse5EpisodeHandler,
    compose_humano46_proprio,
    encode_sparse5_chunk,
)
from lambda0.data.sparse5_recovery import SelectiveTimeline
from lambda0.runtime.paths import metadata_paths


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pixels(image):
    return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)


def check_original(root, item, table, video, from_reset):
    """Check archived simulator labels if the source collection is available."""
    src = root / "episodes" / item["case"]
    npz = src / "pick_hold.npz"
    record = read(src / "report.json")
    image_seeds = [record["proposal"][f"appearance_{k}"] for k in "abc"]
    i = item["episode_index"]
    original = root / "videos" / item["case"] / str(item["seed"]) / "ego.mp4"
    require(
        record["accepted"]
        and item["seed"] == image_seeds[i % 3]
        and digest(npz) == item["source_npz_sha256"]
        and digest(original) == item["video_sha256"],
        f"Changed source or appearance at {video}",
    )
    if from_reset:
        original_table = pq.read_table(
            root / "sparse5" / item["parquet"], use_threads=False
        )
        require(
            table.drop(["meta.valid_mask"]).equals(
                original_table.drop(["meta.valid_mask"])
            ),
            f"Unexpected change to archived labels {npz}",
        )
    with np.load(npz, allow_pickle=False) as data:
        for key, col in (("cmd", "cmd.ref_kp_pose_w"), ("hand", "cmd.hand_action")):
            np.testing.assert_array_equal(
                table[col].combine_chunks().values.to_numpy(),
                data[key].ravel().astype(np.float32),
                err_msg=str(npz),
            )
        walk = record["logs"][-1]["station"]["walk_ticks"]
        first = 0 if from_reset else walk + 20
        end = int(data["ready"]) + 50
        close = int(data["close"])
    require(
        walk == item["walk_ticks"]
        and first == item["training_start"] < item["reach"]
        and end == item["training_length"]
        and close == item["close"],
        item["case"],
    )


def check_episode(root, handler, index, item, from_reset):
    i = item["episode_index"]
    n = item["length"]
    parquet = handler.root / item["parquet"]
    video = handler.root / item["video"]
    require(
        digest(parquet) == item["parquet_sha256"]
        and digest(video) == item["video_sha256"],
        f"Changed Parquet or video at {parquet}",
    )
    table = pq.read_table(parquet, use_threads=False)
    frames = np.arange(n)
    for key, expected in (
        ("episode_index", i),
        ("frame_index", frames),
        ("task_index", item["task_index"]),
        ("timestamp", (frames / 50).astype(np.float32)),
    ):
        np.testing.assert_array_equal(
            table[key].to_numpy(), expected, err_msg=str(parquet)
        )
    if root is not None:
        check_original(root, item, table, video, from_reset)
    first, end, close = item["training_start"], item["training_length"], item["close"]
    require(
        0 <= item["walk_ticks"] < item["reach"]
        and first == (0 if from_reset else item["walk_ticks"] + 20)
        and item["repair_spans"] == [[first, end]]
        and item["valid_sample_indices"] == list(range(first, end - 4))
        and first < item["reach"] < close < item["ready"]
        and item["ready"] + 50 == end <= n,
        f"Changed teacher interval at {parquet}",
    )
    wanted = (frames >= first) & (frames <= end - 5)
    valid = wanted[:, None] & (frames[:, None] + np.arange(50) < end)
    exported = (
        table["meta.valid_mask"].combine_chunks().values.to_numpy(zero_copy_only=False)
    )
    np.testing.assert_array_equal(exported.reshape(n, 50), valid)
    timeline = SelectiveTimeline.from_metadata(handler.meta, item)
    np.testing.assert_array_equal(timeline.target_end, np.where(wanted, end, 0))
    tick = (first, close, end - 5)[i % 3]
    sample = handler.sample_episode(
        index,
        num_actions=50,
        sample_index=tick,
        image_aug=pixels,
        lang_aug_map=None,
    )
    require(
        sample["sample_index"] == tick
        and sample["language_instruction"] == item["tasks"][0]
        and tuple(sample["image_input"].shape) == (1, 3, 360, 640)
        and tuple(sample["proprio"].shape) == (46,)
        and torch.isfinite(sample["proprio"]).all(),
        f"Invalid sample at {parquet}",
    )
    mask = np.broadcast_to(valid[tick, :, None], (50, 53))
    np.testing.assert_array_equal(sample["action_valid_mask"].numpy(), mask)
    # Compare the actual normalized output with an independent unpadded encode.
    count = int(valid[tick].sum())

    def column(name):
        return (
            table[name]
            .combine_chunks()
            .values.to_numpy()
            .reshape(n, -1)[tick : tick + count]
        )

    state = compose_humano46_proprio(column("obs.proprio")[0], column("obs.hand_q")[0])
    np.testing.assert_array_equal(
        sample["proprio"].numpy(), handler.normalizer.normalize_proprio(state)
    )
    raw = np.zeros((50, 53), dtype=np.float32)
    raw[:count] = encode_sparse5_chunk(
        column("cmd.ref_kp_pose_w").reshape(count, 6, 7),
        column("cmd.hand_action"),
        column("obs.meas_pelvis_pose_w")[0],
    )
    expected = handler.normalizer.normalize_action(raw, mask)
    np.testing.assert_array_equal(sample["action"].numpy(), expected)
    return int(wanted.sum()), int(valid.sum())


def verify(root, source=None):
    root = Path(root).resolve()
    portable = (root / "pick_hold_480_bundle").is_dir()
    dataset = root / ("pick_hold_480" if portable else "sparse5")
    bundle = root / "pick_hold_480_bundle" if portable else dataset / "bundle"
    if portable:
        for folder in (dataset, bundle):
            require(
                not folder.is_symlink()
                and not any(p.is_symlink() for p in folder.rglob("*")),
                f"Expected portable files under {folder}",
            )
    else:
        source = root
    header = read(dataset / "meta/info.json")
    name = header["dataset_name"]
    manifest = verify_bundle(bundle, root, read(bundle / "manifest.json")["sampling"])
    stats = read(bundle / "stats" / f"{name}.json")
    require(
        stats["training_episodes"][name] == manifest["datasets"][name]["train"],
        "Wrong normalization split",
    )
    if portable:
        stats_file = bundle / "stats" / f"{name}.json"
        calibration = stats["calibration"]
        require(
            digest(stats_file)
            == header["normalization_sha256"]
            == "cbd2c21015dcec6f29dd1000803a0281681878a4e1a47343c04de7bebd7629df"
            and header["training_start"] == 0
            and stats["normalization_group"]
            == manifest["datasets"][name]["normalization_group"]
            == header["normalization_group"]
            and calibration["transform"] == "pooled"
            and stats["normalization_group"]
            == "pick_hold_480_reset0_t2_v1_l9_v2_p0_p1a"
            and calibration["pick_training_start"] == 0
            and calibration["ankle_scale_policy"]["indices"] == [40, 41, 49, 50]
            and calibration["ankle_scale_policy"]["factors"] == [1, 1, 4, 1]
            and calibration["pick_representative_episodes"]
            == [i for i in manifest["datasets"][name]["train"] if i % 3 == 0],
            "Unexpected pooled transformation or calibration provenance",
        )
        rows = [
            json.loads(line)
            for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()
        ]
        require(
            len(rows) == 1440 and len(manifest["datasets"][name]["validation"]) == 72,
            "Unexpected release size",
        )
    sources = defaultdict(list)
    counters = Counter()
    for split in ("train", "validation"):
        if not manifest["datasets"][name][split]:
            continue
        path = bundle / split / f"{name}.json"
        meta = metadata_paths(read(path), path, root)
        handler = Sparse5EpisodeHandler(meta, 1)
        for i, item in enumerate(meta["datalist"]):
            require(item["split"] == split, "Mismatched split")
            if portable:
                require(
                    rows[item["episode_index"]] == item, "Changed metadata or split"
                )
                require(
                    handler.root == dataset and handler.normalizer.path == stats_file,
                    "Unexpected data or statistics path",
                )
            starts, targets = check_episode(
                source, handler, i, item, portable or header.get("training_start") == 0
            )
            sources[item["states_sha256"]].append(item)
            counters["videos_read"] += 1
            counters["frames"] += item["length"]
            if item["episode_index"] % 3 == 0:
                counters[f"{split}_sources"] += 1
                counters[f"{split}_starts"] += starts
                counters[f"{split}_target_rows"] += targets
    for group in sources.values():
        require(
            len(group) == 3
            and len({r["seed"] for r in group}) == 3
            and all(
                len({r[k] for r in group}) == 1
                for k in ("split", "case", "source_episode_index", "source_npz_sha256")
            ),
            "Missing appearance, source collision or train/validation leakage",
        )
    require(
        len(sources) == header["physical_sources"]
        and counters["frames"] == header["total_frames"]
        and counters["videos_read"] == header["total_episodes"]
        and counters["train_sources"]
        == header["training_sources"]
        == stats["physical_sources"]
        and counters["validation_sources"] == header["validation_sources"]
        and counters["train_starts"] == stats["valid_proprio_rows"]
        and counters["train_target_rows"] == stats["valid_action_rows"],
        "Inconsistent summary or normalization counts",
    )
    if portable:
        return {
            "ok": True,
            **counters,
            "normalization_group": stats["normalization_group"],
            "pooled_rows": calibration["pooled_rows"],
            "stats_sha256": digest(stats_file),
        }
    return {"ok": True, **counters}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=Path,
        help="Optional archived collection for additional source checks",
    )
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
