"""Audit an L-9 recovery bundle with the OpenLambda Python environment (CPU only).

Check every MP4 packet and Parquet row, including both original validation splits.
By default decode a frame per file. Add --decode-all for full video decoding.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lambda0.data.bundle import verify_bundle
from lambda0.data.sparse5_recovery import SelectiveTimeline

RECOVERY = "l9_recovery"
VIDEO = "observation.images.ego_view"
FPS = 50
VIDEO_INFO = {
    "video.fps": FPS,
    "video.codec": "h264",
    "video.pix_fmt": "yuv420p",
    "video.height": 360,
    "video.width": 640,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def video(path, n, decode_all):
    with av.open(str(path), options={"threads": "2"}) as container:
        require(len(container.streams) == 1, f"{path}: expected one video stream")
        s = container.streams.video[0]
        c = s.codec_context
        require(
            (c.name, c.profile, c.format.name, c.width, c.height)
            == ("h264", "High", "yuv420p", 640, 360)
            and all(x.bits == 8 for x in c.format.components),
            f"{path}: unexpected codec, image size or bit depth",
        )
        require(
            s.start_time == 0 and s.frames == n and s.average_rate == FPS,
            f"{path}: expected {n} frames starting at zero at {FPS} Hz",
        )
        step = 1 / (s.time_base * FPS)
        require(step.denominator == 1, f"{path}: inexact presentation time base")
        # H.264 packets may arrive in decode order rather than presentation order.
        pts, keys = [], []
        for packet in container.demux(s):
            if packet.pts is None:
                require(not packet.size, f"{path}: missing timestamp")
                continue
            pts.append(packet.pts)
            if packet.is_keyframe:
                keys.append(packet.pts)
        expected = np.arange(n) * int(step)
        np.testing.assert_array_equal(sorted(pts), expected, err_msg=str(path))
        np.testing.assert_array_equal(sorted(keys), expected[::15], err_msg=str(path))
        container.seek(0, stream=s)
        seen = 0
        for i, frame in enumerate(container.decode(video=0)):
            require(
                i < n
                and frame.pts == expected[i]
                and (frame.width, frame.height, frame.format.name)
                == (640, 360, "yuv420p"),
                f"{path}: decoded frame {i} does not match its control tick",
            )
            seen += 1
            if not decode_all:
                break
        require(seen == (n if decode_all else 1), f"{path}: incomplete decode")
        return seen


def regrasp_entries(row, hand):
    """Check the uncut data needed by the opt-in strict 50/25 reader.

    The physical empty-grasp fork, pure-teacher onset, command threshold and
    measured finger response refer to different ticks. Keep the physical
    roles immutable even when training from an earlier image.
    """
    entries = 0
    for i, seg in enumerate(row["segments"]):
        if seg.get("rung") != "post_miss":
            continue
        f, a = seg["fork_t"], seg["supervision_t"]
        opened, again = seg["reopen_t"], seg["reclose_t"]
        close, hb = seg["first_close_t"], seg["handback_t"]
        end = (row["segments"][i + 1]["takeover_t"]
               if i + 1 < len(row["segments"]) else row["training_length"])
        require(
            i == 0 and row["source_execute"] == 25 and seg["stage_id"] == "apple"
            and 0 <= close < f and a == f + 18 == seg["takeover_t"]
            and a < opened <= again - 5 and again + 5 <= hb
            and hb + 10 <= seg["independent_t"] < end
            and seg.get("handback_query") and row["repair_spans"][i] == [a, hb],
            "Post-miss fork, teacher or handback timing mismatch",
        )
        # Match the float32 command labels actually read by OpenLambda.
        right = np.asarray(hand[:, 1], dtype=np.float32)
        below = np.flatnonzero(right[a : opened + 1] < 0.5)
        require(
            len(below) and below[0] > 0
            and np.all(right[close:a] >= 0.5)
            and np.all(right[a + below[0] : again] < 0.5)
            and np.all(right[again : again + 5] >= 0.5),
            "Missing closed, open or reclosed command interval",
        )
        # The four-point seam reaches full new-block weight at index 13.
        for s in range(f, a - 13 + 1):
            require(
                13 <= a - s <= a + below[0] - s < 25 and s + 35 <= hb,
                "Opening outside executable window",
            )
            entries += 1
    return entries


def masks(meta, row, table):
    """Derive valid target lengths independently of the reader's boundary logic."""
    n = len(table)
    end = n - 10
    case = row["case"]
    require(row["training_length"] == end and row["p0_passed"] is True, case)
    roles = np.zeros(n, dtype=np.int8)
    roles[end:] = 3
    valid = np.zeros(n, dtype=np.int64)
    timeline = SelectiveTimeline.from_metadata(meta, row)
    for (a, b), seg in zip(row["repair_spans"], row["segments"], strict=True):
        if seg.get("terminal"):
            continuous = (
                seg["stage_id"] == "apple"
                and seg.get("rung") != "post_miss"
                and a + 5 <= seg.get("delivery_t", -1) <= b - 5
            )
            require(
                (seg["stage_id"] == "delivery" or continuous)
                and seg["handback_t"] is None
                and seg["end_t"] == end,
                f"{case}: invalid terminal segment",
            )
        roles[a:b] = 1
        valid[a : b - 4] = np.minimum(50, np.arange(b - a, 4, -1))
    last = row["repair_spans"][-1][1]
    roles[last:end] = 2
    valid[last:end] = np.minimum(50, np.arange(end - last, 0, -1))
    np.testing.assert_array_equal(table["meta.recovery_role"].to_numpy(), roles)
    np.testing.assert_array_equal(row["valid_sample_indices"], np.flatnonzero(valid))
    np.testing.assert_array_equal(
        np.clip(timeline.target_end - np.arange(n), 0, 50), valid
    )
    entries = 0
    if row.get("source_execute") == 25:
        hand = table["cmd.hand_action"].combine_chunks().values.to_numpy().reshape(n, 2)
        entries = regrasp_entries(row, hand)
    return {
        "regrasp_episodes_50_25": int(entries > 0),
        "possible_regrasp_entry_starts": entries,
        "teacher_segments": len(row["segments"]),
        "terminal_episodes": int(row["terminal"]),
        "teacher_starts": int(np.count_nonzero(valid[roles == 1])),
        "student_starts": int(np.count_nonzero(valid[roles == 2])),
        "preview_ticks": n - end,
        "valid_target_rows": int(valid.sum()),
    }


def episode(root, meta, row, decode_all):
    idx, n = row["episode_index"], row["length"]
    key = {
        "episode_chunk": idx // meta["chunks_size"],
        "episode_index": idx,
        "video_key": VIDEO,
    }
    parquet = meta["data_path"].format(**key)
    mp4 = meta["video_path"].format(**key)
    require(
        row.get("video", mp4) == mp4 and row.get("parquet", parquet) == parquet,
        "Paths disagree with episode index",
    )
    table = pq.read_table(root / parquet, use_threads=False)
    require(len(table) == n and n > 0, "Parquet length mismatch")
    for name, expected in (
        ("episode_index", idx),
        ("task_index", 0),
        ("frame_index", np.arange(n)),
        ("timestamp", (np.arange(n) / FPS).astype(np.float32)),
    ):
        np.testing.assert_array_equal(table[name].to_numpy(), expected, err_msg=name)
    recovery = meta["dataset_name"] == RECOVERY
    widths = [
        ("obs.proprio", 34),
        ("obs.hand_q", 14),
        ("obs.meas_kp_pose_w", 42),
        ("obs.meas_cam_pose_w", 7),
        ("obs.meas_pelvis_pose_w", 7),
        ("cmd.ref_kp_pose_w", 42),
        ("cmd.hand_action", 2),
    ]
    if recovery:
        widths.append(("audit.fk_witness", 36))
    for name, width in widths:
        precision = (
            pa.float64() if recovery and not name.startswith("obs.") else pa.float32()
        )
        values = table[name].combine_chunks()
        require(
            values.type == pa.list_(precision, width)
            and not values.null_count
            and np.isfinite(values.values.to_numpy()).all(),
            f"{name}: invalid precision, width or values",
        )
    result = masks(meta, row, table) if recovery else {}
    result.update(frames=n, decoded=video(root / mp4, n, decode_all))
    return result


def dataset(bundle, data_root, name, split, decode_all, workers):
    train = read(bundle / "train" / f"{name}.json")
    root = data_root / train["root_path"]
    info = read(root / "meta/info.json")
    rows = [
        json.loads(line)
        for line in (root / "meta/episodes.jsonl").read_text().splitlines()
    ]
    task = read(root / "meta/tasks.jsonl")
    require(
        train["video_key"] == VIDEO
        and task["task_index"] == 0
        and len({row["case"] for row in rows}) == len(rows)
        and train["fps"] == info["fps"] == FPS
        and info["total_episodes"] == len(rows)
        and all(info[k] == train[k] for k in ("video_path", "data_path")),
        f"{name}: metadata mismatch",
    )
    feature = info.get("features", {}).get(VIDEO)
    # The initial 14-episode pilot predates the verbose camera header.
    if "features" in info or name != RECOVERY:
        require(
            feature
            and feature["dtype"] == "video"
            and feature["shape"] == [360, 640, 3]
            and all(feature["video_info"][k] == v for k, v in VIDEO_INFO.items()),
            f"{name}: metadata disagrees with video contract",
        )

    def check_one(job):
        meta, item = job
        idx = item["episode_index"]
        row = rows[idx]
        try:
            require(
                row["episode_index"] == idx
                and row["tasks"] == [task["task"]]
                and all(
                    k in row and row[k] == v
                    for k, v in item.items()
                    if name == RECOVERY or k != "valid_sample_indices"
                ),
                "Bundle row does not match meta/episodes.jsonl",
            )
            return episode(root, meta, row, decode_all)
        except Exception as e:
            raise ValueError(f"{name}[{idx}] {item['case']}: {e}") from e

    jobs = []
    for group in ("train", "validation"):
        if not split[group]:
            continue
        meta = read(bundle / group / f"{name}.json")
        require(meta["episode_count"] == len(split[group]), f"{name}: {group} count")
        for key in (
            "dataset_name",
            "video_key",
            "fps",
            "root_path",
            "chunks_size",
            "video_path",
            "data_path",
        ):
            require(meta[key] == train[key], f"{name}: {group} {key} mismatch")
        require(
            sorted(item["episode_index"] for item in meta["datalist"])
            == sorted(split[group]),
            f"{name}: {group} episode IDs do not match split",
        )
        jobs.extend((meta, item) for item in meta["datalist"])
    require(
        sorted(split["train"] + split["validation"]) == list(range(len(rows))),
        f"{name}: missing or repeated episodes",
    )
    totals = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for summary in pool.map(check_one, jobs):
            totals.update(summary)
    require(totals["frames"] == info["total_frames"], f"{name}: frame count mismatch")
    return {"episodes": len(rows), "train": len(split["train"]), **totals}


def verify(bundle, data_root, share, decode_all, workers=1):
    sampling = read(bundle / "manifest.json")["sampling"]
    manifest = verify_bundle(bundle, data_root, sampling)
    groups = sampling["groups"]
    weights = {}
    for group in groups:
        mass = group["weight"] / sum(g["weight"] for g in groups)
        raw = group["datasets"]["weights"]
        weights.update({k: mass * w / sum(raw.values()) for k, w in raw.items()})
    require(
        sampling["strategy"] == "hierarchical_iid"
        and len(weights) == 3
        and math.isclose(weights[RECOVERY], share)
        and math.isclose(sum(weights.values()), 1.0),
        "Incorrect dataset mixture",
    )
    reports = {
        name: dataset(bundle, data_root, name, split, decode_all, workers)
        for name, split in manifest["datasets"].items()
    }
    result = reports[RECOVERY]
    rows = read(bundle / "train" / f"{RECOVERY}.json")["datalist"]
    if "basket_audit" in manifest["recovery"]:
        require(
            manifest["recovery"]["basket_audit"]
            == {"threshold_N": 0.05, "sample_hz": 200},
            "Unrecognized full-episode contact criterion",
        )
        for row in rows:
            audit = row["basket_audit"]
            require(
                audit["ok"] is True
                and audit["sample_hz"] == 200
                and audit["threshold_N"] == 0.05
                and audit["substeps"] == 4 * row["length"]
                and max(audit["right_hand_peak_N"], audit["held_apple_peak_N"]) <= 0.05,
                f"{row['case']}: missing or failed physical audit",
            )
    sources = Counter(row["source_checkpoint"] for row in rows)
    executions = Counter(row["source_execute"] for row in rows)
    require(
        len(sources) == 1
        and Path(next(iter(sources))).name == manifest["recovery"]["anchor"]
        and len(executions) == 1,
        "Inconsistent rollout checkpoint or execution horizon",
    )
    require(
        result["frames"] == manifest["recovery"]["total_rows"]
        and result["train"] == result["episodes"]
        and result["teacher_starts"] + result["student_starts"]
        == manifest["recovery"]["eligible_starts"],
        "Incorrect recovery summary",
    )
    return {
        "ok": True,
        "source_checkpoints": dict(sources),
        "execution_horizons": dict(executions),
        "batch_inference": sum(bool(row.get("source_batch_inference")) for row in rows),
        "weights": weights,
        "datasets": reports,
        "video": {**VIDEO_INFO, "gop": 15, "bit_depth": 8, "profile": "High"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, help="Defaults to the bundle's parent"
    )
    parser.add_argument("--recovery-share", type=float, default=0.30)
    parser.add_argument(
        "--expected-recovery", type=int, help="Expected number of recovery episodes"
    )
    parser.add_argument(
        "--expected-regrasps", type=int, help="Expected confirmed 50/25 regrasp episodes"
    )
    parser.add_argument("--decode-all", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="Parallel video readers")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    result = verify(
        bundle,
        args.data_root or bundle.parent,
        args.recovery_share,
        args.decode_all,
        args.workers,
    )
    if args.expected_recovery is not None:
        require(
            result["datasets"][RECOVERY]["train"] == args.expected_recovery,
            "Unexpected recovery count",
        )
    if args.expected_regrasps is not None:
        require(
            result["datasets"][RECOVERY]["regrasp_episodes_50_25"] == args.expected_regrasps,
            "Unexpected 50/25 regrasp count",
        )
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
