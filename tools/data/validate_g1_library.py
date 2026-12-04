"""Stream-validate the README's 10,745-clip G1 library and 308-clip Extreme set.

Run after ``tools/data/build_library.sh g1``::

    uv run python tools/data/validate_g1_library.py --out data/g1_library_validation.json

Only NumPy and the standard library are needed. No simulator, GPU or archive scan is
used. Each NPZ is closed before the next clip is read; failures produce exit code 1
and a JSON report, including when conversion silently omitted a source clip.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
import zipfile
import zlib

import numpy as np


EXPECTED = {"lafan": 40, "bones": 10_000, "kungfu": 635, "xtreme": 14, "kneel_crawl": 56}
FPS = 50.0


class Audit:
    def __init__(self, root: Path, quat_atol: float):
        self.root = root
        self.quat_atol = quat_atol
        self.errors: list[dict] = []

    def path(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    def require(self, condition: bool, check: str, **details) -> bool:
        if not condition:
            def json_safe(value):
                if isinstance(value, float) and not np.isfinite(value):
                    return str(value)
                if isinstance(value, dict):
                    return {key: json_safe(item) for key, item in value.items()}
                if isinstance(value, (list, tuple)):
                    return [json_safe(item) for item in value]
                return value
            self.errors.append({"check": check, **json_safe(details)})
        return bool(condition)

    def read_json(self, path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    def same_set(self, actual, expected, check: str) -> dict:
        actual, expected = set(actual), set(expected)
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        info = {"expected_count": len(expected), "actual_count": len(actual),
                "missing_count": len(missing), "extra_count": len(extra)}
        self.require(not missing and not extra, check, **info,
                     missing_sample=missing[:20], extra_sample=extra[:20])
        return info

    def index(self, directory: Path, names: set[str]) -> tuple[dict, int | None]:
        path = directory / "index.json"
        try:
            index = self.read_json(path)
            self.require(index["fps"] == FPS, "index_fps", path=self.path(path), value=index["fps"])
            clips = index["clips"]
            index_names = [c["name"] for c in clips]
            self.require(len(index_names) == len(set(index_names)), "duplicate_index_names", path=self.path(path))
            self.same_set(index_names, names, f"index_names:{self.path(path)}")
            bodies = index["body_names"]
            self.require(bool(bodies) and bodies[0] == "pelvis" and len(bodies) == len(set(bodies)),
                         "index_body_names", path=self.path(path), body_names=bodies)
            for c in clips:
                self.require(isinstance(c["frames"], int) and c["frames"] >= 2,
                             "index_frames", path=self.path(path), clip=c["name"], frames=c["frames"])
            return {c["name"]: c["frames"] for c in clips}, len(bodies)
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.require(False, "index_read", path=self.path(path), error=str(e))
            return {}, None

    def clip(self, path: Path, *, extreme: bool = False, expected_frames: int | None = None,
             expected_bodies: int | None = None) -> dict:
        label, before = self.path(path), len(self.errors)
        frames, max_quat_error = 0, None
        try:
            with np.load(path, allow_pickle=False) as data:
                needed = {"qpos"} if extreme else {"fps", "joint_pos", "body_pos_w", "body_quat_w"}
                keys = set(data.files)
                self.require(len(data.files) == len(keys), "npz_duplicate_keys", path=label)
                self.require(needed <= keys, "npz_required_keys", path=label, missing=sorted(needed - keys))
                # Load one array at a time, including optional stored FK/velocity arrays.
                shapes = {}
                for key in data.files:
                    arr = data[key]
                    shapes[key] = arr.shape
                    numeric = np.issubdtype(arr.dtype, np.number) and not np.iscomplexobj(arr)
                    self.require(numeric, "npz_numeric_dtype", path=label, key=key, dtype=str(arr.dtype))
                    if numeric:
                        self.require(bool(np.isfinite(arr).all()), "npz_finite", path=label, key=key)
                    if key == "fps":
                        self.require(arr.size == 1 and float(arr.reshape(-1)[0]) == FPS,
                                     "npz_fps", path=label, value=arr.tolist())
                    if (key == "qpos" and extreme) or (key == "joint_pos" and not extreme):
                        width = 36 if extreme else 29
                        valid = arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] == width
                        self.require(valid, "npz_joint_shape", path=label, key=key, shape=list(arr.shape))
                        if valid:
                            frames = arr.shape[0]
                            if extreme:
                                norms = np.linalg.norm(arr[:, 3:7].astype(np.float64), axis=-1)
                                max_quat_error = float(np.max(np.abs(norms - 1)))
                    if key == "body_quat_w" and not extreme:
                        if arr.ndim == 3 and arr.shape[1] >= 1 and arr.shape[2] == 4:
                            norms = np.linalg.norm(arr[:, 0].astype(np.float64), axis=-1)
                            max_quat_error = float(np.max(np.abs(norms - 1))) if len(norms) else float("inf")
                if frames:
                    if expected_frames is not None:
                        self.require(frames == expected_frames, "npz_index_frames", path=label,
                                     actual=frames, expected=expected_frames)
                    if not extreme:
                        p, q = shapes.get("body_pos_w", ()), shapes.get("body_quat_w", ())
                        valid_bodies = (len(p) == len(q) == 3 and p[0] == q[0] == frames
                                        and p[1] == q[1] and p[1] >= 1 and p[2] == 3 and q[2] == 4)
                        self.require(valid_bodies, "npz_body_shape", path=label,
                                     body_pos_w=list(p), body_quat_w=list(q))
                        if valid_bodies:
                            if expected_bodies is not None:
                                self.require(p[1] == expected_bodies, "npz_index_body_count", path=label,
                                             actual=p[1], expected=expected_bodies)
                            for key in ("body_lin_vel_w", "body_ang_vel_w"):
                                if key in shapes:
                                    self.require(shapes[key] == p, "npz_velocity_shape", path=label, key=key,
                                                 shape=list(shapes[key]), expected=list(p))
                        if "joint_vel" in shapes:
                            self.require(shapes["joint_vel"] == (frames, 29), "npz_velocity_shape", path=label,
                                         key="joint_vel", shape=list(shapes["joint_vel"]), expected=[frames, 29])
                    self.require(max_quat_error is not None and np.isfinite(max_quat_error)
                                 and max_quat_error <= self.quat_atol,
                                 "npz_unit_pelvis_quaternion", path=label,
                                 max_abs_norm_error=max_quat_error, tolerance=self.quat_atol)
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error) as e:
            self.require(False, "npz_read", path=label, error=str(e))
        return {"frames": frames, "valid": len(self.errors) == before,
                "max_pelvis_quaternion_norm_error": max_quat_error}


def kungfu_expected(audit: Audit, metadata: Path) -> tuple[set[str], set[str], dict]:
    """Reconstruct output names and video provenance from the pinned split and QA."""
    root = audit.root
    split = audit.read_json(root / "manifests/kungfu_split.json")
    qa = audit.read_json(metadata / "qa.json")
    rows = {r["id"]: r for r in qa}
    audit.require(len(rows) == len(qa), "kungfu_duplicate_qa_ids")
    titles_path = metadata / "Action File Title.csv"
    with titles_path.open(encoding="utf-8-sig", newline="") as handle:
        titles = {r["Data Number"].removesuffix(".mp4"): r["Source Video Title"] for r in csv.DictReader(handle)}
    names, videos = {}, {}
    for part in ("train", "test"):
        ids = split[part]
        audit.require(len(ids) == len(set(ids)), "kungfu_duplicate_split_ids", part=part)
        names[part], videos[part] = set(), set()
        for clip_id in ids:
            if not audit.require(clip_id in rows, "kungfu_missing_qa_id", part=part, clip_id=clip_id):
                continue
            row = rows[clip_id]
            title = titles.get(clip_id, "")
            video = re.sub(r"-Scene-\d+\.mp4$", "", title)
            audit.require(bool(title) and row["video"] == video and row["title"] == title,
                          "kungfu_source_video_metadata", clip_id=clip_id, title=title, qa_video=row["video"])
            videos[part].add(video)
            audit.require(row["fps"] == FPS, "kungfu_source_fps", clip_id=clip_id, fps=row["fps"])
            n, fps = int(row["frames"]), float(row["fps"])
            # Match kungfu.segments without importing MuJoCo or instantiating a model.
            seg, tail = int(20 * fps), int(5 * fps)
            cuts = [0] if n <= seg + tail else list(range(0, n, seg))
            if len(cuts) > 1 and n - cuts[-1] < tail:
                cuts.pop()
            base = f"kf_{row['subset']}_{row['style']}_{clip_id}"
            names[part].update(base + (f"_p{j}" if len(cuts) > 1 else "") for j in range(len(cuts)))
    audit.require(not set(split["train"]) & set(split["test"]), "kungfu_train_test_id_overlap")
    shared = sorted(videos["train"] & videos["test"])
    audit.require(not shared, "kungfu_train_test_video_overlap", videos=shared)
    audit.same_set(videos["test"], split["test_videos"], "kungfu_pinned_test_videos")
    audit.require(len(names["train"]) == 635 and len(names["test"]) == 308,
                  "kungfu_expected_segment_counts", train=len(names["train"]), test=len(names["test"]))
    return names["train"], names["test"], {
        "train_source_clips": len(split["train"]), "test_source_clips": len(split["test"]),
        "train_source_videos": len(videos["train"]), "test_source_videos": len(videos["test"]),
        "shared_source_videos": shared, "train_segments": len(names["train"]), "test_segments": len(names["test"]),
    }


def scan_clips(audit: Audit, files: list[Path], *, extreme: bool = False,
               index: dict | None = None, bodies: int | None = None) -> dict:
    stats = {"checked_clips": 0, "valid_clips": 0, "frames": 0,
             "max_pelvis_quaternion_norm_error": 0.0}
    for number, path in enumerate(files, 1):
        item = audit.clip(path, extreme=extreme, expected_frames=(index or {}).get(path.stem), expected_bodies=bodies)
        stats["checked_clips"] += 1
        stats["valid_clips"] += int(item["valid"])
        stats["frames"] += item["frames"]
        error = item["max_pelvis_quaternion_norm_error"]
        if error is not None and np.isfinite(error):
            stats["max_pelvis_quaternion_norm_error"] = max(stats["max_pelvis_quaternion_norm_error"], error)
        if number % 1000 == 0:
            print(f"Checked {number}/{len(files)} clips in {audit.path(path.parent)}", flush=True)
    stats["hours"] = stats["frames"] / FPS / 3600
    return stats


def validate(audit: Audit, lean_dir: Path | None) -> dict:
    root = audit.root
    metadata = root / "data/motion_metadata/g1"
    kungfu_metadata = metadata / "kungfu" if lean_dir else root / "data/raw/kungfu"
    report = {"sources": {}}
    manifest_lines = (root / "manifests/bones_seed_div10k.txt").read_text().splitlines()
    bones = [Path(line).stem for line in manifest_lines if line.strip()]
    audit.require(len(bones) == len(set(bones)) == 10_000, "bones_manifest_unique_count", count=len(bones))
    expected = {"lafan": {p.stem for p in (root / "data/lafan1_g1").glob("*.csv")},
                "bones": set(bones), "xtreme": {f"xtreme_{i:02d}__c1" for i in range(14)},
                "kneel_crawl": {p.stem for p in (root / "assets/motions/kneel_crawl/g1").glob("*.npz")}}
    try:
        expected["kungfu"], extreme_names, report["kungfu_provenance"] = kungfu_expected(audit, kungfu_metadata)
    except (OSError, ValueError, KeyError, TypeError) as e:
        audit.require(False, "kungfu_provenance_read", error=str(e))
        expected["kungfu"], extreme_names = set(), set()

    source_paths = {}
    mix_dir = lean_dir if lean_dir else root / "data/motions/g1_mix"
    mix_files = sorted(mix_dir.glob("*.npz"))
    lean_paths = {path.stem: path for path in mix_files} if lean_dir else {}
    for source, count in EXPECTED.items():
        directory = (root / "assets/motions/kneel_crawl/g1" if source == "kneel_crawl"
                     else root / "data/motions/g1" / source)
        files = ([lean_paths[name] for name in sorted(expected[source] & lean_paths.keys())]
                 if lean_dir else sorted(directory.glob("*.npz")))
        names = {p.stem for p in files}
        audit.require(len(expected[source]) == count, "expected_source_count", source=source,
                      actual=len(expected[source]), expected=count)
        audit.require(len(files) == count, "actual_source_count", source=source, actual=len(files), expected=count)
        info = audit.same_set(names, expected[source], f"source_names:{source}")
        index_dir = metadata / source if lean_dir else directory
        index, bodies = (audit.index(index_dir, expected[source])
                         if source in ("lafan", "bones", "kungfu") else ({}, None))
        for path in files:
            audit.require(path.stem not in source_paths, "duplicate_training_basename", name=path.stem)
            source_paths[path.stem] = path
        print(f"Checking {source}: {len(files)} clips", flush=True)
        report["sources"][source] = dict(info, **scan_clips(audit, files, index=index, bodies=1 if lean_dir else bodies))

    expected_mix = set().union(*expected.values()) if lean_dir else source_paths
    report["mix"] = audit.same_set((p.stem for p in mix_files), expected_mix, "mix_source_names")
    audit.require(len(mix_files) == sum(EXPECTED.values()), "mix_clip_count", actual=len(mix_files), expected=10_745)
    for path in mix_files:
        if lean_dir:
            audit.require(path.is_file() and not path.is_symlink(), "lean_clip_not_regular_file", path=audit.path(path))
            continue
        audit.require(path.is_symlink(), "mix_not_symlink", path=audit.path(path))
        try:
            target = path.resolve(strict=True)
            if path.stem in source_paths:
                wanted = source_paths[path.stem].resolve(strict=True)
                audit.require(target == wanted, "mix_wrong_target", path=audit.path(path),
                              actual=str(target), expected=str(wanted))
            # Correct targets were already read above. Inspect unexpected targets too.
            if path.stem not in source_paths or target != source_paths[path.stem].resolve():
                audit.clip(path)
        except (OSError, RuntimeError) as e:
            audit.require(False, "mix_broken_link", path=audit.path(path), error=str(e))
    report["mix"]["frames"] = sum(s["frames"] for s in report["sources"].values())
    report["mix"]["hours"] = report["mix"]["frames"] / FPS / 3600

    extreme_dir = root / "data/testsets/extreme_g1"
    files = sorted((extreme_dir / "motions").glob("*.npz"))
    info = audit.same_set((p.stem for p in files), extreme_names, "extreme_source_names")
    audit.require(len(files) == 308, "extreme_clip_count", actual=len(files), expected=308)
    try:
        manifest = audit.read_json(extreme_dir / "manifest.json")
        audit.require(manifest["num_motions"] == 308 and manifest["qpos_dim"] == 36
                      and manifest["timestep"] == 1 / FPS and manifest["motions_subdir"] == "motions",
                      "extreme_manifest", manifest=manifest)
        listed = (extreme_dir / "motion-list.txt").read_text().splitlines()
        audit.require(len(listed) == len(set(listed)) == 308, "extreme_list_unique_count", actual=len(listed))
        audit.same_set(listed, (f"motions/{name}.npz" for name in extreme_names), "extreme_motion_list")
        saved_split = audit.read_json(extreme_dir / "split.json")
        for part, names in (("train", expected["kungfu"]), ("test", extreme_names)):
            audit.require(len(saved_split[part]) == len(set(saved_split[part])), "extreme_saved_split_duplicates", part=part)
            audit.same_set(saved_split[part], names, f"extreme_saved_split:{part}")
    except (OSError, ValueError, KeyError, TypeError) as e:
        audit.require(False, "extreme_metadata_read", error=str(e))
    report["extreme"] = dict(info, **scan_clips(audit, files, extreme=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="repository root")
    parser.add_argument("--lean-dir", type=Path, help="validate the lean export using data/motion_metadata/g1")
    parser.add_argument("--out", type=Path, required=True, help="JSON report destination")
    parser.add_argument("--quat-atol", type=float, default=1e-4, help="maximum absolute pelvis quaternion norm error")
    args = parser.parse_args()
    if not np.isfinite(args.quat_atol) or args.quat_atol <= 0:
        parser.error("--quat-atol must be a positive finite number")
    started = time.monotonic()
    audit = Audit(args.root.resolve(), args.quat_atol)
    report = {"root": str(audit.root), "created_at": datetime.now(timezone.utc).isoformat(),
              "expected_train_clips": 10_745, "expected_extreme_clips": 308, "fps": FPS,
              "quaternion_norm_tolerance": args.quat_atol}
    lean_dir = args.lean_dir.resolve() if args.lean_dir else None
    if lean_dir:
        report["lean_dir"] = str(lean_dir)
    try:
        report.update(validate(audit, lean_dir))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
        audit.require(False, "validation_exception", error=f"{type(e).__name__}: {e}")
    report.update(ok=not audit.errors, error_count=len(audit.errors), errors=audit.errors,
                  elapsed_seconds=round(time.monotonic() - started, 3))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['ok'] else 'FAIL'}: {len(audit.errors)} errors; report: {args.out}")
    for error in audit.errors[:10]:
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
