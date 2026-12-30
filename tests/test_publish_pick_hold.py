"""Exercise release calibration, source integrity and portable file publication."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from tools.data import publish_pick_hold as release


class PickHoldPublishTest(unittest.TestCase):
    def test_stats_keep_split_and_use_one_appearance_per_layout(self):
        ids = [0, 1, 2, 6, 7, 8]
        train = [
            {"episode_index": i, "walk_ticks": 50, "training_start": 0} for i in ids
        ]
        prior = {name: [1] for name in (release.T2, release.P0, release.P1A)}
        legacy = {"training_episodes": prior, "proprio": [1], "action": [2]}
        pick = {"training_episodes": {release.ID: ids}, "proprio": [3], "action": [4]}
        raw = {
            "q01": [-1.0] * 53,
            "q99": [1.0] * 53,
            "location": [0.0] * 53,
            "scale": [1.0] * 53,
        }
        bounds = {"min": [-1.0] * 53, "max": [1.0] * 53}
        bounds["max"][49] = 9.925
        audit = {
            "from_reset": True,
            "pick_start_tick": 0,
            "pick_train_bounds_by_dim": {"action": bounds},
            "published_max_abs_difference": {
                "published_pick_plus20": {"action": 0.0, "proprio": 0.0}
            },
            "training_counts": {
                name: {
                    "episodes": 2 if name == release.ID else 1,
                    "proprio": 5,
                    "action": 60,
                }
                for name in (*prior, release.ID)
            },
            "transforms": {
                "legacy": legacy,
                "pick_only": pick,
                "pooled": {"proprio": [7], "action": raw},
            },
            "fit_rule": "raw rows",
        }
        stats = release.calibration(pick, train, audit, legacy)
        self.assertEqual(stats["training_episodes"], {**prior, release.ID: ids})
        self.assertEqual(stats["calibration"]["pick_representative_episodes"], [0, 6])
        self.assertEqual(
            stats["calibration"]["pooled_rows"], {"proprio": 20, "action": 240}
        )
        self.assertEqual(stats["proprio"], [7])
        self.assertEqual(
            stats["calibration"]["ankle_scale_policy"]["factors"], [1, 1, 4, 1]
        )
        self.assertEqual(stats["action"]["scale"][49], 4.0)
        self.assertEqual(stats["action"]["q01"][49], -4.0)
        self.assertEqual(stats["action"]["q99"][49], 4.0)
        self.assertEqual(raw["scale"][49], 1.0)
        self.assertEqual(pick["action"], [4])
        with self.assertRaises(ValueError):
            release.calibration(pick, train, {**audit, "from_reset": False}, legacy)
        with self.assertRaises(ValueError):
            release.calibration(pick, train, audit, {**legacy, "proprio": [0]})
        with self.assertRaises(ValueError):
            release.calibration(pick, train[1:], audit, legacy)

    def test_relative_video_symlinks_become_standalone_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, dataset = root / "archive", root / "release"
            clip = archive / "videos/ego.mp4"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"video")
            row = {"video": "videos/a.mp4", "parquet": "data/a.parquet"}
            old = archive / "sparse5"
            for rel in row.values():
                (old / rel).parent.mkdir(parents=True)
            (old / row["video"]).symlink_to("../../videos/ego.mp4")
            row.update(
                length=175,
                walk_ticks=50,
                reach=98,
                close=110,
                ready=120,
                training_length=170,
                training_start=70,
            )
            _, starts, mask, stages = release.supervision(175, 50, 98, 110, 120)
            table = pa.table(
                {"meta.stage_id": stages, "meta.valid_mask": [[False] * 50] * 175}
            )
            pq.write_table(table, old / row["parquet"])
            row["parquet_sha256"] = hashlib.sha256(
                (old / row["parquet"]).read_bytes()
            ).hexdigest()
            release.copy_rows(archive, dataset, [row])
            self.assertFalse((dataset / row["video"]).is_symlink())
            self.assertFalse(clip.samefile(dataset / row["video"]))
            with self.assertRaises(ValueError):
                release.copy_rows(archive, dataset, [{**row, "parquet": "../outside"}])
            archive.rename(root / "moved")
            self.assertEqual((dataset / row["video"]).read_bytes(), b"video")
            self.assertEqual(row["training_start"], 0)
            self.assertEqual(row["repair_spans"], [[0, 170]])
            self.assertEqual(row["valid_sample_indices"], starts)
            self.assertEqual(
                pq.read_table(dataset / row["parquet"])["meta.valid_mask"].to_pylist(),
                mask.tolist(),
            )

    def test_bad_fingerprint_and_failed_verification_never_publish(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            src.mkdir()
            audit = src / "audit.json"
            audit.write_text(json.dumps({"include_entry": False}))
            expected = hashlib.sha256(audit.read_bytes()).hexdigest()
            self.assertEqual(
                release.read_pinned(audit, expected), {"include_entry": False}
            )
            output = root / "release"
            args = (src, audit, audit, output, "python")
            with self.assertRaisesRegex(ValueError, "Wrong input"):
                release.publish(*args)
            with (
                patch.object(release, "read_pinned", return_value={}),
                patch.object(release, "build"),
                patch.object(
                    release.subprocess, "run", side_effect=RuntimeError("bad release")
                ),
                self.assertRaisesRegex(RuntimeError, "bad release"),
            ):
                release.publish(*args)
            self.assertEqual(list(root.iterdir()), [src])
            output.mkdir()
            with self.assertRaises(FileExistsError):
                release.publish(*args)


if __name__ == "__main__":
    unittest.main()
