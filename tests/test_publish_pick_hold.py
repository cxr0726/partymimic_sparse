"""Exercise release calibration, source integrity and portable file publication."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools.data import publish_pick_hold as release


class PickHoldPublishTest(unittest.TestCase):
    def test_stats_keep_split_and_use_one_appearance_per_layout(self):
        ids = [0, 1, 2, 6, 7, 8]
        train = [
            {"episode_index": i, "walk_ticks": 50, "training_start": 70} for i in ids
        ]
        prior = {name: [1] for name in (release.T2, release.P0, release.P1A)}
        legacy = {"training_episodes": prior, "proprio": [1], "action": [2]}
        pick = {"training_episodes": {release.ID: ids}, "proprio": [3], "action": [4]}
        audit = {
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
                "pooled": {"proprio": [7], "action": [8]},
            },
            "pick_start_offset_from_walk_ticks": 20,
            "include_entry": False,
            "fit_rule": "raw rows",
        }
        stats = release.calibration(pick, train, audit, legacy)
        self.assertEqual(stats["training_episodes"], {**prior, release.ID: ids})
        self.assertEqual(stats["calibration"]["pick_representative_episodes"], [0, 6])
        self.assertEqual(
            stats["calibration"]["pooled_rows"], {"proprio": 20, "action": 240}
        )
        self.assertEqual(stats["proprio"], [7])
        self.assertEqual(stats["action"], [8])
        self.assertEqual(pick["action"], [4])
        with self.assertRaises(ValueError):
            release.calibration(pick, train, {**audit, "include_entry": True}, legacy)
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
            (old / row["parquet"]).write_bytes(b"labels")
            release.copy_rows(archive, dataset, [row])
            self.assertFalse((dataset / row["video"]).is_symlink())
            self.assertFalse(clip.samefile(dataset / row["video"]))
            with self.assertRaises(ValueError):
                release.copy_rows(archive, dataset, [{**row, "parquet": "../outside"}])
            archive.rename(root / "moved")
            self.assertEqual((dataset / row["video"]).read_bytes(), b"video")
            self.assertEqual((dataset / row["parquet"]).read_bytes(), b"labels")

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
