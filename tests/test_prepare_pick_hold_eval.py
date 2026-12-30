"""Contract for reducing a held-out source to a program-only entry."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from tools.data.collect_pick_hold import collect
from tools.data.prepare_pick_hold_eval import digest, prefix


class EntryTest(unittest.TestCase):
    def test_program_stops_after_committed_preview(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            case = "apple_far_30"
            episode = root / "episodes" / case
            episode.mkdir(parents=True)
            src = episode / "pick_hold.npz"
            start = 120
            cmd = np.arange(300 * 6 * 7).reshape(300, 6, 7)
            hand = np.zeros((300, 2))

            def write():
                np.savez(
                    src,
                    walk_ticks=100,
                    reach=148,
                    initial=np.zeros(10),
                    cmd=cmd,
                    hand=hand,
                    witness=np.ones((300, 36)),
                    pre=np.ones((300, 57)),
                )
                report = {
                    "layout": {"asset": "apple"},
                    "accepted": True,
                    "proposal": {"proposal_id": case, "group": "far"},
                    "source_npz_sha256": digest(src),
                }
                (episode / "report.json").write_text(json.dumps(report))
                return report["source_npz_sha256"]

            row = {
                "case": case,
                "training_start": start,
                "group": "far",
                "asset": "apple",
                "source_npz_sha256": write(),
                "split": "validation",
                "seed": 0,
                "valid_sample_indices": [start],
                "walk_ticks": 100,
                "reach": 148,
                "source_episode_index": 30,
                "episode_index": 90,
                "tasks": ["pick"],
            }
            meta = prefix(root, row, root)
            out = root / (case + ".npz")
            self.assertEqual(meta["prefix_sha256"], digest(out))
            with np.load(out) as data:
                self.assertCountEqual(
                    data.files,
                    ["commands", "initial", "hands", "locked_q", "expected_entry_qpos"],
                )
                np.testing.assert_array_equal(data["commands"], cmd[:130])
                self.assertEqual(data["locked_q"].shape, (10, 36))
            with self.assertRaises(ValueError):
                prefix(root, {**row, "split": "train"}, root)
            hand[start + 9, 1] = 1
            row["source_npz_sha256"] = write()
            with self.assertRaises(ValueError):
                prefix(root, row, root)

    def test_no_collection_in_published_directory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "pick_hold_480_bundle").mkdir()
            with self.assertRaisesRegex(ValueError, "published"):
                collect(SimpleNamespace(root=root))
            self.assertFalse((root / "collection").exists())
