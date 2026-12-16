"""Terminal delivery has no student suffix. The replay preview is not training data."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.eval import l9_recovery_fm as fm


class TerminalRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.delivery = {
            "stage_id": "delivery",
            "takeover_t": 110,
            "terminal": True,
            "end_t": 190,
            "handback_t": None,
        }

    def test_delivery_only_samples_teacher_including_final_live_tick(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            pose = np.zeros((200, 6, 7))
            pose[:, :, 3] = 1
            np.savez(
                path / "trajectory.npz",
                cmd=pose,
                hands=np.zeros((200, 2)),
                measured=pose,
                proprio=np.zeros((200, 46)),
            )
            rgb = np.lib.format.open_memmap(
                path / "rgb.npy", mode="w+", dtype="uint8", shape=(200, 360, 640, 3)
            )
            rgb[:, 0, 0, 0] = np.arange(200)
            meta = {"segments": [self.delivery], "terminal": True, "handback": False}
            data, starts, phase = fm.recovery_data(path, meta)
            self.assertEqual(phase, "delivery")
            self.assertEqual(starts, [110, 120, 130, 140])
            np.testing.assert_array_equal(starts, data["rgb"][:, 0, 0, 0])
            with self.assertRaisesRegex(ValueError, "handback"):
                fm.recovery_data(path, meta | {"handback": True})

    def test_previous_handback_retains_real_student_interval(self):
        apple = {"stage_id": "apple", "takeover_t": 5, "handback_t": 55}
        starts = fm.recovery_starts(200, [apple, self.delivery])
        self.assertIn(5, starts)
        self.assertIn(140, starts)
        for t in starts:
            self.assertLessEqual(t + 50, 190)
            self.assertFalse(any(t < b < t + 50 for b in (55, 110)))
        with self.assertRaisesRegex(ValueError, "student continuation"):
            fm.recovery_starts(200, [apple | {"independent_t": 110}, self.delivery])
        # Archived deliveries with a real handback keep their previous windows.
        old = {"stage_id": "delivery", "takeover_t": 5, "handback_t": 80}
        self.assertEqual(
            fm.recovery_starts(200, [old]), fm.block_starts(200, [(5, 80)])
        )

    def test_terminal_fails_closed(self):
        for change in (
            {"stage_id": "apple"},
            {"terminal": False},
            {"handback_t": 185},
            {"handback_query": {}},
            {"independent_t": 190},
            {"end_t": 200},
            {"end_t": 189},
            {"takeover_t": 141},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                fm.recovery_starts(200, [self.delivery | change])
        with self.assertRaisesRegex(ValueError, "terminal"):
            fm.recovery_starts(200, [self.delivery, self.delivery])

    def test_both_external_rollout_sets_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder)
            stats = bundle / "p0.json"
            stats.write_text(
                json.dumps({"dataset_name": "p0", "training_episodes": {"p0": []}})
            )
            (bundle / "train").mkdir()
            (bundle / "train" / stats.name).write_text(
                json.dumps(
                    {
                        "dataset_name": "p0",
                        "datalist": [],
                        "fps": 50,
                        "embodiment_id": 1,
                    }
                )
            )
            (bundle / "manifest.json").write_text(
                json.dumps(
                    {
                        "datasets": {"p0": {"train": [], "validation": []}},
                        "validation_parents": ["held"],
                    }
                )
            )
            _, forbidden = fm.reference_meta(bundle, stats)
            self.assertTrue({"held", "ep2_full_s301", "ep2_unseen_20"} <= forbidden)
