"""Training metadata must agree with the physical 50 Hz stream."""

import hashlib
import unittest
from types import SimpleNamespace

import numpy as np

from partymimic.evokeypoint.l9.recovery_utils.training_data import (
    check_candidate,
    fm_annotation,
    sampling_plan,
    timeline,
)
from tools.data.generate_l9_ep2_manifest import _has_forbidden_initial_contact
from tools.eval.l9_recovery_fm import eligibility, recovery_starts


class InitialContactTest(unittest.TestCase):
    def test_only_expected_supports_are_allowed(self):
        world, table, basket, apple = [
            (-1, k) for k in ("world", "table", "basket", "apple")
        ]
        foot, hand = (5, "left"), (3, "right")
        for a, b, forbidden in (
            (world, foot, False),
            (world, basket, False),
            (apple, table, False),
            (foot, basket, True),
            (foot, (5, "right"), True),
            (hand, table, True),
            (apple, world, True),
        ):
            with self.subTest(a=a, b=b):
                scene = SimpleNamespace(
                    data=SimpleNamespace(contact=[SimpleNamespace(geom=(1, 0))]),
                    geom_part=[a, b],
                )
                self.assertEqual(_has_forbidden_initial_contact(scene), forbidden)


class DataContract(unittest.TestCase):
    def setUp(self):
        self.first = {
            "stage_id": "apple",
            "takeover_t": 20,
            "handback_t": 90,
            "independent_t": 100,
            "handback_query": {"tick": 90},
        }
        self.last = {
            "stage_id": "delivery",
            "takeover_t": 200,
            "handback_t": None,
            "end_t": 280,
            "terminal": True,
        }
        self.md = {"length": 290, "segments": [self.first], "repair_spans": [[20, 90]]}

    def test_terminal_second_takeover(self):
        md = self.md | {
            "segments": [self.first, self.last],
            "repair_spans": [[20, 90], [200, 280]],
            "terminal": True,
        }
        roles, info = timeline(md)
        self.assertEqual(
            info["valid_sample_indices"], [*range(20, 86), *range(200, 276)]
        )
        self.assertEqual(
            roles.tolist(), [0] * 20 + [1] * 70 + [0] * 110 + [1] * 80 + [3] * 10
        )
        scores = recovery_starts(290, md["segments"], certified=True)
        self.assertTrue(all(20 <= s <= 40 or 200 <= s <= 230 for s in scores))
        for key, value in (("handback_t", 280), ("end_t", 290), ("stage_id", "apple")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                timeline(md | {"segments": [self.first, self.last | {key: value}]})

    def test_live_student_and_preview(self):
        roles, info = timeline(self.md)
        self.assertEqual(info["training_length"], 280)
        self.assertEqual(
            info["valid_sample_indices"], [*range(20, 86), *range(90, 280)]
        )
        self.assertTrue(np.all(roles[90:280] == 2))
        self.assertEqual(recovery_starts(290, [self.first], certified=True)[-1], 230)
        for change in (
            {"repair_spans": [[20, 91]]},
            {"terminal": True},
            {"segments": [self.first | {"independent_t": 99}]},
        ):
            with self.assertRaises(ValueError):
                timeline(self.md | change)

    def test_export_requires_p0_and_train_identity(self):
        md = self.md | {
            "split": "train",
            "case": "layout",
            "instruction": "task",
            "stats_sha256": "s",
            "onnx_sha256": "m",
            "mode": "certified_stream",
            "hz": 50,
            "p0_passed": True,
            "outcome": "p0_passed",
            "baseline": {"success": False},
            "certified_stream": True,
            "fk": {"passed": True},
            "measured_fk": {"ok": True},
            "max_pose_error": 0.0,
            "object_error_m": 0.0,
            "replay": {"ok": True, "force_closure": True, "hold": 10, "foot_peak": 0},
        }
        args = ({"case": "layout"}, "s", "m", "task")
        check_candidate(md, *args)
        for change in (
            {"split": "val"},
            {"p0_passed": False},
            {"baseline": {"success": True}},
            {"stats_sha256": "stale"},
            {"certified_stream": False},
        ):
            with self.assertRaises(ValueError):
                check_candidate(md | change, *args)

    def test_shared_sampling(self):
        starts = {"full": 124673, "p1a": 36358}
        plan = sampling_plan(starts)
        original, recovery = plan["groups"]
        self.assertEqual(plan["strategy"], "hierarchical_iid")
        self.assertEqual(original["datasets"]["weights"], starts)
        self.assertEqual(original["episode"], {"mode": "valid_frames"})
        self.assertEqual(recovery["datasets"]["weights"], {"l9_recovery": 1.0})
        self.assertEqual(recovery["episode"], {"mode": "uniform"})
        self.assertAlmostEqual(original["weight"], 0.70)
        self.assertAlmostEqual(recovery["weight"], 0.30)
        for counts, share in (({}, 0.3), ({"full": 0}, 0.3), (starts, 1.0)):
            with self.assertRaises(ValueError):
                sampling_plan(counts, share)

    def test_fm_optional_and_outlier(self):
        rgb = np.arange(16, dtype=np.uint8)
        row = {
            "metadata_sha256": "meta",
            "trajectory_sha256": "data",
            "fm_loss_score": 0.1,
            "phase": "apple",
            "q95": 0.01,
            "block_starts": [1, 3],
            "block_scores": [0.11, 0.09],
            "scored_rgb_sha256": hashlib.sha256(rgb[[1, 3]].tobytes()).hexdigest(),
        }
        self.assertTrue(fm_annotation(row, "meta", "data", rgb)["fm_above_q95"])
        self.assertIsNone(fm_annotation(None, "meta", "data", rgb)["fm_loss_score"])
        with self.assertRaises(ValueError):
            fm_annotation(row, "meta", "data", rgb + 1)
        regenerated = fm_annotation(row, "meta", "data", rgb + 1, rerendered=True)
        self.assertFalse(regenerated["fm_exact_rgb"])
        self.assertEqual(regenerated["fm_loss_score"], row["fm_loss_score"])
        with self.assertRaisesRegex(ValueError, "Stale"):
            fm_annotation(row, "meta", "different", rgb, rerendered=True)
        missing = {"fm_unavailable": "short window"}
        eligibility(
            missing,
            {"case": "x", "split": "train", "stats_sha256": "s"},
            set(),
            "s",
            True,
        )
        self.assertTrue(missing["accepted"])
