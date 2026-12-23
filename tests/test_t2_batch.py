"""Exercise the T2 retry, resume and publication contract without running physics."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from partymimic.evokeypoint.t2 import batch


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for subdir in ("runs", "timings", "renders"):
            (self.root / subdir).mkdir()
        slots = patch.object(batch, "EXTENDED_SLOTS", 2)
        slots.start()
        self.addCleanup(slots.stop)
        skill = patch("partymimic.evokeypoint.t2.demo.load_skill", return_value={})
        skill.start()
        self.addCleanup(skill.stop)

    def collect(self, skill, out, *, seed, layout_index, layout_profile, refine_rounds):
        out.mkdir()
        slot = layout_index % 2
        report = {
            "randomization": {
                "seed": seed,
                "slot": slot,
                "index": layout_index,
                "profile": layout_profile,
                "lateral_strip": 1 - slot,
            },
            "refinement": {"rounds": refine_rounds},
            "accepted": layout_index != 0,
            "trial": {"failures": ["settled"] if layout_index == 0 else []},
        }
        (out / "report.json").write_text(json.dumps(report))
        return report

    def test_failed_trial_survives_restart_and_counts_toward_rate(self):
        with patch(
            "partymimic.evokeypoint.t2.collector.collect", side_effect=self.collect
        ) as collect:
            with self.assertRaisesRegex(RuntimeError, "No accepted"):
                batch.collect_slot(self.root, 42, 0, 1)
            with self.assertRaisesRegex(ValueError, "one success"):
                batch._inventory(self.root, 42)
            one = batch.collect_slot(self.root, 42, 1, 2)
            zero = batch.collect_slot(self.root, 42, 0, 2)
            self.assertEqual(zero.name, "case_0002")
            # Restart at the boundary after renaming a complete run.
            (self.root / "timings/case_0002.json").unlink()
            self.assertEqual(zero, batch.collect_slot(self.root, 42, 0, 2))
            self.assertEqual(collect.call_count, 3)
        self.assertEqual(batch._inventory(self.root, 42)[1], [zero, one])
        with self.assertRaisesRegex(ValueError, "Unexpected configuration"):
            batch._inventory(self.root, 41)
        with patch(
            "partymimic.evokeypoint.t2.export.finalize",
            return_value={"total_frames": 120},
        ):
            report = batch.publish(self.root, self.root / "out", 42)
        self.assertEqual(report["success_rate"], 2 / 3)
        self.assertEqual(report["first_try_successes"], 1)
        self.assertEqual(report["failed_cases"], [0])
        self.assertAlmostEqual(report["demo_duration_s"], 2.4)

    def test_missing_attempt_or_duplicate_strip_cannot_publish(self):
        with patch(
            "partymimic.evokeypoint.t2.collector.collect", side_effect=self.collect
        ):
            a = batch.collect_slot(self.root, 42, 0, 2)
            batch.collect_slot(self.root, 42, 1, 2)
        missed = self.root / "runs/case_0000"
        missed.rename(self.root / "omitted")
        with self.assertRaisesRegex(ValueError, "Missing or extra"):
            batch._inventory(self.root, 42)
        (self.root / "omitted").rename(missed)
        report = batch._load(a / "report.json")
        report["randomization"]["lateral_strip"] = 0
        batch._save(a / "report.json", report)
        with self.assertRaisesRegex(ValueError, "one success"):
            batch._inventory(self.root, 42)
