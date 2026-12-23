"""Paired comparison must not hide mismatched starts or rejected layouts."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.data.compare_t2 import AXES, DIAGONALS, compare


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.before, self.after, self.out = [
            Path(tmp.name) / k for k in ("b", "a", "out")
        ]

    @staticmethod
    def case(root, i, frames=4, initial=0, seed=4, accepted=True):
        p = root / f"case_{i}"
        p.mkdir(parents=True)
        trial = {
            "accepted": accepted,
            "failures": [] if accepted else ["right_hand_lift"],
            "huscale": {"passed": True},
            "terminal_peak_speed_mps": 0.012,
            "grip": {
                "four_or_more_links_fraction": 0.9,
                "median_palm_clearance_m": 0.002,
            },
            "max_grip_gap_ticks": 1,
        }
        report = {
            "task": "T2",
            "seed": seed,
            "spawn": [1],
            "anchors": {"bottle": [2]},
            "randomization": {"index": i},
            "control_hz": 50,
            "physics_hz": 200,
            "frames": frames,
            "duration_s": frames / 50,
            "accepted": accepted,
            "trial": trial,
        }
        if accepted:
            alternate = {**trial, "terminal_peak_speed_mps": 0.025}
            report["vla_replay"] = {
                "variants": {
                    "50_15": {"passed": True, "task": trial},
                    "50_20": {"passed": True, "task": alternate},
                }
            }
            probes = {
                f"{axis}_{cm}cm": {"passed": cm == 1 or axis != "left"}
                for cm in (1, 2)
                for axis in AXES
            }
            (p / "grasp_check.json").write_text(
                json.dumps({"baseline": {"passed": True}, "trials": probes})
            )
            np.savez(
                p / "reference_1d.npz",
                initial_state=[initial],
                control_hz=50,
                cmd_ref_kp_pose_w=np.zeros((frames, 6, 7)),
                cmd_hand=np.zeros((frames, 2)),
            )
        (p / "report.json").write_text(json.dumps(report))

    def test_different_lengths_and_all_three_terminal_speeds(self):
        self.case(self.before, 0)
        self.case(self.after, 0, frames=6)
        result = compare(self.before, self.after, self.out)
        self.assertEqual(result["invalid"], {})
        self.assertEqual(result["delta"]["frames"], 2)
        self.assertEqual(result["after"]["passed_1cm"], 6)
        self.assertEqual(result["after"]["passed_2cm"], 5)
        self.assertEqual(result["before"]["max_terminal_speed_cm_s"], 2.5)
        self.assertEqual(result["after"]["diagonal_probes_per_distance"], 0)
        with (self.out / "cases.csv").open() as f:
            self.assertEqual(
                next(csv.DictReader(f))["before_failed_probes"], "left_2cm"
            )

    def test_diagonals_require_both_sides_and_separate_totals(self):
        self.case(self.before, 0)
        self.case(self.after, 0)
        data = json.dumps(
            {
                "baseline": {"passed": True},
                "trials": {
                    f"{a}_{cm}cm": {"passed": True} for a in DIAGONALS for cm in (1, 2)
                },
            }
        )
        (self.before / "case_0/diagonal.json").write_text(data)
        result = compare(self.before, self.after, self.out)
        self.assertIn("diagonal", result["invalid"]["case_0"])
        (self.after / "case_0/diagonal.json").write_text(data)
        result = compare(self.before, self.after, self.out)
        self.assertEqual(result["before"]["diagonal_probes_per_distance"], 4)
        self.assertEqual(result["after"]["diagonal_passed_2cm"], 4)
        self.assertEqual(result["after"]["passed_2cm"], 5)

    def test_invalid_pairs_and_real_rejections_are_distinct(self):
        for i in range(4):
            self.case(self.before, i)
        self.case(self.after, 0, initial=1)
        self.case(self.after, 1, seed=2)
        self.case(self.after, 2, accepted=False)
        result = compare(self.before, self.after, self.out, count=5)
        self.assertIn("initial_state", result["invalid"]["case_0"])
        self.assertIn("seed", result["invalid"]["case_1"])
        self.assertIn("case_3", result["invalid"])
        self.assertIn("case_4", result["invalid"])
        self.assertEqual(result["rejected"]["after"], ["case_2"])
        self.assertEqual(result["after"]["pass_pct"], 0)
        self.assertEqual(result["before"]["pass_pct"], 100)
        self.assertEqual(result["before"]["paired_successes"], 0)
        self.assertEqual(len(json.loads((self.out / "cases.json").read_text())), 5)
