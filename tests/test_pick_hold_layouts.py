import unittest
from collections import Counter
from dataclasses import fields, replace

import numpy as np

from partymimic.evokeypoint.pick_hold.layouts import proposals
from partymimic.evokeypoint.pick_hold.plan import Layout
from partymimic.evokeypoint.pick_hold.scene import ASSETS, TABLE_SIZE


class TestMixedProposals(unittest.TestCase):
    def test_balance_and_seed(self):
        rows = list(proposals())
        self.assertEqual(rows, list(proposals()))
        self.assertNotEqual(rows[0], next(proposals(seed=100)))
        self.assertEqual(len(rows), 480)
        self.assertEqual(len({r["proposal_id"] for r in rows}), len(rows))
        self.assertEqual(len(list(proposals(per_asset=2))), 2 * len(ASSETS))
        for n in (-2, 0, 3):
            with self.assertRaises(ValueError):
                list(proposals(per_asset=n))

        def bins(r):
            return int((r["gap"] * 100 - 25) // 5), int((r["right"] - 0.05) * 15)

        overall = Counter()
        for a in ASSETS:
            for group in ("near", "far"):
                subset = [r for r in rows if r["asset"] == a and r["group"] == group]
                self.assertEqual(len(subset), 60)
                self.assertEqual(
                    Counter(bins(r)[1] for r in subset), {0: 20, 1: 20, 2: 20}
                )
                if group == "far":
                    counts = Counter(bins(r)[0] for r in subset)
                    self.assertEqual(set(counts), set(range(7)))
                    self.assertEqual(sorted(counts.values()), [8, 8, 8, 9, 9, 9, 9])
                    self.assertEqual(len({bins(r) for r in subset}), 21)
                    overall.update(counts)
        self.assertEqual(sorted(overall.values()), [34] * 5 + [35] * 2)

    def test_approach_keeps_world_object_and_lateral_offset(self):
        yaw_limits = {"apple": 180, "can": 180, "milk": 12, "bottle": 15}
        for row in proposals():
            reset = Layout(**{field.name: row[field.name] for field in fields(Layout)})
            goal = replace(reset, gap=row["goal_gap"], pelvis_y=row["goal_pelvis_y"])
            self.assertEqual(reset.height, 0.55)
            self.assertLessEqual(abs(np.degrees(reset.heading)), 3)
            self.assertLessEqual(abs(np.degrees(reset.yaw)), yaw_limits[reset.asset])
            self.assertTrue(0.21 <= goal.gap <= 0.25)
            self.assertTrue(0.10 <= reset.depth <= 0.14)
            self.assertLessEqual(abs(reset.lateral) + 0.06, TABLE_SIZE[1] / 2)
            self.assertLessEqual(max(abs(reset.pelvis_y), abs(goal.pelvis_y)), 0.08)
            self.assertTrue(0.05 <= row["right"] <= 0.25)
            self.assertTrue(0.305 <= row["goal_forward"] <= 0.37)
            self.assertEqual(row["appearance_a"], 0)
            self.assertLess(0, row["appearance_b"])
            self.assertLess(row["appearance_b"], row["appearance_c"])
            if row["group"] == "near":
                self.assertEqual(reset, goal)
                self.assertEqual(row["nominal_approach"], 0)
            else:
                self.assertTrue(0.25 <= reset.gap <= 0.60)
                self.assertGreater(row["nominal_approach"], 0)
            self.assertAlmostEqual(
                row["nominal_approach"],
                np.linalg.norm(goal.pelvis_xy() - reset.pelvis_xy()),
            )
            np.testing.assert_allclose(
                reset.relative(), [row["reset_forward"], -row["right"]]
            )
            np.testing.assert_allclose(
                goal.relative(), [row["goal_forward"], -row["right"]]
            )
