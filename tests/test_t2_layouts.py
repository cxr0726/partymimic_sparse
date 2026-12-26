"""Balanced sampling in a rotated table frame, independent of local data."""

import unittest

import numpy as np

from partymimic.evokeypoint.t2.layouts import moderate_layout
from partymimic.evokeypoint.walking import _yaw


class T2LayoutTest(unittest.TestCase):
    def setUp(self):
        h = np.sqrt(0.5)
        self.skill = {
            "root_pose": [1, -2, 0.78, 1, 0, 0, 0],
            "anchors": {
                "source_table": [2, -1, 0.375, h, 0, 0, h],
                "target_table": [3, 0, 0.375, 1, 0, 0, 0],
                "box": [3, 0, 0.756, 1, 0, 0, 0],
                "bottle": [1.6, -1.18, 0.8765, h, 0, 0, -h],
            },
        }

    def test_one_draw_per_bin_and_fixed_props(self):
        for index in range(36):
            anchors, spawn, params = moderate_layout(self.skill, 18, index)
            self.assertEqual(index % 6, params["lateral_bin"])
            x, y = params["bottle_table_xy_m"]
            dx, dy = params["spawn_table_delta_xy_m"]
            yaw = params["spawn_delta_yaw_deg"]
            low = -0.36 + index % 6 * 0.12
            self.assertTrue(low <= y < low + 0.12)
            self.assertTrue(-0.21 <= x <= -0.145)
            self.assertTrue(abs(dx) <= 0.10 and abs(dy) <= 0.14 and abs(yaw) <= 8)
            np.testing.assert_allclose(anchors["bottle"][:2], [2 - y, -1 + x])
            np.testing.assert_allclose(spawn[:3], [1 - dy, -2 + dx, 0.78])
            self.assertAlmostEqual(np.rad2deg(_yaw(spawn)), yaw)
            for key, original in self.skill["anchors"].items():
                start = 2 if key == "bottle" else 0
                np.testing.assert_array_equal(anchors[key][start:], original[start:])

    def test_index_stream_independent_of_prior_draws_and_retries(self):
        def sample(seed, index):
            return moderate_layout(self.skill, seed, index)[2]["bottle_table_xy_m"]

        first = sample(3, 5)
        self.assertNotEqual(first, sample(4, 5))
        self.assertNotEqual(first, sample(3, 11))
        self.assertEqual(first, sample(3, 5))
        for seed, index in [(0, -1), (-1, 0)]:
            with self.assertRaises(ValueError):
                sample(seed, index)

    def test_centered_only_changes_lateral_spawn_in_rotated_table_frame(self):
        for index in range(240):  # all slots and the first redraw
            old, original, params = moderate_layout(
                self.skill, 2026122301, index, profile="extended"
            )
            new, spawn, centered = moderate_layout(
                self.skill, 2026122301, index, profile="centered"
            )
            self.assertEqual(centered, dict(params, profile="centered"))
            for name, pose in old.items():
                np.testing.assert_array_equal(new[name], pose)
            _, dy = params["spawn_table_delta_xy_m"]
            # Here the table's local +Y is world -X.
            self.assertAlmostEqual(spawn[0], old["source_table"][0] - dy)
            np.testing.assert_allclose(spawn[1:], original[1:], atol=1e-14)

    def test_extended_balances_successes_including_retries(self):
        strips = []
        starts = []
        for i in range(120):
            a, pose, row = moderate_layout(
                self.skill, 2026122301, i, profile="extended"
            )
            _, _, retry = moderate_layout(
                self.skill, 2026122301, i + 120, profile="extended"
            )
            strip = row["lateral_strip"]
            strips.append(strip)
            self.assertEqual(strip // 20, i % 6)
            self.assertEqual(retry["lateral_strip"], strip)
            self.assertEqual(retry["slot"], i)
            self.assertNotEqual(
                row["spawn_table_delta_xy_m"], retry["spawn_table_delta_xy_m"]
            )
            for sample in (row, retry):
                x, y = sample["bottle_table_xy_m"]
                self.assertTrue(-0.21 <= x <= -0.145)
                self.assertEqual(int((y + 0.36) / 0.006), strip)
            dx, dy = row["spawn_table_delta_xy_m"]
            angle = row["spawn_delta_yaw_deg"]
            starts.append((dx, dy, angle))
            np.testing.assert_allclose(pose[:2], [1 - dy, -2 + dx])
            self.assertAlmostEqual(np.rad2deg(_yaw(pose)), angle)
            np.testing.assert_array_equal(a["box"], self.skill["anchors"]["box"])
        self.assertEqual(sorted(strips), list(range(120)))
        self.assertTrue(np.all(np.min(starts, axis=0) >= [-0.40, -0.14, -12]))
        self.assertTrue(np.all(np.max(starts, axis=0) <= [0.10, 0.14, 12]))
        self.assertLess(np.min(starts, axis=0)[0], -0.35)
        self.assertGreater(np.max(starts, axis=0)[2], 10)
        with self.assertRaises(ValueError):
            moderate_layout(self.skill, 0, 0, profile="unknown")
