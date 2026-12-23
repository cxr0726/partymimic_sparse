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
