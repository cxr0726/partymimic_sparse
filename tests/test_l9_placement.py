"""Bakes a bounded pre-release correction only when replay confirms a held apple."""

import unittest

import numpy as np

from partymimic.evokeypoint.l9.placement import (
    apple_centering_depth_offsets,
    apple_centering_offsets,
    apple_grasp_offsets,
    apple_release_offsets,
    wrist_phase_ids,
)


class OfflinePlacementTest(unittest.TestCase):
    def test_centering_offsets_only_the_active_wrist_toward_the_measured_apple(self):
        pose = np.zeros((6, 7))
        pose[:, 3] = 1
        # Turn the across-finger Z axis into world X.
        pose[3, 3:] = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
        command = np.repeat(pose[None], 120, axis=0)
        rows = [{"actual": pose, "apple": np.array([0.037, 0, 0, 1, 0, 0, 0])} for _ in command]
        offsets, report = apple_centering_offsets(
            command, rows, 55, 105, 22, 1, (np.zeros(3), np.array([0, 0, 1])),
        )
        self.assertAlmostEqual(report["initial_lateral_error_m"], 0.037)
        np.testing.assert_allclose(offsets[55, 1], [0.022, 0, 0], atol=1e-10)
        np.testing.assert_array_equal(offsets[:, 0], 0)
        np.testing.assert_array_equal(offsets[:23], 0)
        np.testing.assert_array_equal(offsets[97:], 0)

    def test_depth_offset_uses_the_residual_and_the_command_heading(self):
        pose = np.zeros((6, 7))
        pose[:, 3] = 1
        # Span is world X, so depth is world Y. The command frame is yawed 90 degrees.
        command_pose = pose.copy()
        root2 = np.sqrt(0.5)
        command_pose[0, 3:] = [root2, 0, 0, root2]
        command = np.repeat(command_pose[None], 120, axis=0)
        geometry = np.zeros(3), np.array([1, 0, 0])
        apple = np.array([0.037, 0.015, 0, 1, 0, 0, 0])
        rows = [{"actual": pose, "apple": apple} for _ in command]
        offsets, report = apple_centering_depth_offsets(command, rows, 55, 105, 22, 1, geometry)
        self.assertAlmostEqual(report["depth_from_m"], 0.015)
        self.assertAlmostEqual(report["depth_shift_m"], 0.012)
        np.testing.assert_allclose(offsets[55, 1], [-0.012, 0, 0], atol=1e-10)
        np.testing.assert_array_equal(offsets[:, 0], 0)
        np.testing.assert_array_equal(offsets[:23], 0)
        np.testing.assert_array_equal(offsets[97:], 0)

        apple[1] = -0.025
        offsets, report = apple_centering_depth_offsets(command, rows, 55, 105, 22, 1, geometry)
        self.assertAlmostEqual(report["depth_shift_m"], -0.016)
        np.testing.assert_allclose(offsets[55, 1], [0.016, 0, 0], atol=1e-10)
        apple[1] = 0.004
        self.assertIsNone(apple_centering_depth_offsets(command, rows, 55, 105, 22, 1, geometry)[0])

    def test_release_moves_apple_towards_pocket_and_preserves_other_wrist(self):
        release = 45
        # Basket x faces world y. Local (-0.104, -0.025, 0.116) -> world.
        root2 = np.sqrt(0.5)
        basket = np.array([0, 0, 0, root2, 0, 0, root2])
        rows = [
            {
                "apple": np.array([0.025, -0.104, 0.116, 1, 0, 0, 0]),
                "basket": basket,
                "basket_on_table": True,
                "apple_right_N": 6.0,
            }
            for _ in range(80)
        ]
        offsets, report = apple_release_offsets(rows, release, 1)
        np.testing.assert_allclose(
            report["requested_apple_delta_basket_m"], [0.038, 0, -0.011]
        )
        np.testing.assert_allclose(offsets[release, 1], [0, 0.038, -0.011], atol=1e-9)
        np.testing.assert_array_equal(offsets[:, 0], 0)
        np.testing.assert_array_equal(offsets[: release - 29], 0)
        np.testing.assert_array_equal(offsets[release + 21 :], 0)
        for row in rows:
            row["apple_right_N"] = 0.0
        self.assertIsNone(apple_release_offsets(rows, release, 1))

    def test_grasp_removes_common_scene_translation(self):
        actual = np.zeros((6, 7))
        posed = actual.copy()
        posed[3, :3] = [1.08, 0.98, 1.0]
        teacher = [{"actual": posed, "apple": np.ones(7)} for _ in range(100)]
        replay = [{"actual": actual, "apple": np.zeros(7)} for _ in range(100)]
        offsets, delta = apple_grasp_offsets(teacher, replay, 44, 1)
        np.testing.assert_allclose(delta, [0.08, -0.02, 0])
        np.testing.assert_allclose(offsets[44, 1], delta)
        np.testing.assert_array_equal(offsets[:, 0], 0.0)
        np.testing.assert_array_equal(offsets[:12], 0.0)
        np.testing.assert_array_equal(offsets[96:], 0.0)

    def test_phases_split_apple_and_basket_operations_on_same_side(self):
        phases = wrist_phase_ids(
            105,
            {
                "manip_start_frame": 10,
                "carry_start_frame": 35,
                "carry_arrival_frame": 52,
            },
            {"basket_release": 61, "basket_settle": 72, "apple_release": 88},
            0,
            0,
        )
        np.testing.assert_array_equal(phases[10:35, 0], 1)
        np.testing.assert_array_equal(phases[35:53], 0)
        np.testing.assert_array_equal(phases[53:72, 0], 2)
        np.testing.assert_array_equal(phases[72:104, 0], 3)
        np.testing.assert_array_equal(phases[:, 1], 0)


if __name__ == "__main__":
    unittest.main()
