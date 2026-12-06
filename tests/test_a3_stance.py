import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.stance import (
    MAX_CORRECTED_WIDTH_M,
    MAX_POSITION_CORRECTIONS,
    MAX_WIDTH_STEPS,
    REACH_WIDTH_M,
    SQUAT_TICKS,
    ankle_width,
    join_low_reach,
    next_station_step,
    squat_readiness,
    step_result,
    widening_step,
    width_target,
)


class LowStanceStepTest(unittest.TestCase):
    def test_low_handoff_lowers_tucked_wrists_before_reaching_on_loaded_feet(self):
        start = np.zeros((1, 6, 7))
        start[:, :, 3] = 1.0
        start[0, 0, 2] = 0.78
        start[0, 3, :3] = [0.15, -0.12, 0.76]
        goal = start.copy()
        goal[0, 0, 2] -= 0.08
        goal[0, 3, :3] += [0.20, -0.10, -0.25]
        stance = np.ones((1, 2), dtype=bool)
        poses, planted, manipulation = join_low_reach(start, stance, goal, stance)
        squat = poses[: SQUAT_TICKS + 1]
        np.testing.assert_allclose(
            squat[:, 4:], np.repeat(start[:, 4:], len(squat), axis=0)
        )
        np.testing.assert_allclose(
            squat[:, 3, :3] - squat[:, 0, :3],
            np.repeat(start[:, 3, :3] - start[:, 0, :3], len(squat), axis=0),
        )
        np.testing.assert_allclose(poses[manipulation], goal[0])
        self.assertTrue(planted.all())
        rows = [{"actual": p, "foot_ground_N": np.array([120.0, 150.0])} for p in squat]
        self.assertTrue(squat_readiness(rows, 0, 0.08)["passed"])
        rows[-4]["foot_ground_N"][0] = 2
        self.assertFalse(squat_readiness(rows, 0, 0.08)["passed"])
        rows[-4]["foot_ground_N"][0] = 120
        rows[-1]["actual"][4, 1] += 0.002
        self.assertFalse(squat_readiness(rows, 0, 0.08)["checks"]["quiet_ankles"])

    def test_replans_from_measured_residuals_until_station_or_budget(self):
        self.assertEqual(next_station_step(False, True, 0, 0), "position")
        self.assertEqual(
            next_station_step(False, False, MAX_POSITION_CORRECTIONS, 0), "exhausted"
        )
        self.assertEqual(
            next_station_step(True, True, MAX_POSITION_CORRECTIONS, 1), "width"
        )
        self.assertEqual(next_station_step(True, True, 0, MAX_WIDTH_STEPS), "exhausted")
        self.assertIsNone(
            next_station_step(True, False, MAX_POSITION_CORRECTIONS, MAX_WIDTH_STEPS)
        )
        self.assertEqual(width_target(None, 0.1658), REACH_WIDTH_M)
        self.assertEqual(width_target(None, 0.175), REACH_WIDTH_M)
        self.assertGreater(width_target(None, 0.1886), 0.23)
        self.assertLess(width_target(None, 0.1886), 0.24)
        self.assertAlmostEqual(width_target(None, 0.20), 0.225)
        self.assertAlmostEqual(
            width_target({"target_width_m": 0.25, "after_width_m": 0.17}, 0.17),
            MAX_CORRECTED_WIDTH_M,
        )
        poses = np.zeros((6, 7))
        poses[:, 3] = 1
        poses[4:, 1] = [0.10, -0.07]
        corrected, _, swing = widening_step(
            poses, [0, 0], 0.08, target_width=MAX_CORRECTED_WIDTH_M
        )
        self.assertAlmostEqual(ankle_width(corrected[-1]), MAX_CORRECTED_WIDTH_M)
        np.testing.assert_array_equal(corrected[0], poses)
        np.testing.assert_array_equal(corrected[-1, 5 - swing], poses[5 - swing])

    def test_one_outward_swing_preserves_the_support_foot_and_station(self):
        poses = np.zeros((6, 7))
        poses[:, 3:] = Rotation.from_euler("z", np.pi / 2).as_quat(scalar_first=True)
        poses[0, :3] = [0.0, 0.0, 0.8]
        poses[4, :3] = [-0.10, -0.03, 0.03]
        poses[5, :3] = [0.03, -0.01, 0.03]
        planned, support, swing = widening_step(poses, poses[0, :2], 0.08)
        self.assertEqual(swing, 1)
        self.assertTrue(support[:, 0].all())
        self.assertTrue((~support[:, 1]).any())
        self.assertAlmostEqual(ankle_width(poses), 0.13)
        self.assertAlmostEqual(ankle_width(planned[-1]), REACH_WIDTH_M)
        np.testing.assert_allclose(
            planned[:, 4], np.broadcast_to(poses[4], planned[:, 4].shape)
        )
        np.testing.assert_allclose(planned[-1, 0], poses[0])
        near_edge, _, _ = widening_step(poses, [0.0, 0.07], 0.08)
        self.assertAlmostEqual(near_edge[-1, 0, 1], 0.05)
        np.testing.assert_allclose(near_edge[:, 4], planned[:, 4])
        rows = [
            {"actual": q, "foot_ground_N": mask.astype(float) * 120.0}
            for q, mask in zip(planned, support, strict=True)
        ]
        plan = {"entry_frame": 0, "final_frame": len(rows) - 1, "swing_side": "right"}
        self.assertTrue(step_result(rows, plan)["passed"])
        rows[-1]["actual"][5, 1] += 0.004
        self.assertFalse(step_result(rows, plan)["settled_double_support"])
        rows[-1]["actual"][5, 1] -= 0.004
        flat = [{**r, "actual": r["actual"].copy()} for r in rows]
        for row in flat:
            row["actual"][5, 2] = poses[5, 2]
        self.assertFalse(step_result(flat, plan)["passed"])
        for row in rows:
            row["foot_ground_N"][1] = 120.0
        self.assertFalse(step_result(rows, plan)["passed"])
        rows[-1]["foot_ground_N"][0] = 0.0
        self.assertFalse(step_result(rows, plan)["settled_double_support"])
