import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.stance import (
    REACH_WIDTH_M,
    ankle_width,
    step_result,
    widening_step,
)


class LowStanceStepTest(unittest.TestCase):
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
