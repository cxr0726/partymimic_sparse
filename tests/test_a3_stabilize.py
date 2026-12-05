"""Numerical invariants of the compact A-3 support and approach planner."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class ApproachTest(unittest.TestCase):
    def test_support_pins_and_recover_grasp_anchor(self):
        from partymimic.evokeypoint.stabilize import retarget_approach

        # Left and right feet straddle the body and travel 30 cm toward the table.
        duration = 300
        poses = np.zeros((duration, 6, 7))
        poses[:, :, 3] = 1.0
        poses[:, 0, 2] = 0.78
        poses[:, 3, :3] = [0.12, -0.17, 0.81]
        poses[:, 4:, 2] = 0.035
        poses[:, 4:, 1] = [0.12, -0.12]
        poses[:, :, 0] += np.linspace(0, 0.30, duration)[:, None]
        stance = np.ones((duration, 2), dtype=bool)
        planned, support = retarget_approach(
            poses,
            stance,
            200,
            grasp=260,
            milk_pose=np.array([0.48, -0.17, 0.70, 1.0, 0.0, 0.0, 0.0]),
        )
        for side in range(2):
            active = support[:199, side] & support[1:200, side]
            step = np.linalg.norm(np.diff(planned[:200, 4 + side, :3], axis=0), axis=-1)
            self.assertLess(step[active].max(), 1e-8)
            self.assertGreater(planned[:200, 4 + side, 2].max(), 0.07)
            self.assertTrue((~support[:200, side]).any())
        self.assertTrue(support[:200].any(axis=1).all())
        np.testing.assert_allclose(planned[0], poses[0])
        np.testing.assert_allclose(planned[260:], poses[260:])


if __name__ == "__main__":
    unittest.main()
