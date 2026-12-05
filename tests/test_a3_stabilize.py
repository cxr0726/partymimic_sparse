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

    def test_planar_walk_follows_waypoints_with_body_fixed_wrists(self):
        from scipy.spatial.transform import Rotation

        from partymimic.evokeypoint.walking import (
            arrival,
            join_manipulation,
            planar_approach,
        )

        start = np.zeros((6, 7))
        start[:, 3] = 1
        start[0, 2] = 0.78
        start[2:4, :3] = [[0.12, 0.15, 0.81], [0.12, -0.15, 0.81]]
        start[4:, 1:3] = [[0.10, 0.035], [-0.10, 0.035]]
        anchor = np.array([0.5, 0.0, 0.66, 1, 0, 0, 0])
        stand = {"xy": [-0.25, 0.05], "yaw": 0.15, "xy_tol": 0.08, "yaw_tol_deg": 12}
        via = [0.12, -0.02]
        walk, stance, goal = planar_approach(start, stand, anchor, path_xy=[via])
        self.assertLess(np.min(np.linalg.norm(walk[:, 0, :2] - via, axis=1)), 1e-9)
        np.testing.assert_allclose(walk[0], start)
        np.testing.assert_allclose(walk[-1, 0, :2], [0.25, 0.05])
        self.assertTrue(arrival(walk[-1, 0], goal, stand)["passed"])
        self.assertFalse(arrival(start[0], goal, stand)["passed"])
        landing = walk[-1, 0].copy()
        landing[0] += 0.015
        self.assertTrue(arrival(landing, goal, stand)["passed"])
        self.assertFalse(arrival(landing, goal, {**stand, "xy_tol": 0.01})["passed"])
        landing[3:] = Rotation.from_euler("z", goal[2] + np.deg2rad(2)).as_quat(
            scalar_first=True
        )
        self.assertFalse(
            arrival(landing, goal, {**stand, "yaw_tol_deg": 1.0})["passed"]
        )
        self.assertTrue(stance.any(axis=1).all())
        # A rotated room preserves which foot swings first and the body-relative gait.
        spin = Rotation.from_euler("z", 2.0)
        rotated_start = start.copy()
        rotated_start[:, :3] = spin.apply(start[:, :3])
        rotated_start[:, 3:] = (
            spin * Rotation.from_quat(start[:, 3:], scalar_first=True)
        ).as_quat(scalar_first=True)
        rotated_anchor = np.r_[spin.apply(anchor[:3]), spin.as_quat(scalar_first=True)]
        rotated_walk, rotated_stance, _ = planar_approach(
            rotated_start, stand, rotated_anchor, path_xy=[spin.apply([*via, 0])[:2]]
        )
        np.testing.assert_array_equal(rotated_stance, stance)
        np.testing.assert_allclose(
            rotated_walk[..., :3],
            spin.apply(walk[..., :3].reshape(-1, 3)).reshape(walk.shape[:-1] + (3,)),
            atol=1e-8,
        )
        for side in range(2):
            keep = stance[:-1, side] & stance[1:, side]
            np.testing.assert_allclose(
                np.diff(walk[:, 4 + side, :3], axis=0)[keep], 0, atol=1e-9
            )
        for body in [2, 3]:
            heading = Rotation.from_quat(walk[:, 0, 3:], scalar_first=True)
            local = heading.inv().apply(walk[:, body, :3] - walk[:, 0, :3])
            np.testing.assert_allclose(
                local,
                np.tile(start[body, :3] - start[0, :3], (len(walk), 1)),
                atol=1e-9,
            )
            relative = heading.inv() * Rotation.from_quat(
                walk[:, body, 3:], scalar_first=True
            )
            np.testing.assert_allclose(relative.magnitude(), 0, atol=1e-9)
        manip = np.repeat(walk[-1:, :, :], 10, axis=0)
        manip[:, 3, :3] += [0.18, 0, -0.04]
        target, mask, pick = join_manipulation(
            walk, stance, manip, np.ones((10, 2), bool)
        )
        np.testing.assert_array_equal(target[: len(walk)], walk)
        np.testing.assert_array_equal(target[pick:], manip)
        self.assertTrue(mask[len(walk) : pick].all())


if __name__ == "__main__":
    unittest.main()
