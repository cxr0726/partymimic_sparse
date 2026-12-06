"""Numerical invariants of the compact A-3 support and approach planner."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class ApproachTest(unittest.TestCase):
    def test_low_grasp_ik_moves_a_close_leg_away_from_the_fixed_bin(self):
        import mujoco as mj

        from partymimic.evokeypoint.stabilize import WalkingIK

        model = mj.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <body><joint type="slide" axis="1 0 0"/><geom name="leg" size=".05"/></body>
              <geom name="bin_wall" size=".05" pos=".12 0 0"/>
            </worldbody></mujoco>
        """)
        ik = object.__new__(WalkingIK)
        ik.model, ik.data = model, mj.MjData(model)
        ik.vidx, ik.pairs = np.array([0]), []
        ik.knee_bin_pairs = [(model.geom("leg").id, model.geom("bin_wall").id)]
        support = np.zeros((1, 7))
        mj.mj_forward(model, ik.data)
        rows, lower, _ = ik._constraints(support)
        # The measured gap is 2 cm. A step toward the wall violates the
        # required outward recovery, and a 3 mm step away satisfies it.
        self.assertEqual(len(rows), 1)
        self.assertLess(rows[0][0] * 0.003, lower[0])
        self.assertGreaterEqual(rows[0][0] * -0.003, lower[0] - 1e-10)
        ik.data.qpos[0] -= 0.1
        mj.mj_forward(model, ik.data)
        self.assertEqual(ik._constraints(support)[0], [])

    def test_low_thigh_table_clearance_uses_the_pair_specific_margin(self):
        import mujoco as mj

        from partymimic.evokeypoint.ik import WholeBodyIK

        model = mj.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <body><joint type="slide" axis="1 0 0"/><geom name="thigh" size=".05"/></body>
              <geom name="table" size=".05" pos=".151 0 0"/>
            </worldbody></mujoco>
        """)
        ik = object.__new__(WholeBodyIK)
        ik.model, ik.data, ik.vidx = model, mj.MjData(model), np.array([0])
        leg, table = model.geom("thigh").id, model.geom("table").id
        mj.mj_forward(model, ik.data)
        # At a 51 mm gap the standard 8 mm pair is outside the query range;
        # the low-pick thigh needs another 4 mm away from the table.
        ik.pairs = [(leg, table, 0.008)]
        ik.thigh_table_pairs = {(leg, table)}
        self.assertEqual(ik._constraints([])[0], [])
        rows, lower, _ = ik._constraints([], reserve_thigh_clearance=True)
        self.assertAlmostEqual(lower[0], 0.004)
        self.assertAlmostEqual(rows[0][0], -1.0)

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
        via_distance = np.linalg.norm(walk[:, 0, :2] - via, axis=1)
        self.assertLess(via_distance.min(), 1e-9)
        via_pose = walk[np.flatnonzero(via_distance < 1e-9)[-1]]
        self.assertAlmostEqual(np.linalg.norm(via_pose[4, :2] - via_pose[5, :2]), 0.21)
        self.assertAlmostEqual(np.linalg.norm(walk[-1, 4, :2] - walk[-1, 5, :2]), 0.27)
        transit, _, _ = planar_approach(
            start, stand, anchor, path_xy=[via], station_width=None
        )
        self.assertAlmostEqual(
            np.linalg.norm(transit[-1, 4, :2] - transit[-1, 5, :2]), 0.21
        )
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

    def test_long_straight_approach_has_one_continuous_swing_sequence(self):
        from partymimic.evokeypoint.walking import planar_approach

        measured = np.zeros((6, 7))
        measured[:, 3] = 1
        measured[0, 2] = 0.78
        measured[4:, 1:3] = [[0.10, 0.035], [-0.10, 0.035]]
        anchor = np.array([0.0, 0.0, 0.65, 1.0, 0.0, 0.0, 0.0])
        stand = {"xy": [1.75, -0.10], "yaw": 0.15, "xy_tol": 0.08, "yaw_tol_deg": 12}
        walk, support, goal = planar_approach(measured, stand, anchor)
        np.testing.assert_allclose(walk[-1, 0, :2], goal[:2], atol=1e-9)
        self.assertTrue(support.any(axis=1).all())
        airborne = np.flatnonzero(~support.all(axis=1))
        # Double support is short between alternating swings. The final
        # settling interval is excluded from this interior cadence check.
        self.assertLessEqual(np.diff(airborne).max(), 10)
        for side in (0, 1):
            pinned = support[:-1, side] & support[1:, side]
            np.testing.assert_allclose(
                np.diff(walk[:, 4 + side, :3], axis=0)[pinned], 0, atol=1e-9
            )
        # Through the middle of the transit each successive supporting foot is
        # ahead of the previous one, with no artificial stop-and-collect legs.
        swings = np.where(
            np.diff(np.r_[False, ~support.all(axis=1), False].astype(int)) == -1
        )[0]
        swing_side = np.argmin(support[swings - 1], axis=1)
        steps = walk[swings, 4 + swing_side, 0]
        self.assertGreater(np.diff(steps[2:-2]).min(), 0.06)

    def test_clearance_retry_only_retracts_open_wrist_inside_handoff(self):
        from partymimic.evokeypoint.walking import retract_handoff

        poses = np.zeros((11, 6, 7))
        poses[..., 3] = 1.0
        original = poses.copy()
        retract_handoff(poses, 2, 8, np.array([0.0, 0.5]), 0.075)
        np.testing.assert_array_equal(poses[:3], original[:3])
        np.testing.assert_array_equal(poses[8:], original[8:])
        np.testing.assert_array_equal(
            poses[:, [0, 1, 2, 4, 5]], original[:, [0, 1, 2, 4, 5]]
        )
        np.testing.assert_array_equal(poses[:, 3, 2:], original[:, 3, 2:])
        np.testing.assert_allclose(poses[5, 3, :2], [0, -0.075])

    def test_remaining_distance_scales_landing_advances_and_respects_turns(self):
        from partymimic.evokeypoint.walking import _landing_progress

        # At or inside 0.80 m the original approach pacing remains intact.
        np.testing.assert_equal(
            _landing_progress(0.80, 0), np.minimum(1, np.arange(1, 9) / 7)
        )
        # Tiny paths and pure rotation retain paired terminal foot placement.
        np.testing.assert_equal(_landing_progress(0.15, 0), [1, 1])
        np.testing.assert_equal(_landing_progress(0, 0.7), [0.5, 0.5, 1, 1])
        distance = 2.0
        progress = _landing_progress(distance, 0)
        self.assertEqual(len(progress) % 2, 0)
        np.testing.assert_equal(progress[-2:], [1, 1])
        remaining = distance * (1 - np.r_[0, progress[:-1]])
        advances = -np.diff(remaining)
        far = advances[remaining[1:] >= 1.07]
        near = advances[remaining[:-1] <= 0.80]
        self.assertGreater(far.min(), 1.5 * near.max())
        self.assertTrue((advances > 0).all())
        self.assertLess(len(progress), 2 * np.ceil(distance / 0.20))
        # Near the boundary, turning can set the foot count before translation.
        turning = _landing_progress(0.85, np.pi)
        self.assertGreaterEqual(len(turning), 2 * np.ceil(np.pi / 0.45))

    def test_forward_cruise_removes_longitudinal_stagger_only(self):
        from partymimic.evokeypoint.walking import _cruise_foot_offsets

        start = np.zeros((6, 7))
        start[4:, :2] = [[-0.10, 0.10], [0.0, -0.10]]
        end = start.copy()
        end[:, 0] += 2
        end[4:, 0] += [-0.01, 0.01]
        phases = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.0])
        offsets = _cruise_foot_offsets(start, end, phases, 0)
        np.testing.assert_array_equal(offsets[[0, -2, -1]], 0)
        np.testing.assert_array_equal(offsets[:, 1], 0)  # preserves stance width
        for i in (1, 2):
            foot = 4 + i % 2
            p = phases[i]
            original = (1 - p) * start[foot, 0] + p * end[foot, 0]
            center = (1 - p) * start[4:, 0].mean() + p * end[4:, 0].mean()
            self.assertAlmostEqual(original + offsets[i, 0], center)
        self.assertLess(abs(offsets[3, 0]), abs(offsets[1, 0]))  # station blend
        near = end.copy()
        near[:, 0] -= 1.2
        self.assertIsNone(_cruise_foot_offsets(start, near, phases, 0))
        sideways = start.copy()
        sideways[:, 1] += 2
        np.testing.assert_array_equal(
            _cruise_foot_offsets(start, sideways, phases, 0), 0
        )


if __name__ == "__main__":
    unittest.main()
