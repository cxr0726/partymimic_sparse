"""L-9 offline station and wrist changes preserve the original task anchors."""

import unittest
from importlib.util import find_spec

import numpy as np
from scipy.spatial.transform import Rotation


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class OfflineReplanTest(unittest.TestCase):
    def test_swing_starts_from_held_pose_and_keeps_planned_landing(self):
        from partymimic.evokeypoint.ik import _anchor_swing, rotation
        from partymimic.evokeypoint.skill import _quintic

        u = np.linspace(0, 1, 20)
        nominal = np.c_[
            -1.06 + 0.30 * _quintic(u),
            np.full_like(u, 0.10),
            0.034 + 0.10 * np.sin(np.pi * u) ** 2,
            Rotation.from_euler("z", (0.10 + 0.13 * u)[:, None]).as_quat(scalar_first=True),
        ]
        original = nominal.copy()
        held = np.r_[[-0.926, 0.1, 0.035], Rotation.from_euler("z", -0.08).as_quat(scalar_first=True)]
        anchored = _anchor_swing(nominal, held)

        np.testing.assert_allclose(anchored[0, :3], held[:3])
        np.testing.assert_allclose(anchored[-1, :3], nominal[-1, :3])
        self.assertLess((rotation(anchored[0, 3:]) * rotation(held[3:]).inv()).magnitude(), 1e-12)
        self.assertLess((rotation(anchored[-1, 3:]) * rotation(nominal[-1, 3:]).inv()).magnitude(), 1e-12)
        self.assertTrue((np.diff(anchored[:, 0]) > 0).all())
        self.assertGreater(anchored[:, 2].max(), 0.13)
        np.testing.assert_array_equal(nominal, original)

    def test_world_station_correction_is_local_to_yawed_anchor(self):
        from partymimic.evokeypoint.l9.collector import _adjusted_station, _station_goal

        rot = Rotation.from_euler("z", 90, degrees=True).as_quat(scalar_first=True)
        anchor = np.r_[2.0, 4.0, 0, rot]
        stand = {"xy": [0.6, -0.3], "yaw": 0.3, "xy_tol": 0.1}
        delta = np.array([0.07, -0.12])
        adjusted = _adjusted_station(stand, anchor, delta)
        np.testing.assert_allclose(
            _station_goal(adjusted, anchor) - _station_goal(stand, anchor),
            [*delta, 0.0],
        )
        self.assertEqual(stand["xy"], [0.6, -0.3])
        self.assertEqual(adjusted["xy_tol"], stand["xy_tol"])

    def test_retimed_poses_do_not_interpolate_a_moving_foot_as_planted(self):
        from partymimic.evokeypoint.l9.collector import _retime_walk

        poses = np.zeros((52, 6, 7))
        poses[..., 3] = 1.0
        support = np.ones((52, 2), dtype=bool)
        support[8:42, 0] = False
        poses[8:42, 4, 0] = np.linspace(0, 0.25, 34)
        poses[42:, 4, 0] = 0.25
        poses[42:, 0, 0] = 0.16
        for pace in (0.86, 1.23):
            result, stance = _retime_walk(poses, support, pace)
            np.testing.assert_allclose(result[0], poses[0])
            np.testing.assert_allclose(result[-1], poses[-1])
            self.assertNotEqual(len(result), len(poses))
            support_during_motion = stance[:-1, 0] & stance[1:, 0]
            np.testing.assert_allclose(
                np.diff(result[:, 4, 0])[support_during_motion], 0
            )
            self.assertTrue(stance[:, 1].all())

    def test_wrist_baking_is_event_local_and_uses_uncompensated_target(self):
        from partymimic.evokeypoint.l9.collector import _bake_wrist, _wrist_residual

        target = np.zeros((50, 6, 7))
        target[:, 2, :3] = [1.0, 0.2, 0.4]
        actual = target.copy()
        actual[:, 2, 0] -= 0.04
        actual[23, 2, 0] -= 1.0
        delta = _wrist_residual(actual, target, 2, 25)
        np.testing.assert_allclose(delta, [0.04, 0, 0])
        baked = target.copy()
        _bake_wrist(baked, 2, 10, 25, 40, delta)
        np.testing.assert_allclose(baked[25, 2, :3] - target[25, 2, :3], delta)
        np.testing.assert_allclose(baked[:11], target[:11])
        np.testing.assert_allclose(baked[40:], target[40:])
        np.testing.assert_allclose(baked[:, 3:], target[:, 3:])


if __name__ == "__main__":
    unittest.main()
