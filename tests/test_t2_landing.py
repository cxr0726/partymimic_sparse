"""Large-turn gate and measurement-based pickup registration."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.t2 import landing
from partymimic.evokeypoint.t2.collector import collect
from partymimic.evokeypoint.t2.plan import Segment, heading
from partymimic.evokeypoint.walking import approach_preturn


def stance():
    return np.tile([0.0, 0.0, 0.76, 1.0, 0.0, 0.0, 0.0], (6, 1))


class LandingTest(unittest.TestCase):
    def test_l9_preturn_gate_and_wrapped_yaw(self):
        start = stance()
        self.assertEqual(approach_preturn(start, [0, 0.24]), 0)
        self.assertEqual(approach_preturn(start, [1, 0.5]), 0)
        self.assertAlmostEqual(approach_preturn(start, [1, -1]), -np.pi / 4)
        start[0, 3:] = heading(np.deg2rad(178)).as_quat(scalar_first=True)
        self.assertEqual(approach_preturn(start, [-1, -0.1]), 0)
        self.assertAlmostEqual(approach_preturn(start, [-1, -1]), np.deg2rad(47))

    def test_measurement_requires_indexed_layout(self):
        with self.assertRaisesRegex(ValueError, "indexed layout"):
            collect({}, None, approach_mode="measured")

    def test_station_replanning_uses_closest_landing_and_resets_search(self):
        scene, controller, planner = Mock(), Mock(future=10), Mock()
        planner.start, planner.pick = stance(), stance()[0]
        scene.data.qpos = np.zeros(36)
        poses = [stance() for _ in range(3)]
        for pose, distance in zip(poses, [0.12, 0.057, 0.03], strict=True):
            pose[0, 0] = distance
        scene.keypoints.side_effect = poses
        cmd = np.repeat(stance()[None], 12, axis=0)
        planner.approach.return_value = Segment(
            cmd, np.zeros((12, 36)), np.zeros((12, 2))
        )
        with patch.object(
            landing, "_registered_grasp", return_value=(None, np.zeros(2), np.zeros(3))
        ) as solve:
            _, _, info = landing.measured_pickup(
                scene, controller, planner, np.zeros(2)
            )
        self.assertEqual(info["selected_station"], 2)
        self.assertEqual(len(info["station_attempts"]), 3)
        self.assertAlmostEqual(
            info["station_attempts"][1]["shift_xy_m"][0], -1.15 * 0.12
        )
        np.testing.assert_array_equal(solve.call_args.args[2], poses[2])
        self.assertEqual(controller.reset.call_count, 4)
        self.assertEqual(scene.restore.call_count, 4)
        self.assertEqual(scene.step.call_count, 36)

    def test_use_measured_qpos_and_level_feet_without_moving_incoming_reference(self):
        planner = Mock()
        planner.ik.root_q = 3
        planner.ik.qidx = np.arange(12, 41)
        qpos = np.arange(41, dtype=float)
        measured = stance()
        measured[4:, :3] = [[0.3, 0.1, 0.037], [0.2, -0.12, 0.032]]
        measured[4:, 3:] = Rotation.from_euler("xyz", [0.1, -0.03, 0.23]).as_quat(
            scalar_first=True
        )
        incoming = Segment(stance()[None], np.zeros((1, 36)), np.zeros((1, 2)))
        planner.grasp.return_value = Segment(
            measured[None].copy(), np.zeros((1, 36)), np.zeros((1, 2))
        )
        grasp, _, _ = landing._registered_grasp(
            planner, incoming, measured, qpos, np.zeros(2)
        )
        seed = planner.grasp.call_args.args[0]
        np.testing.assert_array_equal(seed.q[0], np.r_[qpos[3:10], qpos[12:41]])
        np.testing.assert_array_equal(seed.cmd[0, 4:, :2], measured[4:, :2])
        np.testing.assert_allclose(seed.cmd[0, 4:, 2], 0.034)
        np.testing.assert_allclose(
            seed.cmd[0, 4, 3:], heading(0.23).as_quat(scalar_first=True)
        )
        np.testing.assert_allclose(grasp.cmd[0, 4:, :2].mean(0), 0.0, atol=1e-15)
        np.testing.assert_array_equal(incoming.cmd[0], stance())
        np.testing.assert_array_equal(incoming.q, 0.0)
