"""Large-turn gate and measurement-based pickup registration."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.t2 import collector, landing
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

    def test_small_turn_registers_both_stations_only_in_new_mode(self):
        scene, controller, planner = Mock(), Mock(future=10), Mock()
        planner.start, planner.pick = stance(), stance()[0]
        planner.pick[0] = 1.0
        planner.drop = planner.pick.copy()
        planner.start[4:, 3:] = Rotation.from_euler("y", 0.02).as_quat(
            scalar_first=True
        )
        scene.keypoints.return_value = stance()
        cmd = np.repeat(stance()[None], 12, axis=0)
        leg = Segment(cmd, np.zeros((12, 36)), np.zeros((12, 2)))
        planner.approach.return_value = planner.grasp.return_value = leg
        planner.carry.return_value = leg
        planner.finish.return_value = (leg, None)
        with (
            patch.object(
                collector, "measured_pickup", return_value=(leg, leg, {})
            ) as pick,
            patch.object(
                collector, "measured_delivery", return_value=(leg, leg, {})
            ) as drop,
        ):
            collector._plan_layout(scene, controller, planner, approach_mode="measured")
            pick.assert_not_called()
            drop.assert_not_called()
            self.assertGreater(planner.start[4, 5], 0)
            _, _, info = collector._plan_layout(scene, controller, planner)
            pick.assert_called_once()
            drop.assert_called_once_with(scene, controller, planner, leg, leg)
            self.assertIn("delivery", info)
            np.testing.assert_allclose(planner.start[4:, 4:6], 0)

    def test_legacy_measurement_requires_indexed_layout(self):
        with self.assertRaisesRegex(ValueError, "indexed layout"):
            collect({}, None, approach_mode="measured")

    def test_ordinary_update_does_not_use_curve_overstep(self):
        scene, controller, planner = Mock(), Mock(future=2), Mock()
        planner.start, planner.pick = stance(), stance()[0]
        scene.data.qpos = np.zeros(36)
        first = stance()
        first[0, 0] = 0.12
        scene.keypoints.side_effect = [first, stance()]
        routes = Mock(attempts=[{"gait": "ordinary"}, {"gait": "ordinary"}])
        routes.solve.return_value = Segment(
            np.repeat(stance()[None], 4, axis=0), np.zeros((4, 36)), np.zeros((4, 2))
        )
        with patch.object(
            landing, "_registered_grasp", return_value=(None, np.zeros(2))
        ):
            _, _, info = landing.measured_pickup(
                scene, controller, planner, np.zeros(2), routes=routes
            )
        retry = info["station_attempts"][1]
        np.testing.assert_allclose(retry["shift_xy_m"], [-0.12, 0.0])
        self.assertEqual(retry["gait"], "ordinary")

    def test_adaptive_corrects_short_reach_along_pick_heading_only(self):
        for xy, count in [((0, -0.03), 2), ((0, 0.03), 1), ((-0.03, 0), 1)]:
            with self.subTest(xy=xy):
                scene, controller, planner = Mock(), Mock(future=2), Mock()
                planner.start, planner.pick = stance(), stance()[0]
                planner.pick[3:] = heading(np.pi / 2).as_quat(scalar_first=True)
                first = stance()
                first[0, :2] = xy
                scene.data.qpos = np.zeros(36)
                scene.keypoints.side_effect = [first, stance()]
                routes = Mock(attempts=[{"gait": "bezier"}] * count)
                routes.solve.return_value = Segment(
                    np.repeat(stance()[None], 4, axis=0),
                    np.zeros((4, 36)),
                    np.zeros((4, 2)),
                )
                with patch.object(
                    landing, "_registered_grasp", return_value=(None, np.zeros(2))
                ):
                    _, _, info = landing.measured_pickup(
                        scene, controller, planner, np.zeros(2), routes=routes
                    )
                self.assertEqual(info["selected_station"], count - 1)
                self.assertEqual(routes.solve.call_count, count)
                if count == 2:
                    retry = info["station_attempts"][1]
                    np.testing.assert_allclose(retry["shift_xy_m"], [0.0, 0.03])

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
            landing, "_registered_grasp", return_value=(None, np.zeros(2))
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
        grasp, _ = landing._registered_grasp(
            planner, incoming, measured, qpos, np.zeros(3)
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
