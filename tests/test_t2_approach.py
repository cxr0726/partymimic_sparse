"""Offline route screening and control-point isolation for the T2 pickup."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint import walking
from partymimic.evokeypoint.station import Segment
from partymimic.evokeypoint.t2 import approach
from partymimic.evokeypoint.t2.plan import Planner


def stance():
    bodies = np.tile([0.0, 0.0, 0.77, 1.0, 0.0, 0.0, 0.0], (6, 1))
    bodies[4:, 1] = [0.115, -0.115]
    bodies[4:, 2] = 0.035
    return bodies


def candidate(span, margin, ticks):
    return {"span_m": span, "side_margin_px": margin, "ticks": ticks}


class RouteTest(unittest.TestCase):
    def test_selection_considers_crop_time_and_span(self):
        short = candidate(0.25, -3, 220)
        wide = candidate(0.45, 90, 180)
        slow = candidate(0.32, 40, 360)
        clipped = candidate(0.25, -60, 220)
        self.assertIs(approach.choose_route([short, wide, slow]), short)
        self.assertIs(approach.choose_route([clipped, wide, slow]), slow)
        self.assertIs(approach.choose_route([wide, candidate(0.48, 200, 160)]), wide)

    def test_margin_uses_actual_camera_frame_and_ignores_command_lead_at_arrival(self):
        camera = SimpleNamespace(
            pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), fovy=[60.0]
        )
        poses = np.repeat(stance()[None], 2, axis=0)
        poses[1, :, :2] += [0.2, 0]
        station = np.array([0.0, 0.0])
        bottle = np.array([0.0, 0.0, -0.5])
        center = approach.horizontal_margin(poses, camera, bottle, station)
        self.assertGreater(center, 0)
        self.assertAlmostEqual(
            center, approach.horizontal_margin(poses[:1], camera, bottle, station)
        )
        self.assertLess(
            approach.horizontal_margin(poses, camera, bottle + [2, 0, 0], station), 0
        )
        camera.quat = Rotation.from_euler("x", np.pi).as_quat(scalar_first=True)
        self.assertLess(approach.horizontal_margin(poses, camera, bottle, station), 0)

    def test_fraction_does_not_leak_to_other_legs(self):
        args = (np.array([0.0, 0.0]), 0.0, np.array([1.0, 0.6]), 0.0)
        default = walking._quad_j_curve(*args)[0]
        short = walking._quad_j_curve(*args, fraction=0.25)[0]
        self.assertFalse(np.allclose(default, short))
        np.testing.assert_array_equal(default[[0, -1]], short[[0, -1]])
        np.testing.assert_array_equal(default, walking._quad_j_curve(*args)[0])
        with self.assertRaises(ValueError):
            walking._quad_j_curve(*args, fraction=0)

    def test_ordinary_preserves_pivot_and_disables_automatic_curve(self):
        planner = Planner.__new__(Planner)
        planner.start = stance()
        planner.pick = stance()[0]
        planner.pick[:2] = [0.75, 0.65]
        turn = walking.approach_preturn(planner.start, planner.pick[:2])
        self.assertGreater(turn, 0)
        planner.solve = lambda _, poses, support: (poses, support)
        with patch.object(walking, "_curved_approach_leg", side_effect=AssertionError):
            poses, support = planner.approach(
                shift=np.zeros(2), preturn=turn, select=approach.ordinary
            )
        pivot, flags = walking._walk_leg(
            planner.start, np.zeros(2), turn, stance_width=0.23, approach=True
        )
        np.testing.assert_array_equal(poses[: len(pivot), 4:], pivot[:, 4:])
        np.testing.assert_array_equal(support[: len(pivot)], flags)
        np.testing.assert_allclose(poses[-1, 0, :2], planner.pick[:2], atol=1e-10)
        self.assertTrue(support[-1].all())

    def test_joint_margin_fallback_before_preview_and_keep_gait_on_correction(self):
        routes = approach.PickupRoutes(
            Mock(initial_anchors={"bottle": np.zeros(3)}), np.zeros(2)
        )
        planner = Mock()
        planner.ik.limits = np.tile(np.deg2rad([-15, 15]), (29, 1))
        count = []

        def solve(*, shift, preturn, select):
            start = stance()
            poses, _ = select(start, shift, 0.0, 1.0)
            q = np.zeros((len(poses), 36))
            q[:, 7 + approach.ROLL_JOINTS[1]] = np.deg2rad(14.7 if not count else 9.0)
            count.append(1)
            return Segment(poses, q, np.zeros((len(q), 2)))

        planner.approach.side_effect = solve
        short = (np.repeat(stance()[None], 3, axis=0), None)
        long = (np.repeat(stance()[None], 5, axis=0), None)
        with (
            patch.object(approach, "horizontal_margin", return_value=5.0),
            patch.object(approach, "ordinary", return_value=short),
            patch.object(approach, "curve", return_value=long),
        ):
            routes.solve(planner, np.ones(2), 0.3)
            routes.solve(planner, np.array([1.0, 1.05]), 0.32)
        self.assertEqual(len(count), 3)
        one, two = routes.attempts
        self.assertEqual(one["gait"], "bezier")
        self.assertEqual(one["rejected_ik"][0]["gait"], "ordinary")
        self.assertAlmostEqual(one["ankle_room_deg"], 6.0)
        self.assertEqual(len(two["candidates"]), 1)
        self.assertEqual(two["curve_fraction"], one["curve_fraction"])
