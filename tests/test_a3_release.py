"""An opening must be preceded by uninterrupted measured rest over the usable aperture."""

import unittest
from itertools import product
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.release import (
    DWELL_STEPS,
    ReleaseGeometry,
    _supported_carton_withdrawal,
    settle_metrics,
    settled_release,
)


class SettledReleaseTest(unittest.TestCase):
    def setUp(self):
        # Metres in the native MuJoCo z-up frame. As in the asset, the carton
        # frame is near its bottom and its mass extends above its origin.
        self.geometry = object.__new__(ReleaseGeometry)
        self.geometry.carton = np.array(
            list(product((-0.035, 0.035), (-0.035, 0.035), (0.0, 0.19)))
        )
        self.geometry.rim_z = 0.26
        self.geometry.downward_gravity = 9.81
        self.geometry.radius = 0.114
        self.geometry.center_xy = np.array([0.0, 0.0])
        self.geometry.floor_z = 0.0
        self.geometry.interior_point = np.array([0.0, 0.0, 0.13])
        poses = np.zeros((6, 7))
        poses[:, 3] = 1.0
        poses[0, 2] = 0.73
        self.rows = [
            {
                "milk": np.array([0.0, 0.0, 0.43, 1.0, 0.0, 0.0, 0.0]),
                "actual": poses.copy(),
                "task_contact": np.array([0.0, 5.0, 0.0, 0.0]),
            }
            for _ in range(DWELL_STEPS + 1)
        ]

    def audit(self):
        return settle_metrics(
            None, self.rows, len(self.rows) - 1, geometry=self.geometry
        )

    def test_require_full_interval_and_persistent_grasp(self):
        baseline = self.audit()
        self.assertTrue(baseline["passed"])
        self.assertAlmostEqual(baseline["duration_s"], 0.40)
        self.assertAlmostEqual(baseline["clearance_min_m"], 0.17)
        self.assertFalse(
            settle_metrics(
                None, self.rows[:-1], DWELL_STEPS - 1, geometry=self.geometry
            )["passed"]
        )
        self.rows[3]["task_contact"][1] = 0.0
        self.assertFalse(self.audit()["checks"]["held_clear"])

    def test_intermediate_motion_prevents_release_at_rest(self):
        self.rows[6]["actual"][3, 0] += 0.01
        gate = self.audit()
        self.assertFalse(gate["passed"])
        self.assertAlmostEqual(gate["wrist_speed_mps"], 0.5)
        self.rows[6]["actual"][3, 0] = 0.0
        self.rows[5]["actual"][0, 3:] = Rotation.from_euler("z", 0.015).as_quat(
            scalar_first=True
        )
        self.assertFalse(self.audit()["checks"]["slow"])

    def test_require_carton_footprint_and_bottom_clearance(self):
        for r in self.rows:
            r["milk"][0] = 0.09
        self.assertFalse(self.audit()["checks"]["over_opening"])

        for r in self.rows:
            r["milk"][0] = 0.0
            r["milk"][2] = 0.6
        self.assertFalse(self.audit()["checks"]["over_opening"])

    def test_landing_requires_interior_support_below_inserted_center(self):
        geometry = self.geometry
        self.assertTrue(geometry.contains_center(np.array([0.02, 0.0, 0.23])))
        self.assertFalse(geometry.contains_center(np.array([0.20, 0.0, 0.23])))
        self.assertFalse(geometry.contains_center(np.array([0.02, 0.0, 0.28])))
        # A carton leaning inside the wall receives an inward push below its centre.
        wall = np.array([0.09, 0.0, 0.17])
        self.assertTrue(geometry.supports_from_inside(wall, np.array([-1, 0, 0]), 0.23))
        self.assertFalse(geometry.supports_from_inside(wall, np.array([1, 0, 0]), 0.23))
        # Lying across the rim or against the bucket's outside never provides that load.
        rim = np.array([0.11, 0, self.geometry.rim_z])
        self.assertFalse(geometry.supports_from_inside(rim, np.array([0, 0, 1]), 0.23))

    def test_corner_within_aperture_needs_room_to_drift_during_drop(self):
        for i, row in enumerate(self.rows):
            row["milk"][0] = 0.065 + 0.00025 * i
        audit = self.audit()
        self.assertTrue(audit["checks"]["over_opening"])
        self.assertTrue(audit["checks"]["slow"])
        self.assertFalse(audit["checks"]["drop_margin"])
        margin = audit["drop_margin"]
        self.assertGreater(margin["required_m"], 0.005)
        self.assertAlmostEqual(
            margin["estimated_flight_to_rim_s"], np.sqrt(2 * 0.17 / 9.81)
        )
        self.geometry.downward_gravity = 3.71
        self.assertGreater(
            self.audit()["drop_margin"]["required_m"], margin["required_m"]
        )

    def test_open_hand_withdraws_only_while_still_supporting_carton(self):
        for row in self.rows:
            row["actual"][3, :2] = [0.1, 0.0]
        np.testing.assert_allclose(
            _supported_carton_withdrawal(self.geometry, self.rows), [0.1, 0, -0.07]
        )
        self.rows[2]["task_contact"][1] = 0
        self.assertIsNone(_supported_carton_withdrawal(self.geometry, self.rows))
        self.rows[2]["task_contact"][1] = 4
        self.rows[-1]["milk"][2] -= 0.03
        self.assertIsNone(_supported_carton_withdrawal(self.geometry, self.rows))
        self.rows[-1]["milk"][2] += 0.03
        self.rows[5]["task_contact"][3] = 0.1
        self.assertIsNone(_supported_carton_withdrawal(self.geometry, self.rows))

    def test_replan_before_open_and_commit_first_actual_opening(self):
        # Park 3 is already quiet but close to the rim. Park 23 clears the
        # margin. Its failed landing must be reported even though park 43 exists.
        n = 45
        row = self.rows[0]
        poses = row["actual"]
        target = np.repeat(poses[None], n, axis=0)
        packet = np.repeat(poses[None], 2, axis=0)
        joints = np.zeros((2, 36))
        policy = Mock(future=1)
        policy.act.return_value = np.zeros(29)
        scene = Mock()
        scene.anchors.return_value = {"bin": np.array([0, 0, 0, 1, 0, 0, 0])}
        projection = Mock()
        projection.window.return_value = (packet, joints)
        insufficient = {
            "passed": False,
            "checks": {"slow": True, "drop_margin": False},
            "drop_margin": {"available_m": 0.002},
        }
        clear = {"passed": True, "checks": {"slow": True, "drop_margin": True}}
        landing = Mock(
            return_value=(
                {
                    "passed": False,
                    "checks": {"release_in_bin": False},
                    "release_wrist_error_m": 0.01,
                },
                None,
            )
        )
        package = "partymimic.evokeypoint.release."
        with (
            patch(package + "ReleaseGeometry", return_value=self.geometry),
            patch(
                package + "_parking_candidates",
                return_value=[(0.12, f) for f in (3, 23, 43)],
            ),
            patch(
                package + "settle_metrics", side_effect=[insufficient, clear]
            ) as gate,
        ):
            branch, trials = settled_release(
                scene,
                policy,
                None,
                [row] * n,
                [np.zeros(29)] * n,
                [packet] * n,
                [joints] * n,
                np.ones((n, 2)),
                1,
                target,
                projection,
                lambda _: row,
                landing,
                0.03,
            )
        self.assertEqual(gate.call_count, 2)
        self.assertEqual([x["hold_frame"] for x in trials], [3, 23])
        self.assertEqual(trials[0]["first_deferred_for_drop_margin"]["frame"], 63)
        self.assertEqual(branch.hold_frame, 23)
        self.assertEqual(branch.release, 83)
        self.assertEqual(trials[-1]["failed_checks"], ["release_in_bin"])
        landing.assert_called_once()

    def test_park_wrist_offset_preserves_xy_when_vertical_reach_saturates(self):
        from partymimic.evokeypoint.release import _park_wrist_offset

        maps = np.zeros((2, 35, 3))
        maps[0, 6, 0] = 2.0
        maps[0, 6, 2] = 10.0
        proj = Mock(maps=maps)
        # Reachable offset stays untouched (including mild bounds <= 1.0 rad).
        small = _park_wrist_offset(proj, 0, np.array([0.05, 0.0, -0.07]))
        np.testing.assert_allclose(small, [0.05, 0.0, -0.07])
        # Strongly saturated vertical offset caps Z to ±0.06 m without scaling XY.
        sat = _park_wrist_offset(proj, 0, np.array([0.10, -0.04, -0.22]))
        np.testing.assert_allclose(sat, [0.10, -0.04, -0.06])


if __name__ == "__main__":
    unittest.main()
