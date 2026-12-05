"""An opening must be preceded by uninterrupted measured rest over the usable aperture."""

import unittest
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.release import DWELL_STEPS, ReleaseGeometry, settle_metrics


class SettledReleaseTest(unittest.TestCase):
    def setUp(self):
        # Metres in the native MuJoCo z-up frame. As in the asset, the carton
        # frame is near its bottom and its mass extends above its origin.
        self.geometry = object.__new__(ReleaseGeometry)
        self.geometry.carton = np.array(
            list(product((-0.035, 0.035), (-0.035, 0.035), (0.0, 0.19)))
        )
        self.geometry.rim_z = 0.26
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


if __name__ == "__main__":
    unittest.main()
