import unittest
from importlib.util import find_spec

import numpy as np
from scipy.spatial.transform import Rotation


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class LoadedWalkTest(unittest.TestCase):
    def test_arriving_empty_handed_or_skipping_the_turn_fails(self):
        from partymimic.evokeypoint.carry_metrics import measure_carry

        route = {
            "turn_start": 0,
            "straight_start": 3,
            "arrival_frame": 7,
            "goal_xyyaw": [0.0, 0.8, np.pi / 2],
            "distance_m": 0.8,
        }
        stand = {"xy_tol": 0.08, "yaw_tol_deg": 12}
        rows = []
        for i in range(8):
            pose = np.zeros((6, 7))
            pose[:, 1] = max(i - 3, 0) * 0.2
            pose[:, 3:] = Rotation.from_euler("z", min(i / 3, 1) * np.pi / 2).as_quat(
                scalar_first=True
            )
            rows.append(
                {
                    "actual": pose,
                    "milk": pose[3],
                    "foot_ground_N": [10, 10],
                    "robot_table_N": 12.0 if i == 2 else 0.0,
                    "task_contact": np.array([0.0, 5.0, 0.0, 0.0]),
                }
            )
        measured = measure_carry(rows, route, stand)
        self.assertTrue(measured["passed"])
        self.assertAlmostEqual(measured["turn_deg"], 90)
        self.assertAlmostEqual(measured["forward_travel_m"], 0.8)
        self.assertEqual(measured["peak_robot_table_N"], 12.0)
        self.assertEqual(measured["robot_table_samples_above_1N"], 1)
        rows[5]["task_contact"][1] = 0
        self.assertFalse(
            measure_carry(rows, route, stand)["checks"]["held_off_supports"]
        )
        rows[3]["actual"][0, 3:] = [1, 0, 0, 0]
        self.assertFalse(measure_carry(rows, route, stand)["checks"]["turned_to_route"])
        self.assertFalse(measure_carry(rows[:4], route, stand)["passed"])
        rows[3]["actual"][0, :2] = route["goal_xyyaw"][:2]
        early = measure_carry(rows, route, stand)["checks"]
        self.assertFalse(early["advanced_after_turn"])
        self.assertFalse(early["turned_near_start"])
