import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class LoadedWalkTest(unittest.TestCase):
    def test_table_force_includes_the_held_object_separately(self):
        from partymimic.evokeypoint.carry_metrics import carry_table_forces

        contacts = [
            SimpleNamespace(geom1=1, geom2=0),  # right hand against table
            SimpleNamespace(geom1=0, geom2=2),  # carton against table
            SimpleNamespace(geom1=1, geom2=2),  # right hand holding carton
            SimpleNamespace(geom1=3, geom2=0),  # floor against table
        ]
        scene = SimpleNamespace(
            model=None,
            data=SimpleNamespace(contact=contacts),
            geom_part=[(-1, "table"), (3, "right"), (-1, "milk"), (-1, "world")],
        )

        def contact_force(model, data, index, wrench):
            wrench[0] = [3.5, 8.0, 24.0, 10.0][index]

        with patch("mujoco.mj_contactForce", side_effect=contact_force):
            self.assertEqual(carry_table_forces(scene, 0, np.empty(6)), (3.5, 8.0))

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
        self.assertAlmostEqual(measured["turn_counter_yaw_travel_deg"], 0)
        self.assertAlmostEqual(measured["turn_pelvis_roll_peak_to_peak_deg"], 0)
        self.assertAlmostEqual(measured["turn_max_displacement_from_pivot_m"], 0)
        self.assertAlmostEqual(measured["forward_travel_m"], 0.8)
        self.assertEqual(measured["peak_robot_table_N"], 12.0)
        self.assertEqual(measured["robot_table_samples_above_1N"], 1)
        retreat_route = {
            **route,
            "retreat_start": 0,
            "turn_start": 3,
            "straight_start": 6,
            "arrival_frame": 10,
            "retreat_delta_xy_m": [-0.18, 0.0],
        }
        lead = []
        for x in [0.18, 0.12, 0.06]:
            pose = rows[0]["actual"].copy()
            pose[:, 0] = x
            lead.append({**rows[0], "actual": pose, "robot_table_N": 18.0})
        backed = measure_carry(lead + rows, retreat_route, stand)
        self.assertTrue(backed["passed"])
        self.assertAlmostEqual(backed["retreat_travel_m"], 0.18)
        self.assertAlmostEqual(backed["turn_drift_xy_m"], 0.0)
        self.assertEqual(backed["robot_table_samples_above_1N"], 4)
        self.assertEqual(backed["turn_peak_robot_table_N"], 12.0)
        rows[5]["task_contact"][1] = 0
        self.assertFalse(
            measure_carry(rows, route, stand)["checks"]["held_off_supports"]
        )
        rows[3]["actual"][0, 3:] = [1, 0, 0, 0]
        reversed_turn = measure_carry(rows, {**route, "turn_rad": np.pi / 2}, stand)
        self.assertFalse(reversed_turn["checks"]["turned_to_route"])
        self.assertAlmostEqual(reversed_turn["turn_counter_yaw_travel_deg"], 60)
        self.assertFalse(measure_carry(rows[:4], route, stand)["passed"])
        rows[3]["actual"][0, :2] = route["goal_xyyaw"][:2]
        early = measure_carry(rows, route, stand)["checks"]
        self.assertFalse(early["advanced_after_turn"])
        self.assertFalse(early["turned_near_start"])
