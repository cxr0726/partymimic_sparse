"""A loaded navigation splice must preserve grasp geometry and bind placement to the new bin."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class CarryPlanTest(unittest.TestCase):
    def test_left_turn_then_straight_walk_preserves_the_captured_grasp(self):
        from partymimic.evokeypoint.carry import insert_carry_walk
        from partymimic.evokeypoint.skill import Reference, compose, inverse

        pose = np.zeros((6, 7))
        pose[:, 3] = 1
        pose[:, :3] = [
            [0, 0, 0.78],
            [0, 0, 0.85],
            [0.1, 0.22, 0.84],
            [0.32, -0.15, 0.82],
            [-0.035, 0.105, 0.03],
            [-0.035, -0.105, 0.03],
        ]
        count, cut = 18, 10
        poses = np.tile(pose, (count, 1, 1))
        poses[cut + 1 :, 3, 2] = np.linspace(0.81, 0.49, count - cut - 1)
        hand = np.zeros((count, 2))
        hand[3:-2, 1] = 1
        skill = Reference(
            poses,
            hand,
            {3: ["contact_close"], 16: ["release"]},
            [
                {"name": "pick", "start": 0, "end": 5},
                {"name": "transfer", "start": 5, "end": cut},
                {"name": "place", "start": cut, "end": count - 1},
            ],
            np.arange(count) / 50,
            np.ones((count, 2), dtype=bool),
        )
        new, route = insert_carry_walk(skill, [0.32, -0.15], [0.15, 1.02])
        straight, finish = route["straight_start"], route["arrival_frame"]
        np.testing.assert_allclose(new.poses[: cut + 1], poses[: cut + 1])
        np.testing.assert_allclose(route["turn_rad"], np.pi / 2)
        np.testing.assert_allclose(route["distance_m"], 0.70)
        np.testing.assert_allclose(new.poses[straight, 0, :2], pose[0, :2], atol=1e-10)
        np.testing.assert_allclose(new.poses[finish, 0, :2], [0, 0.70], atol=1e-10)
        self.assertAlmostEqual(
            np.linalg.norm(new.poses[finish, 4, :2] - new.poses[finish, 5, :2]), 0.30
        )
        # Place stays above the bin while its hand attitude turns with the layout.
        np.testing.assert_allclose(new.poses[-1, 3, :3], [0.15, 1.02, 0.49])
        self.assertTrue(new.hand[cut : finish + 1, 1].all())
        wrist = compose(
            inverse(new.poses[cut : finish + 1, 0]), new.poses[cut : finish + 1, 3]
        )
        np.testing.assert_allclose(
            wrist, np.tile(wrist[0], (len(wrist), 1)), atol=1e-10
        )
        self.assertEqual(new.events[finish + 6], ["release"])
        self.assertEqual(new.segments[-1]["start"], finish)
        forward, route = insert_carry_walk(skill, [0.32, -0.15], [1.02, -0.15])
        self.assertEqual(route["turn_start"], route["straight_start"])
        self.assertEqual(route["turn_rad"], 0.0)
        np.testing.assert_allclose(
            forward.poses[route["arrival_frame"], 0, :2], [0.70, 0]
        )

    def test_carry_requires_a_loaded_lift_and_current_holding(self):
        from partymimic.evokeypoint.carry import pickup_evidence

        rows = [
            {"milk": [0, 0, z], "task_contact": [0, 1, 0, 0]}
            for z in (0.65, 0.65, 0.7, 0.69, 0.67, 0.65, 0.63, 0.61)
        ]
        self.assertTrue(pickup_evidence(rows, 1)["passed"])
        rows[-1]["task_contact"][1] = 0
        self.assertFalse(pickup_evidence(rows, 1)["passed"])
        for row in rows:
            row["milk"][2] = 0.65
        rows[-1]["task_contact"][1] = 1
        self.assertFalse(pickup_evidence(rows, 1)["passed"])
        rows[2]["milk"][2] += 0.03
        self.assertFalse(pickup_evidence(rows, 1)["passed"])
