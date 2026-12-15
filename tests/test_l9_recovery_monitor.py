"""Validate rewind timing, physical grasp evidence and branch isolation."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from partymimic.evokeypoint.l9.recovery_utils import monitor as rm


class LadderTest(unittest.TestCase):
    def test_nearest_safe_tick_and_previous_milestone_change_phase(self):
        fault = rm.Event(200, "delivery", "missed_basket")
        snapshots = range(0, 230, 10)
        self.assertEqual(
            rm.ladder(fault, snapshots, {"M3": 53, "M4": 99}),
            [
                ("near", 170, "delivery"),
                ("mid", 120, "delivery"),
                ("M4", 99, "delivery"),
                ("M3", 53, "apple"),
            ],
        )

    def test_de_duplicate_and_ignore_future(self):
        fault = rm.Event(80, "carry", "basket_lost")
        milestones = {"M1": 1, "M2": 50}
        self.assertEqual(
            rm.ladder(fault, [50, 60], milestones),
            [("near", 50, "carry"), ("M1", 1, "basket")],
        )
        self.assertEqual(rm.ladder(fault, [], {"M2": 81}), [])


class FakeScene:
    def __init__(self):
        self.initial_anchors = {
            "basket": np.array([0.45, 0.0, 0.1]),
            "apple": np.array([0.48, 0.0, 0.5]),
        }
        self.objects = {
            k: SimpleNamespace(xpos=v.copy(), xmat=np.eye(3).ravel())
            for k, v in self.initial_anchors.items()
        }
        self.model = SimpleNamespace(nbody=0, geom_bodyid=[])
        self.body_ids = [0, 1, 2, 3]
        self.root_vadr = 0
        self.data = SimpleNamespace(
            body=self.objects.__getitem__,
            contact=[],
            qvel=np.zeros(6),
            xpos=np.tile([0.0, 0.0, 0.7], (4, 1)),
            xmat=np.eye(3).reshape(1, 9),
        )
        self.loads = {
            "basket_left": 0.0,
            "apple_right": 0.0,
            "robot_table_N": 0.0,
            "foot_ground_N": [130.0, 140.0],
        }
        self.placed = self.delivered = False

    def contacts(self):
        return self.loads

    def basket_on_table(self, contacts):
        return self.placed

    def apple_in_basket(self, contacts):
        return self.delivered


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.scene = FakeScene()
        self.monitor = rm.Monitor(self.scene)
        self.t = 0
        self.hands = [0.0, 0.0]
        self.left = [False, False, False]
        self.right = [False, False, False]

    def play(self, n, peak=0.0):
        with patch.object(rm, "_grips", return_value=(self.left, self.right)):
            for _ in range(n):
                self.monitor.step(self.scene, self.t, self.hands, peak)
                self.t += 1
        return self.monitor.event

    def pickup(self):
        self.play(5)
        self.assertEqual(self.monitor.milestones, {"M1": 5})
        self.scene.loads["basket_left"] = 10.0
        self.scene.objects["basket"].xpos[2] += 0.13
        self.left = [True, True, True]
        self.hands[0] = 1.0
        self.play(5)
        self.assertEqual(self.monitor.milestones["M2"], 10)

    def place(self):
        self.pickup()
        self.scene.placed = True
        self.scene.loads["basket_left"] = 0.0
        self.left = [False, False, False]
        self.hands[0] = 0.0
        self.play(5)
        self.assertEqual(self.monitor.milestones["M3"], 15)

    def hold_apple(self):
        self.place()
        self.right = [True, False, True]
        self.hands[1] = 1.0
        self.scene.loads["apple_right"] = 5.0
        self.scene.objects["apple"].xpos[2] += 0.05
        self.play(5)
        self.assertEqual(self.monitor.milestones["M4"], 20)

    def release(self):
        self.right = [False, False, False]
        self.hands[1] = 0.0
        self.scene.loads["apple_right"] = 0.0

    def test_carry_requires_live_thumb_opposition(self):
        self.pickup()
        self.assertFalse(self.monitor.gates()["carry"])
        archived = self.monitor.clone()
        self.left[0] = False
        self.play(1)
        self.assertTrue(self.monitor.gates()["carry"])
        self.assertFalse(archived.gates()["carry"])
        self.assertTrue(self.monitor.gates()["basket"])
        self.scene.loads["basket_left"] = 0.0
        self.assertEqual(self.play(15), rm.Event(11, "carry", "basket_lost"))

    def test_tilt_of_lifting_basket_is_distinct_from_failed_grasp(self):
        self.scene.loads["basket_left"] = 1.0
        self.hands[0] = 1.0
        self.scene.objects["basket"].xmat[8] = 0.992
        self.left = [True, True, False]
        self.assertIsNone(self.play(64))
        self.scene.objects["basket"].xpos[2] += 0.13
        self.assertIsNone(self.play(5))
        self.assertEqual(self.monitor.stage, "carry")

    def test_apple_timeout_is_backdated_to_first_close(self):
        self.place()
        self.hands[1] = 1.0
        self.assertIsNone(self.play(60))
        self.assertEqual(self.play(1), rm.Event(15, "apple", "no_apple_lift"))
        self.scene.objects["apple"].xpos[0] += 0.03
        self.play(1)
        self.assertTrue(self.monitor.gates()["apple"])

    def test_delayed_delivery_failure(self):
        self.hold_apple()
        self.assertFalse(self.monitor.gates()["delivery"])
        self.release()
        self.assertIsNone(self.play(24))
        self.assertEqual(self.play(1), rm.Event(20, "delivery", "missed_basket"))
        self.assertEqual(self.monitor.detected["delivery"], 44)
        self.assertTrue(self.monitor.gates()["delivery"])

    def test_no_close_uses_nearest_approach_cause(self):
        self.place()
        self.play(40)
        self.scene.data.xpos[3] = self.scene.objects["apple"].xpos
        self.play(1)
        self.scene.data.xpos[3] = 0.0
        self.assertEqual(self.play(260), rm.Event(55, "apple", "no_apple_close"))

    def test_left_hand_brush_does_not_invalidate_apple_lift(self):
        self.place()
        self.scene.placed = False
        self.scene.loads["basket_left"] = 4.0
        self.right = [True, True, False]
        self.scene.loads["apple_right"] = 5.0
        self.hands[1] = 1.0
        self.scene.objects["apple"].xpos[2] += 0.08
        self.assertIsNone(self.play(65))
        self.assertEqual(self.monitor.stage, "delivery")
        self.assertTrue(self.monitor.gates()["delivery"])

    def test_roll_along_basket_wall_and_independent_foot_gate(self):
        self.hold_apple()
        self.release()
        self.scene.objects["apple"].xpos[:] = self.scene.objects["basket"].xpos
        self.play(24)
        self.scene.objects["apple"].xpos[0] += 0.15
        self.assertIsNone(self.play(6))
        self.scene.objects["apple"].xpos[0] -= 0.15
        self.scene.delivered = True
        self.play(10, peak=1.0)
        self.assertTrue(self.monitor.success)
        self.assertTrue(self.monitor.summary()["ok"])
        self.play(1, peak=1.001)
        self.assertFalse(self.monitor.summary()["ok"])
        self.assertTrue(self.monitor.success)
        self.assertEqual(self.monitor.event.reason, "interfoot")
        json.dumps(self.monitor.summary())

    def test_unsupported_lift_cannot_certify_force_closure(self):
        self.place()
        self.scene.objects["apple"].xpos[2] += 0.10
        self.right = [False, True, True]
        self.scene.delivered = True
        self.play(12)
        self.assertTrue(self.monitor.success)
        self.assertNotIn("M4", self.monitor.milestones)
        self.assertFalse(self.monitor.summary()["ok"])


if __name__ == "__main__":
    unittest.main()
