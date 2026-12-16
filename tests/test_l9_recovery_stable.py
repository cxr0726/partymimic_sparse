"""Stable apple-recovery forks are independent of the official placement clock."""

import unittest
from types import SimpleNamespace

import numpy as np

from partymimic.evokeypoint.l9.recovery_utils.monitor import Event, Monitor
from partymimic.evokeypoint.l9.recovery_utils.rollout import Engine, Trace
from partymimic.evokeypoint.l9.recovery_utils.stream import HANDOVER, LOOKAHEAD, Queue


class Placement:
    """The official placement predicate may be true even during free fall."""

    def __init__(self):
        self.tick = 0
        self.initial_anchors = {
            "basket": np.array([0.9, 0.0, 0.25]),
            "apple": np.array([0.7, 0.0, 0.5]),
        }
        self.objects = {
            k: SimpleNamespace(xpos=v.copy(), xmat=np.eye(3).ravel(), qvel=np.zeros(6))
            for k, v in self.initial_anchors.items()
        }
        self.model = SimpleNamespace(nbody=0, geom_bodyid=[])
        self.body_ids = [0, 1, 2, 3]
        self.root_vadr = 0
        self.data = SimpleNamespace(
            body=self.objects.__getitem__,
            joint=lambda name: self.objects[name.removesuffix("_free")],
            contact=[],
            qvel=np.zeros(6),
            xpos=np.tile([0.0, 0.0, 0.7], (4, 1)),
            xmat=np.eye(3).reshape(1, 9),
        )
        self.loads = {
            "basket_left": 0.0,
            "basket_table": 3.5,
            "apple_right": 0.0,
            "robot_table_N": 0.0,
            "foot_ground_N": [130.0, 140.0],
        }

    def step(self, *_args, **_kwargs):
        self.tick += 1

    def snapshot(self):
        return np.array([self.tick])

    def keypoints(self):
        return np.zeros((6, 7))

    def contacts(self):
        return self.loads

    def basket_on_table(self, contacts):
        return contacts["basket_left"] <= 0.05

    def apple_in_basket(self, contacts):
        return False


class StablePlacementTest(unittest.TestCase):
    def setUp(self):
        self.scene = Placement()
        self.trace = Trace(Monitor(self.scene))
        self.engine = Engine.__new__(Engine)
        self.engine.certify = False
        self.engine.scene = self.scene
        self.engine.controller = SimpleNamespace(
            act=lambda _: np.zeros(29), snapshot=lambda: ()
        )

    def play(self, n, hands=(0.0, 0.0)):
        pose = np.tile(self.scene.keypoints(), (n + LOOKAHEAD, 1, 1))
        queue = Queue(pose, np.tile(hands, (len(pose), 1)))
        self.engine.execute(self.trace, queue, n)

    def anchors(self):
        return [
            (node.t, stage)
            for tag, node, stage in self.trace.candidates()
            if tag == "M3"
        ]

    def test_airborne_m3_is_replaced_by_one_stable_snapshot_only(self):
        self.scene.loads["basket_table"] = 0.0
        self.play(5)
        self.assertEqual(self.trace.monitor.milestones, {"M3": 5})
        self.assertEqual(self.trace.monitor.gates()["apple"], "basket_unsettled")
        self.assertIsNone(self.trace.monitor.stable_m3)
        self.assertEqual(self.anchors(), [])
        original = self.trace.monitor.summary()
        self.scene.loads["basket_table"] = 3.5
        self.play(4)
        self.assertIsNone(self.trace.monitor.stable_m3)
        self.play(1)
        self.assertEqual(self.trace.monitor.summary(), original)
        self.assertEqual(self.trace.monitor.stable_m3, 10)
        self.assertEqual(self.trace.saved[10].state[0], 10)
        self.play(100)
        self.assertEqual(self.anchors(), [(10, "apple")])
        self.assertNotIn(5, [node.t for _, node, _ in self.trace.candidates()])
        self.trace.monitor.stage = "delivery"
        self.trace.monitor.events.append(Event(100, "delivery", "missed_basket"))
        self.assertEqual(self.anchors(), [(10, "apple")])

    def test_instability_and_occupied_hands_restart_the_five_tick_count(self):
        basket = self.scene.objects["basket"]
        apple = self.scene.objects["apple"]
        for array, i, value in (
            (basket.qvel, 2, -0.3),
            (basket.qvel, 5, 2.0),
            (apple.qvel, 0, 0.12),
            (apple.xpos, 1, 0.03),
        ):
            self.play(4)
            array[i] = value
            self.play(1)
            array[i] = 0.0
            self.assertIsNone(self.trace.monitor.stable_m3)
        self.play(4)
        self.play(1, hands=(1.0, 0.0))
        self.scene.loads["apple_left"] = 0.5
        self.play(5)
        self.scene.loads["apple_left"] = 0.0
        self.play(4)
        self.assertIsNone(self.trace.monitor.stable_m3)
        self.play(1)
        self.assertEqual(self.trace.monitor.stable_m3, 35)

    def test_periodic_forks_recheck_support_without_mutating_the_first_anchor(self):
        self.play(29)
        self.assertEqual(self.trace.monitor.stable_m3, 5)
        self.scene.loads["basket_table"] = 0.0
        self.play(1)
        self.scene.loads["basket_table"] = 3.0
        self.play(49)
        self.scene.objects["basket"].qvel[0] = 0.2
        self.play(1)
        self.scene.objects["basket"].qvel[0] = 0.0
        self.play(40)
        checks = {
            tag: (node.t, node.monitor.gates()["apple"])
            for tag, node, _ in self.trace.candidates()
        }
        self.assertEqual(checks["M3"], (5, ""))
        self.assertEqual(checks["near"], (80, "basket_unsettled"))
        self.assertEqual(checks["mid"], (30, "basket_unsettled"))
        self.assertEqual(self.trace.monitor.gates()["apple"], "")

    def test_prior_milestone_can_be_rearmed_after_an_off_grid_handback(self):
        self.play(13)
        self.assertEqual(self.trace.monitor.stable_m3, 5)
        self.trace.spans.append({"handback_t": 13, "stage_id": "carry"})
        self.play(LOOKAHEAD + HANDOVER)
        self.assertIsNone(self.trace.monitor.stable_m3)
        self.play(1)
        expected = 13 + LOOKAHEAD + HANDOVER + 1
        self.assertEqual(self.trace.monitor.stable_m3, expected)
        self.assertEqual(self.trace.saved[expected].monitor.stable_m3, expected)
        self.play(20)
        self.assertEqual(self.anchors(), [(expected, "apple")])
        self.assertEqual(self.trace.saved[5].monitor.stable_m3, 5)
        self.assertEqual(self.trace.monitor.milestones["M3"], 5)
