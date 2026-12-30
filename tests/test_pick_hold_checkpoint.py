"""Tests of the physical criteria, preview lock and live observation path."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from partymimic.evokeypoint.pick_hold.checkpoint_eval import (
    Ego,
    HoldMonitor,
    Policy,
    summarize,
)
from partymimic.evokeypoint.pick_hold.entries import entry_queue


class TestPickEval(unittest.TestCase):
    def test_program_uses_ten_locked_rows_and_constant_splice(self):
        pose = np.arange(30 * 6 * 7).reshape(30, 6, 7)
        hand = np.arange(60).reshape(30, 2)
        q = np.zeros((10, 36))
        h = entry_queue(pose, hand, q)
        np.testing.assert_array_equal(h.tail.pose[:10], pose[-10:])
        np.testing.assert_array_equal(h.tail.hands[:10], hand[-10:])
        np.testing.assert_array_equal(h.tail.pose[10:], np.repeat(pose[-1:], 4, axis=0))
        q.fill(1)
        self.assertFalse(h.locked_q.any())

    def test_observation_is_live_and_diagnostics_do_not_clip(self):
        renderer = Mock()
        renderer.render.side_effect = lambda q: q
        camera = Ego(renderer)
        data = SimpleNamespace(qpos=np.ones(5))
        camera.update_scene(data, camera="ego")
        data.qpos.fill(3)
        np.testing.assert_array_equal(camera.render(), np.ones(5))
        camera.update_scene(data, camera="ego")
        np.testing.assert_array_equal(camera.render(), np.full(5, 3))
        stats = {
            k: {"q01": [-1.0] * n, "scale": [1.0] * n}
            for k, n in (("action", 53), ("proprio", 46))
        }
        client = Mock()
        client.predict.return_value = (np.zeros((50, 53)), 0.0, 0.0)
        p = Policy(client, stats)
        state = np.zeros(46)
        state[28] = 8.5
        state[29] = 10.0
        p.predict(np.zeros((2, 2, 3)), state, "pick", ode_steps=10, seed=2)
        self.assertEqual(p.queries[-1]["max_abs_left_fingers"], 8.5)
        self.assertEqual(client.predict.call_args.args[1][28], 8.5)

    def test_only_opposed_free_stable_lift_counts(self):
        m = HoldMonitor.__new__(HoldMonitor)
        m.steps = m.longest = m.table_N = 0
        m.success = m.fall = m.lift = False
        m.slip = m.drift = None
        m.base, m.target = 0, 1
        m.loads = np.zeros((4, 6))
        m.world, m.local = [], []
        m.bottom = lambda s: 0.055
        scene = SimpleNamespace(
            asset="apple",
            body_ids=[0, 0, 0, 2],
            data=SimpleNamespace(
                qpos=np.ones(4),
                xmat=np.tile(np.eye(3).reshape(1, 9), (3, 1)),
                xpos=np.ones((3, 3)),
            ),
        )
        m.loads[0, 0] = m.loads[1, 1] = 1.0
        self.assertFalse(m.tick(scene))
        self.assertFalse(m.lift)
        m.loads[0, 1] = 1.0
        m.loads[3, 4] = 0.1
        self.assertFalse(m.tick(scene))
        self.assertFalse(m.lift)
        m.loads[3, 4] = 0.0
        for _ in range(99):
            self.assertFalse(m.tick(scene))
        scene.data.xpos[1, 0] += 0.012
        self.assertFalse(m.tick(scene))
        scene.data.xpos[1, 0] -= 0.012
        for _ in range(49):
            self.assertFalse(m.tick(scene))
        self.assertTrue(m.tick(scene))
        row = {**m.report(), "asset": "apple", "group": "far"}
        self.assertTrue(row["success"])
        groups = summarize(
            [
                row,
                {
                    **row,
                    "success": False,
                    "reason": "fall",
                    "fall": True,
                    "group": "near",
                },
            ]
        )
        self.assertEqual(groups["val"]["success_rate"], 0.5)
        self.assertEqual(groups["apple_far"]["success"], 1)
        self.assertEqual(groups["near"]["falls"], 1)
