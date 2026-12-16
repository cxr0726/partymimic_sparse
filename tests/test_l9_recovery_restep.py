"""Two-foot recovery uses measured offsets without overwriting either locked seam."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from partymimic.evokeypoint.l9.recovery_utils import restep
from partymimic.evokeypoint.l9.recovery_utils.plan import Plan
from partymimic.evokeypoint.l9.recovery_utils.stream import LOOKAHEAD, Queue
from partymimic.evokeypoint.skill import compose, inverse


class RestepTest(unittest.TestCase):
    def setUp(self):
        self.pose = np.tile([0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0], (6, 1))
        self.pose[4:, :3] = [[-0.035, 0.12, 0.035], [-0.035, -0.12, 0.035]]
        self.anchors = {
            "table": np.array([0.86, 0.0, 0.32, 1.0, 0.0, 0.0, 0.0]),
            "apple": np.array([0.32, -0.18, 0.41, 1.0, 0.0, 0.0, 0.0]),
        }
        grip = compose(inverse(self.anchors["table"]), self.pose)
        self.skill = {
            "stages": {"apple_hand": 1},
            "initial": {"anchors": self.anchors},
            "keyframes": {
                "stage2_apple": {
                    "frame": "table",
                    "items": [{"hand": [0.0, 1.0], "pose": grip}],
                }
            },
        }
        self.tail = Queue(
            np.tile(self.pose, (LOOKAHEAD, 1, 1)), np.zeros((LOOKAHEAD, 2))
        )
        self.tail.pose[:, :, :2] += [2.5, -1.8]
        self.tail.hands[:, 0] = 0.1
        self.tail.seal()

    def test_retarget_uses_live_apple_and_table_heading(self):
        transform = np.array([2.0, 0.4, 0, np.cos(0.3), 0, 0, np.sin(0.3)])
        anchors = {k: compose(transform, v) for k, v in self.anchors.items()}
        anchors["apple"][:2] += [0.08, -0.12]
        goal, yaw = restep._goal(self.skill, anchors)
        expected = restep._feet(compose(transform, self.pose)) + [0.08, -0.12]
        np.testing.assert_allclose(goal, expected, atol=1e-10)
        self.assertAlmostEqual(yaw, 0.6)

    def test_swing_starts_at_locked_feet_and_does_not_reanchor(self):
        delta = [0.055, -0.085]
        goal = (restep._feet(self.pose) + delta, 0.0)
        q, ticks = restep._walk(
            self.tail,
            self.pose,
            goal,
            self.anchors["table"],
            [1.25, 0.79, 0.1],
            1.0,
            0.16,
        )
        self.assertLessEqual(ticks, 150)
        np.testing.assert_array_equal(q.pose[:LOOKAHEAD], self.tail.pose)
        np.testing.assert_array_equal(q.hands[:LOOKAHEAD], self.tail.hands)
        np.testing.assert_allclose(q.pose[LOOKAHEAD], self.tail.pose[-1], atol=1e-12)
        np.testing.assert_allclose(
            restep._feet(q.pose[ticks]) - restep._feet(self.tail.pose[-1]), delta
        )
        swing = q.pose[:, 4:, 2] > 0.055
        self.assertTrue(swing.any(axis=0).all())
        self.assertFalse(swing.all(axis=1).any())
        dx = np.linalg.norm(np.diff(q.pose[:, 4:, :2], axis=0), axis=-1)
        self.assertLess(dx.max(), 0.02)
        self.assertLess(dx.min(axis=1).max(), 1e-10)

    def test_join_keeps_shared_prefix_exactly_once(self):
        ticks = 120
        q = Queue(np.tile(self.pose, (ticks + 40, 1, 1)), np.zeros((ticks + 40, 2)))
        witness = np.arange((ticks + LOOKAHEAD) * 36).reshape(-1, 36)
        pickup = Plan(
            q.tail(ticks), np.vstack((witness[ticks:], np.zeros((20, 36)))), 20, {}
        )
        joined = restep._join(q, witness, ticks, pickup, {})
        np.testing.assert_array_equal(joined.queue.pose, q.pose)
        np.testing.assert_array_equal(joined.witness[: len(witness)], witness)
        self.assertEqual(joined.ticks, ticks + 20)
        pickup.witness[0, 0] += 1
        with self.assertRaises(AssertionError):
            restep._join(q, witness, ticks, pickup, {})

    def test_no_step_on_damaged_prefix_or_light_support(self):
        node = SimpleNamespace(monitor=MagicMock(), tail=self.tail)
        node.monitor.gates.return_value = {"apple": "apple_displaced"}
        plan, audit = next(restep.restep(None, None, node, self.skill))
        self.assertIsNone(plan)
        self.assertEqual(audit["reason"], "apple_displaced")
        node.monitor.gates.return_value = {"apple": ""}
        engine = MagicMock()
        engine.scene.keypoints.return_value = self.pose
        engine.scene.anchors.return_value = {
            k: v.copy() for k, v in self.anchors.items()
        }
        engine.scene.anchors.return_value["apple"][0] += 0.1
        engine.scene.root_vadr = 0
        engine.scene.data.qvel = np.zeros(6)
        engine.scene.contacts.return_value = {"foot_ground_N": [5, 315]}
        plan, audit = next(restep.restep(engine, None, node, self.skill))
        self.assertIsNone(plan)
        self.assertEqual(audit["reason"], "no_stable_local_step")
        engine.execute.assert_not_called()

    def test_step_collision_does_not_get_masked_by_old_peak(self):
        engine = MagicMock()
        engine.scene.keypoints.return_value = self.pose
        engine.scene.contacts.return_value = {"foot_ground_N": [170, 150]}
        engine.scene.root_vadr = 0
        engine.scene.data.qvel = np.zeros(6)
        monitor = MagicMock(table_peak=8.0, fell=False)
        monitor.gates.return_value = {"apple": ""}
        branch = SimpleNamespace(monitor=monitor, rows=[])

        def step(trace, queue, ticks, witness, *, capture):
            trace.rows.extend([None] * ticks)
            trace.monitor.table_peak = max(trace.monitor.table_peak, 2.0)

        engine.execute.side_effect = step
        reason, peak = restep._land(engine, branch, self.tail, LOOKAHEAD, None)
        self.assertEqual(reason, "step_table_contact")
        self.assertEqual(peak, 2.0)
        self.assertEqual(monitor.table_peak, 8.0)


if __name__ == "__main__":
    unittest.main()
