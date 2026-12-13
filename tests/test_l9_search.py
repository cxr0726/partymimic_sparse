"""Frozen Plan A search can skip work only outside the causal prefix."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from partymimic.evokeypoint.l9.replay import sliding_windows

if find_spec("osqp"):
    from partymimic.evokeypoint.l9 import collector, placement


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class FrozenSearchTest(unittest.TestCase):
    def setUp(self):
        self.command = np.zeros((110, 6, 7))
        self.command[:, :, 3] = 1
        self.command[:, 0, 0] = np.arange(len(self.command)) * 0.01
        self.hands = np.zeros((len(self.command), 2))
        self.scene = SimpleNamespace(
            restore=lambda state: setattr(self.scene, "frame", state),
            snapshot=lambda: self.scene.frame,
        )
        self.controller = SimpleNamespace(
            future=10,
            reset=lambda: setattr(self.controller, "memory", 0),
            snapshot=lambda: self.controller.memory,
            restore=lambda state: setattr(self.controller, "memory", state),
        )

        def act(packet):
            self.controller.memory += packet[-1, 0, 0]
            return np.array([self.controller.memory])

        def step(action, hands, substep_observer):
            for i in range(4):
                substep_observer(self.scene, i)
            self.scene.frame += 1

        self.scene.step = step
        self.controller.act = act
        observe = patch.object(collector, "_observe", lambda scene: {"actual": self.command[scene.frame].copy()})
        force = patch.object(collector, "interfoot_force", lambda scene, wrench: scene.frame + 0.25)
        observe.start()
        force.start()
        self.addCleanup(observe.stop)
        self.addCleanup(force.stop)

    def replay(self, **kwargs):
        return collector._replay_packets(
            self.scene, self.controller, 0, sliding_windows(self.command[:-1]), self.hands[:-1], **kwargs
        )

    def test_decoded_suffix_inherits_physics_and_controller_history(self):
        cut = 37
        expected = self.replay()
        rows, actions, forces, _ = self.replay(stop_frame=cut)
        prefix = collector._ReplayPrefix(self.scene.frame, self.controller.memory, rows[:-1], actions, forces)
        steps = zip(sliding_windows(self.command[:-1])[cut:], self.hands[cut:-1], strict=True)
        self.scene.frame = self.controller.memory = -1
        actual = collector._replay_packets(
            self.scene, self.controller, 0, steps, None, prefix=prefix, command_count=len(self.hands) - 1 - cut,
        )
        for got, want in zip(actual[0], expected[0], strict=True):
            np.testing.assert_array_equal(got["actual"], want["actual"])
        np.testing.assert_array_equal(expected[1], actual[1])
        np.testing.assert_array_equal(expected[2], actual[2])

    def test_arrival_cutoff_keeps_full_lookahead_and_all_substeps(self):
        rows, actions, forces, _ = self.replay()
        stand = {"xy_tol": 0.08, "yaw_tol_deg": 12}
        cut, a, f, _ = self.replay(arrival_gate=(20, np.zeros(3), stand))
        self.assertEqual(len(cut), 21)
        self.assertEqual(self.scene.frame, 20)
        np.testing.assert_array_equal(cut[-1]["actual"], rows[20]["actual"])
        np.testing.assert_array_equal(a, actions[:20])
        np.testing.assert_array_equal(f, forces[:20])
        full, a, f, _ = self.replay(arrival_gate=(20, np.array([0.2, 0, 0]), stand))
        self.assertEqual(len(full), len(rows))
        np.testing.assert_array_equal(a, actions)
        np.testing.assert_array_equal(f, forces)

    def test_apple_skip_only_when_arrival_is_already_immutable(self):
        def trial(frame, passed):
            return collector._try_centered_apple_grasp(
                self.scene, self.controller, None, 0, self.command, None, self.hands, [], None,
                grasp=60, release=100, earliest=0, side=1, recorded_hold_ticks=50,
                audit_only_ticks=0, strict_table=True,
                arrival_checks=(("arrived_at_table", frame, passed),),
            )

        with patch.object(placement, "apple_grasp_span_geometry", side_effect=LookupError) as estimate:
            result, diagnostics = trial(6, False)  # 60 - 44 - 10
            self.assertIsNone(result)
            self.assertEqual(diagnostics["failed_checks"], ["arrived_at_table"])
            self.assertEqual(diagnostics["attempts"], [])
            estimate.assert_not_called()
            with self.assertRaises(LookupError):
                trial(7, False)
            with self.assertRaises(LookupError):
                trial(6, True)

    def search(self, cache, packets=None, **kwargs):
        if packets is None:
            packets = sliding_windows(self.command[:-1])
        return collector._search_packets(
            self.scene, self.controller, 0, packets, self.hands[:-1], cache=cache, stage="main", **kwargs
        )

    def test_match_covers_all_future_slots_and_executed_fingers(self):
        cache = collector.FrozenPrefixes(self.scene, self.controller, 0)
        packets = sliding_windows(self.command[:-1])
        self.search(cache, packets, apple_fork=77)
        self.assertIsNone(cache.match(packets, self.hands, 31, "query"))
        self.assertIsNone(cache.match(packets, self.hands.view(np.int64), 77, "query"))
        # A modified hidden lookahead alone must invalidate that checkpoint.
        packets[63, -1, 2, 1] = 0.001
        self.assertEqual(len(cache.match(packets, self.hands, 77, "query").actions), 32)
        packets[63, -1, 2, 1] = 0
        self.hands[76, 0] = 1
        self.assertEqual(len(cache.match(packets, self.hands, 77, "query").actions), 64)
        self.hands[76, 0] = 0
        self.hands[77, 0] = 1
        self.assertEqual(len(cache.match(packets, self.hands, 77, "query").actions), 77)
        self.assertFalse(cache.compatible(self.scene, self.controller, 1))
        self.assertFalse(cache.compatible(self.scene, object(), 0))
        self.assertFalse(cache.compatible(object(), self.controller, 0))

    def test_search_restores_history_forces_and_rows_without_crossing_gate(self):
        cache = collector.FrozenPrefixes(self.scene, self.controller, 0)
        self.search(cache)
        # Frame 74 is first visible to the action at 64.
        self.command[74, 0, 0] += 0.001
        rows, actions, forces, _ = self.search(cache)
        self.assertEqual(cache.reused["main"], 64)
        baseline = self.replay()
        np.testing.assert_array_equal(actions, baseline[1])
        np.testing.assert_array_equal(forces, baseline[2])
        np.testing.assert_array_equal([r["actual"] for r in rows], [r["actual"] for r in baseline[0]])
        miss = (45, np.zeros(3), {"xy_tol": 0.08, "yaw_tol_deg": 12})
        rows, actions, forces, _ = self.search(cache, arrival_gate=miss)
        self.assertEqual(cache.reused["main"], 64 + 32)
        self.assertEqual(len(rows), 46)
        np.testing.assert_array_equal(actions, baseline[1][:45])
        np.testing.assert_array_equal(forces, baseline[2][:45])
        points = {12: None}
        self.search(cache, checkpoints=points)
        self.assertEqual(points[12][0], 12)
        self.assertEqual(cache.reused["main"], 64 + 32)
