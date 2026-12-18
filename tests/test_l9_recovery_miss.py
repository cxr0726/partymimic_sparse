"""Confirmed empty grasp, retry fork and supervised time axis."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from partymimic.evokeypoint.l9.recovery import recovery_rungs
from partymimic.evokeypoint.l9.recovery_utils.miss import EmptyGrasp
from partymimic.evokeypoint.l9.recovery_utils.monitor import Event
from partymimic.evokeypoint.l9.recovery_utils.reach import _continue_motion, _reopen
from partymimic.evokeypoint.l9.recovery_utils.stream import Queue
from partymimic.evokeypoint.l9.recovery_utils.training_data import (
    timeline,
    training_segments,
)
from partymimic.evokeypoint.l9.recovery_utils.verify import save_failure
from tools.eval.l9_recovery_fm import recovery_starts


class RetryTest(unittest.TestCase):
    def feed(self, state, t, **overrides):
        obs = {
            "commanded": 1,
            "actual": 0.8,
            "wrist_z": 0.50 if t == 0 else 0.52,
            "opposed": False,
            "lift": 0,
            "free": True,
            "stable": True,
        }
        state.observe(t, **(obs | overrides))

    def test_physical_evidence_and_attempt_lifecycle(self):
        state = EmptyGrasp()
        for t in range(5):
            self.feed(state, t)
        self.assertIsNone(state.confirmed)
        self.feed(state, 5)
        self.assertEqual(state.confirmed, 6)
        branch = replace(state)
        for t in range(6, 11):
            self.feed(branch, t, commanded=0, actual=0.4)
        self.assertEqual(branch.reopen, 6)
        self.assertIsNone(state.reopen)
        for t in range(11, 16):
            self.feed(branch, t)
        self.assertFalse(branch.regrasped({}))
        self.assertTrue(branch.regrasped({"M4": 26}))

    def test_no_retry_on_slip_moving_fruit_or_partial_evidence(self):
        for exc in (
            {"opposed": True},
            {"lift": 0.007},
            {"actual": 0.3},
            {"stable": False},
            {"free": False},
            {"wrist_z": 0.51},
        ):
            state = EmptyGrasp()
            for t in range(9):
                self.feed(state, t, **(exc if t == 4 else {}))
            self.assertIsNone(state.confirmed, exc)
        state = EmptyGrasp()
        self.feed(state, 0, opposed=True)
        for t in range(1, 20):
            self.feed(state, t)
        self.assertIsNone(state.confirmed)

    def test_post_miss_is_distinct_from_causal_rollback(self):
        m = SimpleNamespace(
            stage="apple",
            miss=EmptyGrasp(close=70, confirmed=100),
            gates=lambda: {"apple": "basket_unsettled"},
        )
        node = SimpleNamespace(t=100, locked_q=np.zeros((10, 36)), monitor=m)
        tr = SimpleNamespace(
            spans=[],
            saved={100: node},
            monitor=m,
            before_grip=None,
            candidates=lambda: [("near", SimpleNamespace(t=40), "apple")],
            event=lambda: Event(70, "apple", "no_apple_lift"),
        )
        self.assertEqual([x[0] for x in recovery_rungs(tr)], ["post_miss", "near"])
        tr.spans = [{"handback_t": 82, "independent_t": 100}]
        self.assertFalse(recovery_rungs(tr))
        tr.spans = []
        node.locked_q = None
        self.assertEqual([x[0] for x in recovery_rungs(tr)], ["near"])

    def test_no_reuse_of_uncommitted_missed_actions(self):
        p = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (200, 6, 1))
        node = SimpleNamespace(tail=Queue(p.copy(), np.ones((200, 2))))
        h = np.zeros((200, 2))
        _reopen(node, p, h)
        self.assertTrue(np.all(h[:19, 1] == 1))
        self.assertTrue(np.all(h[26:80, 1] == 0))
        before = _continue_motion(node, p)
        node.tail.pose[10:, :, :3] += 1.0
        np.testing.assert_array_equal(before, _continue_motion(node, p))

    def test_physical_fork_and_training_start_are_distinct(self):
        s = {
            "stage_id": "apple",
            "rung": "post_miss",
            "takeover_t": 100,
            "supervision_t": 118,
            "first_close_t": 70,
            "reopen_t": 131,
            "reclose_t": 194,
            "handback_t": 250,
            "independent_t": 268,
            "handback_query": {"seed": 77},
        }
        md = {"length": 330, "segments": [s], "repair_spans": [[100, 250]]}
        roles, info = timeline(md)
        self.assertTrue(np.all(roles[:118] == 0))
        self.assertEqual(info["repair_spans"], [[118, 250]])
        self.assertEqual(info["valid_sample_indices"][0], 118)
        self.assertEqual(min(recovery_starts(330, [s], certified=True)), 118)
        exported = md | info | {"segments": training_segments(md, info)}
        self.assertEqual(exported["segments"][0]["fork_t"], 100)
        self.assertEqual(exported["segments"][0]["takeover_t"], 118)
        self.assertEqual(s["takeover_t"], 100)
        np.testing.assert_array_equal(timeline(exported)[0], roles)
        with self.assertRaises(ValueError):
            timeline(md | {"segments": [s | {"supervision_t": 100}]})
        with self.assertRaises(ValueError):
            timeline(md | {"segments": [s | {"reopen_t": 193}]})

    def test_rejected_suffix_preserves_fingers_and_fk_across_tail(self):
        pose = np.arange(17 * 6 * 7).reshape(17, 6, 7)
        hands = np.arange(17 * 2).reshape(17, 2)
        q = np.arange(17 * 36).reshape(17, 36)
        rows = [
            SimpleNamespace(
                pose=p, actual=p, hands=h, witness=w, apple=p[0], basket=p[1]
            )
            for p, h, w in zip(pose[:7], hands[:7], q[:7], strict=True)
        ]
        monitor = SimpleNamespace(
            detected={"apple": 4},
            delivery_contacts=SimpleNamespace(event=None),
            summary=dict,
        )
        tr = SimpleNamespace(
            rows=rows,
            monitor=monitor,
            tail=Queue(pose[7:], hands[7:]),
            locked_q=q[7:],
            event=lambda: Event(1, "apple", "no_apple_lift"),
        )
        node = SimpleNamespace(
            t=3,
            tracker=(0, 0, 0, 0),
            state=np.zeros(1),
            locked_q=q[3:13],
            tail=Queue(pose[3:], hands[3:]),
        )
        with TemporaryDirectory() as folder:
            save_failure(Path(folder), tr, node, "apple")
            with np.load(Path(folder) / "branch.npz") as z:
                np.testing.assert_array_equal(z["cmd"], pose[3:5])
                np.testing.assert_array_equal(z["future"], pose[5:15])
                np.testing.assert_array_equal(z["future_hands"], hands[5:15])
                np.testing.assert_array_equal(z["witness"], q[3:15])
