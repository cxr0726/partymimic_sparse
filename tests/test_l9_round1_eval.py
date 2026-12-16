"""The checkpoint callback must preserve the evaluation groups and noise seeds."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from partymimic.evokeypoint.l9.strict_eval import rollout
from partymimic.evokeypoint.l9.strict_eval.stream import (
    BLEND,
    EXECUTE,
    LOOKAHEAD,
    Queue,
)
from tools.eval.eval_l9_checkpoint import AuditPolicy, fixed_panel


class Round1EvalTests(unittest.TestCase):
    def test_fixed_seeds_and_clips(self):
        rows = fixed_panel()["episodes"]
        self.assertEqual(
            Counter(r["group"] for r in rows),
            {"train50": 50, "val15": 15, "unseen20": 20, "p1a25": 25},
        )
        for group, base in (
            ("train50", 0),
            ("p1a25", 50),
            ("val15", 0),
            ("unseen20", 0),
        ):
            selected = [r for r in rows if r["group"] == group]
            for i, row in enumerate(selected, 1):
                self.assertEqual(row["seed_base"], (base + i) * 10000)
                self.assertEqual(row["max_steps"], 450 if group == "p1a25" else 1600)
        self.assertEqual(len({r["case"]["case"] for r in rows}), 110)
        clips = [r["case"]["p1a"] for r in rows if r["group"] == "p1a25"]
        self.assertEqual(len({p["parent_case"] for p in clips}), 25)
        self.assertNotIn("ep2_vla_0072", {p["parent_case"] for p in clips})

    def test_fingerprints_do_not_modify_the_command(self):
        result = (np.zeros((50, 53)), 0.0, 0.0)

        class Client:
            @staticmethod
            def predict(rgb, state, prompt, *, seed, ode_steps):
                return result

        client = AuditPolicy(Client())
        rgb = np.zeros((4, 4, 3), np.uint8)
        for value in (0, 1):
            rgb[0, 0, 0] = value
            self.assertIs(
                client.predict(rgb, np.zeros(46), "task", seed=10000, ode_steps=10),
                result,
            )
        a, b = client.queries
        self.assertEqual([k for k in a if a[k] != b[k]], ["rgb"])

    @staticmethod
    def packet(value):
        pose = np.zeros((50, 6, 7))
        pose[:, :, 3] = 1
        pose[:, :, 0] = np.arange(50)[:, None] + value
        return Queue(pose, np.full((50, 2), value, dtype=float))

    def test_locked_prefix_and_four_frame_seam(self):
        self.assertEqual((EXECUTE, LOOKAHEAD, BLEND), (25, 10, 4))
        tail = self.packet(0).tail(EXECUTE)
        new = self.packet(1)
        joined = tail.splice(new)
        for row, old, incoming in (
            (joined.pose, tail.pose, new.pose),
            (joined.hands, tail.hands, new.hands),
        ):
            # Quintic interpolation has exact old/new endpoints at 10 and 13.
            np.testing.assert_array_equal(row[:11], old[:11])
            np.testing.assert_allclose(row[13:], incoming[13:], atol=1e-14)
        self.assertTrue(np.all(np.diff(joined.hands[10:14, 0]) > 0))

    def test_projection_only_extends_the_committed_fk_sequence(self):
        scene = SimpleNamespace(
            data=SimpleNamespace(qpos=np.zeros(36)),
            root_qadr=0,
            q_indices=np.arange(7, 36),
        )
        trace = rollout.Trace(monitor=None)
        seeds = []

        def project(scene, pose, *, start_qpos):
            seeds.append(start_qpos.copy())
            witness = np.tile(pose[:, 0, :1], (1, 36))
            return pose, witness, {"ok": True}

        with patch.object(rollout, "project_reference", side_effect=project) as fk:
            first, q = rollout.project_queue(scene, trace, self.packet(0), 25)
            self.assertEqual(len(q), 35)
            trace.tail, trace.locked_q = first.tail(25), q[25:35]
            # A shortened final chunk must still have its ten-frame horizon.
            incoming = trace.tail.splice(self.packet(1))
            second, w = rollout.project_queue(scene, trace, incoming, 7)
            self.assertEqual([len(c.args[1]) for c in fk.call_args_list], [35, 7])
            np.testing.assert_array_equal(seeds[1], q[34])
            np.testing.assert_array_equal(w[:10], q[25:35])
            np.testing.assert_array_equal(second.pose[:10], first.pose[25:35])
            self.assertEqual(len(w), 17)
            with self.assertRaisesRegex(ValueError, "committed"):
                rollout.project_queue(scene, trace, self.packet(1), 7)
