"""Regression tests for lookahead, handback and exact Sparse5 branch restoration."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from partymimic.evokeypoint.l9.recovery import handback_result
from partymimic.evokeypoint.l9.recovery_utils.monitor import Event
from partymimic.evokeypoint.l9.recovery_utils.rollout import (
    Engine,
    Trace,
    project_queue,
)
from partymimic.evokeypoint.l9.recovery_utils.stream import LOOKAHEAD, Queue
from partymimic.evokeypoint.l9.vla_eval import build_l9_scene_from_case


class SeamTest(unittest.TestCase):
    def test_four_interior_samples_keep_ten_future_poses_and_fingers(self):
        p = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (50, 6, 1))
        p[..., 0] = np.arange(50)[:, None] / 100
        old = Queue(p[:25], np.zeros((25, 2)))
        incoming = Queue(p.copy(), np.ones((50, 2)))
        incoming.pose[..., 1] = 0.05
        incoming.pose[..., 3:] = [np.cos(0.4), 0, 0, np.sin(0.4)]
        old.seal()
        incoming.seal()
        for interior, weights in (
            (False, [0, 17 / 81, 64 / 81, 1]),
            (True, [0.05792, 0.31744, 0.68256, 0.94208]),
        ):
            output = old.splice(incoming, blend=4, interior_blend=interior)
            np.testing.assert_array_equal(output.pose[:10], old.pose[:10])
            np.testing.assert_array_equal(output.hands[:10], old.hands[:10])
            np.testing.assert_array_equal(output.pose[14:], incoming.pose[14:])
            np.testing.assert_array_equal(output.hands[14:], incoming.hands[14:])
            np.testing.assert_allclose(output.pose[:, :, 0], p[:, :, 0])
            seam = output.pose[10:14, 3]
            np.testing.assert_allclose(seam[:, 1] / 0.05, weights)
            np.testing.assert_allclose(
                np.arctan2(seam[:, 6], seam[:, 3]) / 0.4, weights
            )
            np.testing.assert_allclose(output.hands[10:14, 0], weights)

    def test_overlap_and_antipodal_quaternions(self):
        p = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (50, 6, 1))
        p[..., 0] = np.arange(len(p))[:, None] * 0.01
        old = Queue(p, np.zeros((50, 2)))
        new = Queue(p.copy(), np.ones((50, 2)))
        new.pose[..., 1] += 0.05
        new.pose[..., 3:] *= -1
        old.seal()
        out = old.splice(new)
        np.testing.assert_array_equal(
            out.pose[: LOOKAHEAD + 1], old.pose[: LOOKAHEAD + 1]
        )
        np.testing.assert_array_equal(out.hands[: LOOKAHEAD + 1], 0.0)
        np.testing.assert_allclose(out.pose[..., 0], p[..., 0])
        np.testing.assert_allclose(out.pose[17:, :, :3], new.pose[17:, :, :3])
        np.testing.assert_allclose(abs(out.pose[..., 3]), 1.0)
        self.assertTrue((np.diff(out.hands, axis=0) >= 0).all())
        with self.assertRaises(ValueError):
            old.tail(34).splice(new)

    def test_exact_handoff_when_milestone_predates_boundary(self):
        monitor = SimpleNamespace(
            stage="delivery",
            events=[Event(179, "delivery", "missed_basket")],
            milestones={"M4": 88},
            timeout=lambda t: None,
        )
        t = Trace(monitor, spans=[{"handback_t": 101}])
        t.handback = SimpleNamespace(t=101)
        t.saved[88] = SimpleNamespace(t=88)
        t.ring.append(SimpleNamespace(t=140))
        self.assertEqual(
            [(tag, n.t) for tag, n, _ in t.candidates()],
            [("near", 140), ("handback", 101)],
        )

    def test_fresh_slip_revisits_grasp_before_exhausting_loaded_variants(self):
        monitor = SimpleNamespace(
            stage="carry",
            events=[Event(255, "carry", "basket_lost")],
            milestones={"M1": 50, "M2": 200},
            timeout=lambda t: None,
        )
        t = Trace(monitor)
        t.ring.extend([SimpleNamespace(t=n) for n in (170, 220)])
        t.before_grip = SimpleNamespace(t=110)
        t.saved[200] = SimpleNamespace(t=200)
        self.assertEqual(
            [tag for tag, _, _ in t.candidates()], ["near", "mid", "pregrip", "M2"]
        )
        t.spans.append({"handback_t": 190})
        self.assertNotIn("pregrip", [tag for tag, _, _ in t.candidates()])
        monitor.events = [Event(255, "carry", "timeout")]
        t.spans.clear()
        self.assertNotIn("pregrip", [tag for tag, _, _ in t.candidates()])

    def test_only_real_progress_may_recurse(self):
        m = SimpleNamespace(stage="delivery", success=False, foot_peak=0.1, fell=False)
        trace = SimpleNamespace(
            monitor=m, event=lambda: Event(260, "delivery", "missed_basket")
        )
        self.assertEqual(handback_result(trace, "apple", 200), "partial")
        self.assertEqual(handback_result(trace, "delivery", 200), "rollback")
        self.assertEqual(handback_result(trace, "apple", 240), "rollback")
        m.success = True
        self.assertEqual(handback_result(trace, "delivery", 200), "solved")
        m.foot_peak = 1.01
        self.assertEqual(handback_result(trace, "delivery", 200), "rollback")


ROOT = Path("data/humano_l9")
ONNX = Path("results/humano_a3/sparse5.onnx")
SKILL = ROOT / "skills/episode_000002.json"


@unittest.skipUnless(
    SKILL.exists() and ONNX.exists(), "L-9 assets and Sparse5 required"
)
class ForkPhysicsTest(unittest.TestCase):
    def test_snapshot_restore_mid_packet(self):
        skill = json.loads(SKILL.read_text())
        scene, _ = build_l9_scene_from_case(skill, {"episode": 2, "seed": 301}, ROOT)
        e = Engine(scene, ONNX, seed=10000)
        trace = e.start()
        nominal = Queue(np.tile(scene.keypoints(), (50, 1, 1)), np.zeros((50, 2)))
        packet, witness = project_queue(scene, nominal, None, 25)
        e.execute(trace, packet, 25, witness)
        node = trace.ring[0]
        self.assertEqual(node.t, 10)
        before = scene.snapshot()
        previous = e.controller.snapshot()
        fork = e.restore(trace, node)
        with self.assertRaises(ValueError):
            fork.tail.hands[0] = 1.0
        fork.monitor._first["temporary"] = 11
        self.assertNotIn("temporary", node.monitor._first)
        e.execute(fork, fork.tail, 15, witness[10:])
        np.testing.assert_array_equal(before, scene.snapshot())
        for saved, new in zip(previous, e.controller.snapshot(), strict=True):
            np.testing.assert_array_equal(saved, new)
        np.testing.assert_array_equal(fork.arrays().pose, trace.arrays().pose)
        np.testing.assert_array_equal(fork.locked_q, trace.locked_q)
        self.assertEqual(fork.monitor.summary(), trace.monitor.summary())
