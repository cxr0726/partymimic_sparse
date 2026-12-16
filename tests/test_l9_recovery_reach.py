"""No-close reach fallback: world gauge, immutable prefix and grasp timing."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from partymimic.evokeypoint.l9.recovery_utils import reach
from partymimic.evokeypoint.l9.recovery_utils.stream import LOOKAHEAD, Queue
from partymimic.evokeypoint.skill import compose


class ReachTest(unittest.TestCase):
    def setUp(self):
        self.stance = np.tile([0.0, 0.0, 0.74, 1.0, 0.0, 0.0, 0.0], (6, 1))
        self.stance[4:, 2] = 0.035
        self.stance[4:, 1] = [0.12, -0.12]
        self.anchors = {
            "apple": np.array([0.35, -0.21, 0.41, 1.0, 0.0, 0.0, 0.0]),
            "table": np.array([0.7, 0.0, 0.32, 1.0, 0.0, 0.0, 0.0]),
        }
        self.skill = {
            "stages": {"apple_hand": 1},
            "initial": {"anchors": self.anchors},
            "keyframes": {
                "stage2_apple": {
                    "frame": "table",
                    "items": [{"hand": [0.0, 1.0], "pose": self.stance}],
                }
            },
        }
        self.center = np.array([0.10, 0.05, -0.04])

    def test_right_fingers_center_on_apple_independently_of_left_hand(self):
        p, h = reach._path(
            self.stance, self.anchors, self.skill, self.center, 0.0, 0.01
        )
        contact = np.flatnonzero(h[:, 1] >= 0.5)[0]
        self.assertTrue(np.all(h[:, 0] == 0))
        self.assertTrue(np.all(h[:LOOKAHEAD] == 0))
        np.testing.assert_allclose(
            p[contact, 3, :3] + self.center,
            self.anchors["apple"][:3] - [0.0, 0.0, 0.01],
        )
        np.testing.assert_allclose(
            p[:, 4:], np.broadcast_to(self.stance[4:], p[:, 4:].shape)
        )
        self.assertGreater(p[149, 3, 2] - p[contact, 3, 2], 0.1)

    def test_yaw_and_position_equivariance(self):
        r = np.array([0.62, 1.4, 0.0, np.cos(0.2), 0.0, 0.0, np.sin(0.2)])
        anchors = {k: compose(r, pose) for k, pose in self.anchors.items()}
        a, _ = reach._path(
            self.stance, self.anchors, self.skill, self.center, 0.01, 0.01
        )
        b, _ = reach._path(
            compose(r, self.stance), anchors, self.skill, self.center, 0.01, 0.01
        )
        np.testing.assert_allclose(b, compose(r, a), atol=1e-9)

    def test_candidates_restore_same_snapshot_and_keep_committed_prefix(self):
        engine = MagicMock()
        engine.certify = False
        engine.scene.keypoints.return_value = self.stance
        engine.scene.anchors.return_value = self.anchors
        node = SimpleNamespace(
            t=123,
            monitor=MagicMock(),
            tail=Queue(np.tile(self.stance, (30, 1, 1)), np.zeros((30, 2))),
        )
        node.tail.pose[:, :, :2] += [4.0, 2.0]
        node.monitor.gates.return_value = {"apple": ""}
        with (
            patch.object(
                reach, "apple_grasp_span_geometry", return_value=(self.center, None)
            ),
            patch.object(
                reach,
                "_solve",
                side_effect=lambda s, p, q, active: (p.copy(), None, 0.04),
            ),
        ):
            attempts = list(reach.reach(engine, None, node, self.skill))
        self.assertGreater(len(attempts), 1)
        self.assertEqual(engine.restore.call_count, len(attempts))
        for b, audit in attempts:
            self.assertTrue(audit["ok"])
            self.assertLessEqual(b.ticks, 150)
            np.testing.assert_array_equal(
                b.queue.pose[:LOOKAHEAD], node.tail.pose[:LOOKAHEAD]
            )
            np.testing.assert_allclose(b.queue.pose[-1, 4:], node.tail.pose[0, 4:])

    def test_no_candidate_on_an_invalid_prefix(self):
        node = SimpleNamespace(monitor=MagicMock())
        node.monitor.gates.return_value = {"apple": "basket_not_placed"}
        attempt, audit = next(reach.reach(None, None, node, self.skill))
        self.assertIsNone(attempt)
        self.assertFalse(audit["ok"])

    def test_missing_close_attempt_keeps_the_pelvis_and_idle_hand_in_place(self):
        engine = MagicMock()
        engine.scene.keypoints.return_value = self.stance
        engine.scene.anchors.return_value = self.anchors
        node = SimpleNamespace(t=42, monitor=MagicMock())
        node.monitor.gates.return_value = {"apple": ""}
        with (
            patch.object(
                reach, "apple_grasp_span_geometry", return_value=(self.center, None)
            ),
            patch.object(
                reach,
                "_solve",
                side_effect=lambda s, p, q, **kw: (p.copy(), None, 0.04),
            ) as solver,
            patch.object(reach, "_upper_audit", return_value={"ok": False}),
        ):
            plan, log = next(
                reach.reach(engine, None, node, self.skill, upper_only=True)
            )
        self.assertIsNone(plan)
        self.assertEqual(log["method"], "upper_reach")
        self.assertTrue(solver.call_args.kwargs["upper_only"])
        targets = solver.call_args.args[1]
        for idx in (0, 2, 4, 5):
            np.testing.assert_array_equal(
                targets[:, idx], np.tile(self.stance[idx], (len(targets), 1))
            )


if __name__ == "__main__":
    unittest.main()
