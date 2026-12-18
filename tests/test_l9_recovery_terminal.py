"""Terminal teacher recovery is a closed, causal suffix, never a VLA handback."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.l9.recovery import Recovery, recovery_rungs
from partymimic.evokeypoint.l9.recovery_utils import terminal as term
from partymimic.evokeypoint.l9.recovery_utils.monitor import Event
from partymimic.evokeypoint.l9.recovery_utils.rollout import Engine, Trace
from partymimic.evokeypoint.l9.recovery_utils.stream import LOOKAHEAD, Queue


def posture():
    pose = np.zeros((6, 7))
    pose[:, 3] = 1
    pose[0, :3] = [-0.4, 0, 0.76]
    pose[2, 1], pose[3, 1] = 0.15, -0.15
    return pose


def scene():
    pose = posture()
    obj = SimpleNamespace(xmat=np.eye(3), xpos=np.zeros(3))
    forces = {
        "basket_left": 0,
        "basket_right": 0,
        "robot_table_N": 0,
        "foot_ground_N": [90, 210],
        "apple_right": 0,
    }
    return SimpleNamespace(
        keypoints=lambda: pose,
        data=SimpleNamespace(
            body=lambda _: obj, joint=lambda _: SimpleNamespace(qvel=np.zeros(6))
        ),
        contacts=lambda: forces,
    )


class TerminalTest(unittest.TestCase):
    def test_locked_fingers_plateau_and_retract_before_standing(self):
        pose = np.tile(posture(), (18, 1, 1))
        pose[:LOOKAHEAD, 3, 0] = np.linspace(0.01, 0, LOOKAHEAD)
        fingers = np.tile([0.0, 1.0], (18, 1))
        fingers[:4, 1] = 0.98
        node = SimpleNamespace(
            tail=Queue(pose, fingers), locked_q=np.arange(360).reshape(10, 36)
        )

        def fake_ik(scene, packet, locked, count):
            self.assertEqual(len(packet.pose), count + LOOKAHEAD)
            return packet, np.vstack([locked, np.zeros((count, 36))]), {"ok": True}

        def rise(scene, q, feet, *, setback):
            self.assertEqual(setback, 0.0)
            target = np.tile(posture(), (term.RISE_TICKS, 1, 1))
            target[:, 4:] = feet
            return target

        with (
            patch.object(term, "project_upper_queue", side_effect=fake_ik),
            patch.object(term, "_upright", side_effect=rise),
        ):
            motion, _ = term.finish_plan(scene(), node)
        self.assertEqual(motion.ticks, term.FINISH_TICKS)
        self.assertEqual(len(motion.witness), motion.ticks + LOOKAHEAD)
        np.testing.assert_array_equal(motion.witness[:LOOKAHEAD], node.locked_q)
        q = motion.queue
        np.testing.assert_array_equal(q.pose[:LOOKAHEAD], pose[:LOOKAHEAD])
        np.testing.assert_array_equal(q.hands[:LOOKAHEAD], fingers[:LOOKAHEAD])
        self.assertTrue(np.all(np.diff(q.hands[LOOKAHEAD:, 1]) <= 0))
        self.assertEqual(q.hands[term.WITHDRAW, 1], 0)
        self.assertTrue(
            np.all(q.pose[LOOKAHEAD : term.WITHDRAW + 1, 3] == pose[LOOKAHEAD - 1, 3])
        )
        self.assertGreater(q.pose[term.WITHDRAW, 2, 1], pose[0, 2, 1])
        self.assertLess(q.pose[term.RISE - 1, 3, 0], 0)
        self.assertLess(q.pose[term.RISE - 1, 3, 1], pose[0, 3, 1])
        self.assertTrue(np.all(q.pose[-term.DWELL - LOOKAHEAD :] == q.pose[-1]))
        self.assertTrue(np.all(q.hands[term.WITHDRAW :] == 0))

    def test_brief_hook_unload_drift_or_lean_rejects_finish(self):
        for failure in (None, "hook", "unload", "drift", "lean", "low", "table"):
            with self.subTest(failure=failure):
                s = scene()
                quality = term.Safety()
                for i in range(48):
                    s.contacts()["basket_left"] = (
                        0.4 if failure == "hook" and i == 5 else 0
                    )
                    s.contacts()["robot_table_N"] = (
                        2 if failure == "table" and i == 13 else 0
                    )
                    s.contacts()["foot_ground_N"][0] = (
                        0 if failure == "unload" and i == 11 else 90
                    )
                    if failure == "drift" and i == 19:
                        s.keypoints()[4, 0] += 0.03
                    if failure == "lean":
                        s.keypoints()[1, 3:] = Rotation.from_euler(
                            "y", 25, degrees=True
                        ).as_quat(scalar_first=True)
                    if failure == "low":
                        s.keypoints()[0, 2] = 0.69
                    quality.observe(s, i % 4)
                self.assertEqual(quality.summary()["ok"], failure is None)

    def test_no_second_handback_or_fallback_to_regrasp(self):
        e = Mock(certify=True)
        rec = Recovery(e, None, None, None, {}, None, None, ".", budget=1)
        rec.calls = 1
        tr = Mock(spans=[{"handback_t": 50}], before_grip=None)
        tr.monitor.stage = "delivery"
        tr.candidates.return_value = [("M3", SimpleNamespace(t=100), "apple")]
        self.assertIsNone(rec.search(tr))
        tr.candidates.assert_called_once()
        e.student.assert_not_called()
        e.restore.assert_not_called()
        self.assertEqual(rec.calls, 1)
        with patch.object(rec, "_finish_delivery", return_value="done") as close:
            self.assertEqual(rec.search(tr), "done")
            close.assert_called_once_with(tr)
        legacy = Recovery(
            e, None, None, None, {}, None, None, ".", delivery_mode="handback"
        )
        with patch.object(legacy, "_finish_delivery") as close:
            legacy.search(tr, branch_limit=0)
            close.assert_not_called()

    def test_failed_replay_uses_saved_release_time_only_when_rejected(self):
        tr = Trace(
            SimpleNamespace(
                stage="delivery",
                events=[],
                success=True,
                timeout=lambda t: Event(t, "delivery", "timeout"),
            ),
            release_t=900,
        )
        self.assertEqual(tr.event().reason, "timeout")
        tr.release_rejected = True
        self.assertEqual(tr.event(), Event(900, "delivery", "release_not_settled"))

    def test_continue_past_task_hold_and_seal_terminal(self):
        s = scene()
        s.step = lambda act, hands, substep_observer: substep_observer(s, 3)
        e = object.__new__(Engine)
        e.scene = s
        e.controller = Mock()
        e.foot = Mock()
        e.certify = True
        monitor = Mock(hold=30, fell=False)
        tr = Trace(monitor)
        q = Queue(np.tile(posture(), (30, 1, 1)), np.zeros((30, 2)))
        observer = Mock()
        e.execute(
            tr, q, 20, np.zeros((30, 36)), capture=False, finish_observer=observer
        )
        self.assertEqual(len(tr.rows), 20)
        self.assertEqual(observer.call_count, 20)
        tr.spans = [{"terminal": True, "handback_t": None, "end_t": 20}]
        self.assertEqual(recovery_rungs(tr), [])
        self.assertEqual(list(tr.candidates()), [])
        policy = Mock()
        with self.assertRaisesRegex(ValueError, "terminal"):
            e.student(tr, policy, None, 40)
        policy.predict.assert_not_called()
        with self.assertRaisesRegex(ValueError, "terminal"):
            e.execute(tr, q, 1)


if __name__ == "__main__":
    unittest.main()
