"""Contact, velocity, and rewind tests for handback of a held apple."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.l9.recovery import Recovery, recovery_rungs
from partymimic.evokeypoint.l9.recovery_utils.delivery import (
    _around_post,
    check_release,
    delivery,
    placement_state,
    ready_to_place,
)
from partymimic.evokeypoint.l9.recovery_utils.stream import LOOKAHEAD, Queue


def row(x=-0.083, y=0.01, z=0.18, speed=0.09, force=4.0, closed=1.0):
    return SimpleNamespace(
        place={"xyz_m": [x, y, z], "speed_xy_mps": speed, "hand_N": force},
        hands=[0.0, closed],
        apple=np.array([x, y, z]),
        basket=np.zeros(3),
    )


class DeliveryTest(unittest.TestCase):
    def test_longer_body_blend_does_not_retime_fingers(self):
        pose = np.zeros((50, 6, 7))
        pose[..., 3] = 1
        old = Queue(pose.copy(), np.ones((50, 2)))
        pose[..., 0] = 1
        incoming = Queue(pose, np.zeros((50, 2)))
        normal = old.splice(incoming)
        slower = old.splice(incoming, pose_blend=15)
        np.testing.assert_array_equal(slower.hands, normal.hands)
        np.testing.assert_array_equal(slower.pose[:10], old.pose[:10])
        np.testing.assert_array_equal(slower.pose[25:], incoming.pose[25:])
        self.assertAlmostEqual(slower.pose[17, 3, 0], 0.5)
        self.assertAlmostEqual(normal.pose[17, 3, 0], 1)
        with self.assertRaises(ValueError):
            old.tail(26).splice(incoming, pose_blend=15)

    def test_avoid_handle_post_in_basket_frame_on_either_side(self):
        base = np.array([1.4, -0.9, 0.7])
        R = Rotation.from_euler("z", 0.6).as_matrix()
        offset = np.array([0.34, -0.11, 0])
        heading = Rotation.from_euler("z", -0.3)
        grip = np.array([0.1, 0, -0.07])
        for sx, sy in [(1, -1), (-1, 1)]:
            with self.subTest(sx=sx, sy=sy):
                local = np.linspace([0, sy * 0.24, 0.21], [sx * 0.11, 0, 0.17], 129)
                path = np.zeros((129, 6, 7))
                path[..., 3] = 1
                path[:, 3, :3] = heading.apply(local @ R.T + base - offset) - grip
                original = path.copy()
                _around_post(path, 17, 128, offset, heading, grip, base, R, sx, sy)
                np.testing.assert_array_equal(path[:LOOKAHEAD], original[:LOOKAHEAD])
                np.testing.assert_array_equal(path[:, 4:], original[:, 4:])
                apple = (heading.inv().apply(path[:, 3, :3] + grip) + offset - base) @ R
                np.testing.assert_allclose(apple[-1], local[-1], atol=1e-12)
                self.assertGreater(sy * apple[56, 1], 0.28)
                self.assertGreater(sx * apple[72, 0], 0.13)
                left = heading.inv().apply(path[-1, 2, :3]) @ R
                self.assertGreater(sx * left[0], 0)
                self.assertLess(sy * left[1], 0)

    def test_throw_or_rolling_along_side_does_not_qualify(self):
        seq = [row() for _ in range(14)] + [row(closed=0.3), row(force=0.0, closed=0.0)]
        valid = check_release(seq, 0)
        self.assertTrue(valid["ok"])
        self.assertEqual((valid["open_t"], valid["detach_t"]), (14, 16))
        for k in (13, 15):
            for invalid in (row(x=-0.218), row(speed=0.87), row(y=0.12), row(z=0.02)):
                seq[k].place.update(invalid.place)
                seq[15].place["hand_N"] = 0.0
                self.assertFalse(check_release(seq, 0)["ok"])
            seq[k].place = row().place
            seq[15].place["hand_N"] = 0.0

    def test_lost_before_student_and_never_opened(self):
        self.assertEqual(check_release([row()] * 15, 0)["reason"], "never_released")
        self.assertEqual(
            check_release([row()] * 12 + [row(force=0)], 0)["reason"],
            "lost_before_open",
        )
        early = [row()] * (LOOKAHEAD - 1) + [row(force=0, closed=0)]
        self.assertEqual(check_release(early, 0)["reason"], "lost_before_open")

    def test_relative_measurement_in_rotating_basket(self):
        r = Rotation.from_euler("z", 0.7).as_matrix()
        x = np.array([-0.08, 0.01, 0.18])
        b = SimpleNamespace(xpos=np.array([1.1, -2.0, 0.4]), xmat=r.ravel())
        a = SimpleNamespace(xpos=b.xpos + r @ x)
        v = np.array([0.25, 0.21, -0.08, 0.0, 0.0, 0.16])
        va = v[:3] + r @ np.cross(v[3:], x)
        scene = Mock()
        scene.data.body.side_effect = {"basket": b, "apple": a}.__getitem__
        scene.data.joint.side_effect = {
            "apple_free": SimpleNamespace(qvel=va),
            "basket_free": SimpleNamespace(qvel=v),
        }.__getitem__
        scene.contacts.return_value = {"apple_right": 1.0}
        state = placement_state(scene)
        np.testing.assert_allclose(state["xyz_m"], x)
        self.assertAlmostEqual(state["speed_xy_mps"], 0.0)

    def test_cannot_pass_on_single_quiet_sample(self):
        trace = SimpleNamespace(rows=[row() for _ in range(6)])
        scene = Mock()
        scene.data.body.return_value.xmat = np.eye(3)
        scene.contacts.return_value = {"foot_ground_N": [110, 170]}
        with patch(
            "partymimic.evokeypoint.l9.recovery_utils.delivery.placement_state",
            side_effect=lambda s: row().place,
        ):
            self.assertTrue(ready_to_place(scene, trace)["ok"])
            trace.rows[1].apple[0] += 0.01
            self.assertFalse(ready_to_place(scene, trace)["ok"])
            trace.rows[1] = row()
            scene.contacts.return_value["foot_ground_N"][0] = 4
            self.assertFalse(ready_to_place(scene, trace)["ok"])

    def test_delivery_requires_valid_locked_suffix(self):
        node = SimpleNamespace(
            tail=Queue(np.zeros((10, 6, 7)), np.zeros((10, 2))),
            locked_q=np.zeros((10, 36)),
        )
        p, info = next(delivery(None, None, node))
        self.assertIsNone(p)
        self.assertEqual(info["reason"], "missing_delivery_prefix")


class LadderTest(unittest.TestCase):
    def test_recursive_search_cannot_use_the_parent_reserve(self):
        engine = Mock()
        rec = Recovery(engine, None, None, None, {}, None, None, ".", budget=6)
        rec.calls = 3
        branch = SimpleNamespace(
            spans=[{"handback_t": 75}], monitor=SimpleNamespace(stage="apple")
        )
        self.assertIsNone(rec.search(branch, branch_limit=3))
        self.assertEqual(rec.budget - rec.calls, 3)
        engine.restore.assert_not_called()

    def test_do_not_cross_a_longer_body_blend(self):
        tr = Mock(spans=[{"handback_t": 100, "independent_t": 125}], before_grip=None)
        tr.candidates.return_value = [
            ("near", SimpleNamespace(t=130), "delivery"),
            ("mid", SimpleNamespace(t=125), "delivery"),
            ("M4", SimpleNamespace(t=120), "delivery"),
        ]
        self.assertEqual([t for t, _, _ in recovery_rungs(tr)], ["near"])

    def test_m1_pregrip_is_an_alternative_not_a_fifth_rung(self):
        def fork(t):
            n = SimpleNamespace(t=t, monitor=Mock())
            n.monitor.gates.return_value = {"basket": ""}
            return n

        grip = fork(210)
        tr = Mock(spans=[], before_grip=grip)
        tr.rows = [SimpleNamespace(hands=[float(t >= 245), 0]) for t in range(501)]
        tr.candidates.return_value = [
            ("near", fork(450), "carry"),
            ("mid", fork(410), "carry"),
            ("pregrip", grip, "basket"),
            ("M2", fork(310), "carry"),
            ("M1", fork(70), "basket"),
        ]
        self.assertEqual(
            [tag for tag, _, _ in recovery_rungs(tr)], ["near", "mid", "M2", "pregrip"]
        )
        tr.spans = [{"handback_t": 300}]
        self.assertEqual([tag for tag, _, _ in recovery_rungs(tr)], ["near", "mid"])

    def test_do_not_use_pregrip_with_damaged_objects(self):
        tr = Mock(spans=[])
        tr.before_grip.t = 200
        tr.before_grip.monitor.gates.return_value = {"basket": "object_moved"}
        tr.candidates.return_value = [("M1", SimpleNamespace(t=80), "basket")]
        self.assertEqual(recovery_rungs(tr)[0][0], "M1")
