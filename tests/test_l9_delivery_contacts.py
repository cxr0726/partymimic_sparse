"""Substep accounting and counterfactual paths for a carried fruit."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.l9.recovery import recovery_rungs
from partymimic.evokeypoint.l9.recovery_utils import delivery as dl
from partymimic.evokeypoint.l9.recovery_utils.delivery_contacts import DeliveryContacts
from partymimic.evokeypoint.l9.recovery_utils.monitor import Event
from partymimic.evokeypoint.l9.recovery_utils.rollout import Trace


class DeliveryContactsTest(unittest.TestCase):
    def setUp(self):
        self.body = SimpleNamespace(xpos=np.zeros(3))
        self.loads = {}
        self.scene = SimpleNamespace(
            model=SimpleNamespace(opt=SimpleNamespace(timestep=0.005)),
            data=SimpleNamespace(body=lambda _: self.body),
            contacts=lambda: self.loads,
        )
        self.audit = DeliveryContacts()

    def tick(self, step, *, held=0, fruit=0, hand=0, support=1, fingers=1):
        self.loads.update(
            basket_right=hand,
            apple_right=held,
            apple_basket=fruit,
            basket_table=support,
        )
        self.audit.observe(self.scene, step % 4, 200 + step // 4, fingers)

    def test_only_simultaneous_contact_counts_as_a_strike(self):
        self.tick(0, held=3)
        self.tick(1, fruit=12)
        self.assertTrue(self.audit.summary()["ok"])
        saved = self.audit.clone()
        self.tick(2, held=1, fruit=4)
        self.tick(3, held=1, fruit=6)
        self.tick(4, held=1)
        self.tick(5, held=1, fruit=2)
        item = self.audit.summary()["held_apple"]
        self.assertEqual(item["first_tick"], 200.5)
        self.assertAlmostEqual(item["seconds"], 0.015)
        self.assertEqual(item["peak_N"], 6)
        self.assertAlmostEqual(item["impulse_Ns"], 0.06)
        self.assertAlmostEqual(item["longest_s"], 0.010)
        self.assertTrue(saved.summary()["ok"])
        self.assertEqual(saved.summary()["held_apple"]["seconds"], 0)
        self.assertEqual(
            self.audit.event, Event(200, "delivery", "held_apple_basket_contact")
        )

    def test_opening_free_fall_and_reclosed_fingers_are_separate(self):
        self.tick(0, fingers=0.2, held=4, fruit=1)
        self.tick(1, fingers=0.0, fruit=10)
        self.assertIsNone(self.audit.event)
        self.tick(2, fingers=0.8, held=3, fruit=10)
        summary = self.audit.summary()
        self.assertEqual(summary["opening"]["seconds"], 0.005)
        self.assertEqual(summary["free"]["seconds"], 0.005)
        self.assertEqual(summary["reclosed"]["seconds"], 0.005)
        self.assertEqual(self.audit.event.reason, "reclosed_basket_contact")

    def test_hook_after_success_and_basket_lift(self):
        self.tick(0, fingers=0.0, fruit=10)
        self.body.xpos += [0.03, 0.04, 0.02]
        self.tick(1, fingers=0.0, hand=1, support=0)
        summary = self.audit.summary()
        self.assertAlmostEqual(summary["max_basket_drift_m"], 0.05)
        self.assertAlmostEqual(summary["max_basket_rise_m"], 0.02)
        self.assertAlmostEqual(summary["basket_unloaded_s"], 0.005)
        self.assertEqual(self.audit.event.reason, "right_hand_basket_contact")

    def test_choose_first_risk_without_rewriting_task_clock(self):
        self.tick(1, held=2, fruit=0.2)
        failure = Event(247, "delivery", "missed_basket")
        monitor = SimpleNamespace(
            stage="delivery",
            events=[failure],
            delivery_contacts=self.audit,
            timeout=lambda t: Event(t, "delivery", "timeout"),
        )
        trace = Trace(monitor)
        self.assertEqual(trace.event().t, 200)
        self.assertEqual(monitor.events, [failure])
        monitor.events = [Event(182, "delivery", "missed_basket")]
        self.assertEqual(trace.event().t, 182)

    def test_clear_left_extra_motion_preserves_both_ends(self):
        identity = Rotation.identity()
        for sx, sy in [(1, -1), (-1, 1)]:
            pose = np.zeros((150, 6, 7))
            pose[..., 3] = 1
            altered = pose.copy()
            args = (17, 128, 0, identity, np.zeros(3), 0, np.eye(3), sx, sy)
            dl._around_post(pose, *args)
            dl._around_post(altered, *args, clear_left=True)
            np.testing.assert_array_equal(altered[:18], pose[:18])
            np.testing.assert_array_equal(altered[72:], pose[72:])
            np.testing.assert_array_equal(altered[:, 3:], pose[:, 3:])
            extra = altered[34, 2, :3] - pose[34, 2, :3]
            self.assertGreater(extra[0] * sx, 0)
            self.assertLess(extra[1] * sy, 0)
            self.assertGreater(extra[2], 0)

    def test_short_delivery_preserves_one_independent_student_tick(self):
        node = SimpleNamespace(t=119, monitor=SimpleNamespace(milestones={"M4": 90}))
        tr = SimpleNamespace(
            saved={119: node},
            spans=[{"handback_t": 100, "independent_t": 118}],
            before_grip=None,
            candidates=list,
            event=lambda: Event(138, "delivery", "held_apple_basket_contact"),
        )
        self.assertEqual(recovery_rungs(tr), [("after_handover", node, "delivery")])
        tr.event = lambda: Event(137, "delivery", "held_apple_basket_contact")
        self.assertEqual(recovery_rungs(tr), [])

    def test_observed_hit_prioritizes_bypass_for_wide_offset(self):
        trace = SimpleNamespace(monitor=SimpleNamespace(delivery_contacts=self.audit))
        node = SimpleNamespace(
            t=165, tail=SimpleNamespace(pose=range(25)), locked_q=True
        )
        self.tick(0, fruit=1, held=1)
        with (
            patch.object(
                dl, "placement_state", return_value={"xyz_m": [-0.18, 0.31, 0.17]}
            ),
            patch.object(dl, "_candidate", side_effect=lambda *args, **kw: kw),
        ):
            options = next(dl.delivery(Mock(), trace, node))
            self.assertTrue(options["around_post"])
            self.assertTrue(options["clear_left"])

    def test_braking_hint_is_independent_of_the_uncommitted_suffix(self):
        pose = np.zeros((20, 6, 7))
        pose[..., 0] = np.arange(20)[:, None] * 0.003
        pose[..., 3] = 1.0
        hands = np.tile([0, 1], (20, 1))
        full = dl._brake(dl.Queue(pose, hands))
        short = dl._brake(dl.Queue(pose[:10], hands[:10]))
        np.testing.assert_array_equal(full.pose, short.pose)
        np.testing.assert_array_equal(full.hands, short.hands)
        np.testing.assert_array_equal(full.pose[:10], pose[:10])
        speed = np.diff(full.pose[8:, 3, 0])
        self.assertTrue(np.all(np.diff(speed) < 0))
        self.assertAlmostEqual(speed[-1], 0)
