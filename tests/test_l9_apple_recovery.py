"""The apple stage guard needs sustained pickup and evidence of loss."""

import unittest

import numpy as np

from partymimic.evokeypoint.l9.apple_recovery import apple_checkpoints, apple_stage_fault
from partymimic.evokeypoint.l9.collector import _apple_delivery_only_failed


class AppleStageTest(unittest.TestCase):
    grasp = 20
    release = 65

    def rows(self, *, lift=True, drop=False, brief_gap=False):
        rows = []
        for frame in range(80):
            actual = np.zeros((6, 7))
            actual[:, 3] = 1
            raised = lift and frame >= 27
            actual[3, :3] = (0.006 * max(0, frame - 27), 0, 0.07 if raised else 0)
            apple = np.r_[actual[3, :3], 1, 0, 0, 0]
            load = 8.0 if frame >= self.grasp else 0.0
            if drop and frame >= 57:
                apple[:3] = (actual[3, 0] - 0.006 * (frame - 56), 0, 0.01)
                load = 0.0
            if brief_gap and 43 <= frame < 46:
                load = 0.0
            rows.append({"actual": actual, "apple": apple, "apple_right_N": load})
        return rows

    def test_touch_without_stable_lift_is_a_grasp_failure(self):
        rows = self.rows(lift=False)
        rows[28]["apple"][2] = 0.05  # A transient bounce is insufficient.
        fault = apple_stage_fault(rows, self.grasp, self.release, 1)
        self.assertEqual(fault.stage, "grasp")
        self.assertIsNone(fault.stable_frame)

    def test_carry_loss_requires_contact_gap_and_separation_after_stable_lift(self):
        fault = apple_stage_fault(self.rows(drop=True), self.grasp, self.release, 1)
        self.assertEqual((fault.stage, fault.stable_frame, fault.frame), ("carry", 31, 61))

    def test_brief_contact_gap_does_not_replace_a_held_release_with_carry_loss(self):
        rows = self.rows(brief_gap=True)
        fault = apple_stage_fault(rows, self.grasp, self.release, 1)
        self.assertEqual((fault.stage, fault.frame), ("release", self.release))
        self.assertIsNone(apple_stage_fault(rows, self.grasp, self.release, 1, delivered=True))
        for row in rows[self.release - 6:self.release]:
            row["apple_right_N"] = 0.0
        self.assertIsNone(apple_stage_fault(rows, self.grasp, self.release, 1))

    def test_pregrasp_checkpoint_excludes_the_first_changed_packet_horizon(self):
        frames = apple_checkpoints(grasp=100, release=180, earliest=70, future=10)
        self.assertEqual(min(frames), 60)
        self.assertIn(100, frames)
        self.assertNotIn(180, frames)

    def test_basket_geometry_and_delivery_hold_can_both_fail_before_release_retry(self):
        checks = {"apple_in_basket": False, "settled_delivery_hold": False, "standing": True, "apple_lifted": True}
        self.assertTrue(_apple_delivery_only_failed({"passed": False, "checks": checks}))
        checks["apple_lifted"] = False
        self.assertFalse(_apple_delivery_only_failed({"passed": False, "checks": checks}))


if __name__ == "__main__":
    unittest.main()
