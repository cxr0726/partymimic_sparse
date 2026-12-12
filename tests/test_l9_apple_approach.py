"""Apple-relative pregrasp, closure and frozen-loop quality checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.l9.apple_approach import (
    approach_offsets,
    approach_rank,
    best_probe_index,
    grasp_quality,
    improves_approach,
)


class AppleApproachTest(unittest.TestCase):
    def test_probe_ranking_preserves_ties_and_stops_after_full_retention(self):
        def scored():
            yield 3
            yield 4
            self.fail("Unnecessary perturbation replay after a perfect score")

        self.assertEqual(best_probe_index(scored(), 4), 1)
        self.assertEqual(best_probe_index([2, 3, 3], 4), 1)
        self.assertEqual(best_probe_index([3, 3], 4), 0)
        self.assertEqual(best_probe_index([None, 4], 4), 0)

    def setUp(self):
        self.grasp, self.release, self.start = 60, 135, 16
        self.cavity = np.array([0.09, 0.02, -0.01])
        self.pose = np.zeros((6, 7))
        self.pose[:, 3] = 1
        self.pose[3, 3:] = Rotation.from_euler("x", -50, degrees=True).as_quat(
            scalar_first=True
        )
        self.command = np.tile(self.pose, (150, 1, 1))
        self.apple = Rotation.from_quat(self.pose[3, 3:], scalar_first=True).apply(
            self.cavity
        )
        self.rows = [
            {
                "actual": self.pose.copy(),
                "apple": np.r_[self.apple + [0.02, 0, 0], 1, 0, 0, 0],
                "apple_right_N": 0.0,
            }
            for _ in self.command
        ]

    def offsets(self, **kwargs):
        return approach_offsets(
            self.command,
            self.rows,
            self.grasp,
            self.release,
            self.start,
            1,
            self.cavity,
            **kwargs,
        )

    def test_already_centered_seed_probes_keep_lookahead_without_audit_padding(self):
        from partymimic.evokeypoint.l9 import apple_approach, collector, placement

        self.command[self.release :, 0, 0] = 0.04
        hand = np.zeros((len(self.command), 2))
        for i, row in enumerate(self.rows):
            row["robot_table_N"] = 0.0
            row["apple"][:3] = self.apple
            if self.grasp + 12 <= i < self.release:
                row["apple"][2] += 0.06
                row["actual"][3, 2] += 0.06
                row["apple_right_N"] = 3.0
        scene = SimpleNamespace(snapshot=lambda: "original")
        tracker = SimpleNamespace(future=10, snapshot=lambda: "history")
        probes = [([0.02, 0.0], "shifted")]

        def replay(_scene, _ctl, _init, windows, hands, *, prefix=None, stop_frame=None, **kwargs):
            self.assertEqual(len(windows), len(hands))
            if prefix is not None and prefix.scene_state == "shifted":
                self.assertEqual(len(windows), self.release)
                self.assertEqual(prefix.controller_state, "history")
                self.assertEqual(len(prefix.actions), self.start - tracker.future)
                np.testing.assert_array_equal(
                    windows[-1], self.command[self.release - 1 : self.release + tracker.future]
                )
            n = stop_frame or len(hands)
            return self.rows[: n + 1], np.zeros((n, 29)), np.zeros((n, 4)), []

        geometry = (self.cavity, np.array([1, 0, 0]))
        with (
            patch.object(collector, "_replay_packets", replay),
            patch.object(placement, "apple_grasp_span_geometry", return_value=geometry),
            patch.object(placement, "AppleFingerContacts") as contacts,
            patch.object(apple_approach, "apple_probe_states", return_value=probes),
        ):
            contacts.return_value.report.return_value = {"three_finger_ticks": 14, "opposed_ticks": 16}
            for extra in (0, 70):
                result, info = collector._try_centered_apple_grasp(
                    scene, tracker, None, None, self.command, None, hand, self.rows, None,
                    grasp=self.grasp, release=self.release, earliest=0, side=1,
                    recorded_hold_ticks=50, audit_only_ticks=extra, strict_table=True,
                    robust_apple_grasp=True,
                )
                self.assertIsNone(result)
                self.assertEqual(info["approach_seed"]["position_probes"]["passed"], 1)

    def test_pivots_about_cavity_and_uses_command_heading_not_pelvis_gap(self):
        self.command[:, 0, :2] = [2.5, -1.8]
        self.command[:, 0, 3:] = Rotation.from_euler("z", 90, degrees=True).as_quat(
            scalar_first=True
        )
        offset, tilt, info = self.offsets()
        for v in (offset, tilt):
            np.testing.assert_array_equal(v[:, 0], 0)
            np.testing.assert_array_equal(v[: self.start + 1], 0)
            np.testing.assert_array_equal(v[info["end_frame"] :], 0)
        self.assertAlmostEqual(info["tilt_deg"], 12.0)
        for frame, extra in ((self.grasp - 18, 0.04), (self.grasp, 0.0)):
            rot = Rotation.from_rotvec(tilt[frame, 1]) * Rotation.from_quat(
                self.pose[3, 3:], scalar_first=True
            )
            pos = offset[frame, 1] + rot.apply(self.cavity)
            np.testing.assert_allclose(
                pos - self.apple, [0, 0.02, 0.004 + extra], atol=1e-12
            )
        # A common physical translation and apple spin must not change the target.
        for row in self.rows:
            row["apple"][:3] += [1.3, -0.6, 0.0]
            row["actual"][:, :3] += [1.3, -0.6, 0.0]
            row["apple"][3:] = [0.0, 0.0, 1.0, 0.0]
        again = self.offsets()
        np.testing.assert_allclose(again[0], offset, atol=1e-12)
        np.testing.assert_array_equal(again[1], tilt)

    def test_second_pass_is_planar_and_only_changes_descent_and_initial_lift(self):
        preview = [
            dict(row, apple=row["apple"] + [0.1, -0.01, -0.12, 0, 0, 0, 0])
            for row in self.rows
        ]
        original, tilt, _ = self.offsets()
        updated, rot, info = self.offsets(preview=preview)
        np.testing.assert_array_equal(rot, tilt)
        np.testing.assert_array_equal(
            updated[: self.grasp - 17], original[: self.grasp - 17]
        )
        np.testing.assert_array_equal(updated[:, :, 2], original[:, :, 2])
        np.testing.assert_allclose(
            updated[self.grasp, 1] - original[self.grasp, 1], [0.024, -0.009, 0]
        )
        np.testing.assert_allclose(info["preview_correction_m"], [0.024, -0.009, 0])
        self.start = self.grasp - 8
        self.assertIsNone(self.offsets())

    def test_quality_needs_lift_and_retention_until_scheduled_opening(self):
        def measure():
            return grasp_quality(
                self.rows,
                self.grasp,
                self.release,
                1,
                (self.cavity, np.array([1, 0, 0])),
                {"three_finger_ticks": 14, "opposed_ticks": 16},
            )

        self.assertFalse(measure()["retained"])
        for row in self.rows[self.grasp + 12 :]:
            row["apple_right_N"] = 3.0
            row["apple"][2] += 0.06
            row["actual"][3, 2] += 0.06
        self.assertTrue(measure()["retained"])
        for row in self.rows[self.release - 5 :]:
            row["apple_right_N"] = 0.0
        self.assertFalse(measure()["retained"])
        for row in self.rows[self.release - 20 :]:
            row["apple_right_N"] = 3.0
            row["apple"][0] += 0.025
        self.assertFalse(measure()["retained"])

    def test_centering_cannot_buy_loss_of_opposition_or_a_worse_close(self):
        old = {
            "pre_xy_m": 0.024,
            "closing_xy_m": 0.022,
            "lateral_error_m": 0.021,
            "three_finger_ticks": 9,
            "opposed_ticks": 17,
            "retained": True,
        }
        new = dict(
            old,
            pre_xy_m=0.006,
            closing_xy_m=0.01,
            lateral_error_m=0.002,
            three_finger_ticks=15,
        )
        self.assertTrue(improves_approach(old, new))
        self.assertLess(approach_rank(new), approach_rank(old))
        for change in (
            {"retained": False},
            {"opposed_ticks": 12},
            {"three_finger_ticks": 5},
            {"closing_xy_m": 0.03},
            {"lateral_error_m": 0.025},
        ):
            self.assertFalse(improves_approach(old, dict(new, **change)))
        self.assertFalse(improves_approach(old, None))


if __name__ == "__main__":
    unittest.main()
