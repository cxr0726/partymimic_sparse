import unittest

import numpy as np

from partymimic.evokeypoint.gait_metrics import foot_alignment, footfall_report


class GaitMetricsTest(unittest.TestCase):
    def test_foot_alignment_follows_pelvis_yaw_and_excludes_next_phase_impact(self):
        from scipy.spatial.transform import Rotation

        poses = np.zeros((4, 6, 7))
        poses[:, :, 3] = 1
        for body, angle in ((0, 170), (4, -175), (5, 162)):
            poses[:, body, 3:] = Rotation.from_euler("z", angle, degrees=True).as_quat(
                scalar_first=True
            )
        lateral = Rotation.from_euler("z", 170, degrees=True).apply([0, 0.22, 0])
        poses[:, 4, :3] = lateral
        load = np.ones((4, 2)) * 80
        impacts = np.zeros((3, 4))
        impacts[1, 3] = 7
        impacts[2, 0] = 12
        result = foot_alignment(poses, load, impacts, 0, 2)
        self.assertAlmostEqual(result["min_lateral_ankle_spacing_m"], 0.22)
        self.assertAlmostEqual(result["loaded_median_outward_deg"]["left"], 15)
        self.assertAlmostEqual(result["loaded_median_outward_deg"]["right"], 8)
        self.assertEqual(result["interfoot_peak_N"], 7)
        self.assertEqual(result["interfoot_substeps_above_1N"], 1)
        self.assertAlmostEqual(
            result["sustained_80N_ankle_rotation_speed_p90_degps"], 0
        )

    def test_stride_uses_two_landings_of_the_same_foot(self):
        poses = np.zeros((15, 6, 7))
        poses[10:, 4, 0] = 0.43
        support = np.ones((15, 2), bool)
        support[2:4, 0] = False
        support[8:10, 0] = False
        report = footfall_report(
            poses, support, poses, support * 100.0, np.array([1, 0]), frame_offset=90
        )
        for source in ("planned", "measured"):
            first, second = report[source]
            self.assertIsNone(first["same_foot_stride_along_chord_m"])
            self.assertEqual(second["frame"], 100)
            self.assertAlmostEqual(second["same_foot_stride_along_chord_m"], 0.43)

    def test_touchdown_uses_actual_load_and_reports_signed_forward_spacing(self):
        # Travel along world Y so the sign and projection do not depend on world X.
        poses = np.zeros((12, 6, 7))
        poses[:, 4, :2] = [-0.1, 0.18]
        poses[:, 5, :2] = [0.1, 0.02]
        support = np.ones((12, 2), bool)
        support[4:7, 0] = False
        load = np.full((12, 2), 100.0)
        # Initial loading and a one-frame drop on the right do not count.
        load[:2] = 0.0
        load[4, 1] = 0.0
        load[5:8, 0] = 0.0
        measured = poses.copy()
        measured[:, 4, 1] = 0.15
        report = footfall_report(poses, support, measured, load, np.array([0.0, 1.0]))
        self.assertEqual(len(report["planned"]), 1)
        self.assertEqual(len(report["measured"]), 1)
        self.assertEqual(report["planned"][0]["frame"], 7)
        self.assertEqual(report["measured"][0]["frame"], 8)
        self.assertEqual(report["measured"][0]["foot"], "left")
        self.assertAlmostEqual(report["planned"][0]["step_along_chord_m"], 0.16)
        self.assertAlmostEqual(report["measured"][0]["step_along_chord_m"], 0.13)
        turn = footfall_report(poses, support, measured, load, np.zeros(2))
        self.assertIsNone(turn["measured"][0]["step_along_chord_m"])
