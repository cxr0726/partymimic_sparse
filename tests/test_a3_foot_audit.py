import csv
import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from partymimic.evokeypoint.foot_audit import write_foot_frames
from partymimic.evokeypoint.motion_audit import retreat_motion, station_sample


class FootFrameTest(unittest.TestCase):
    def test_terminal_station_uses_last_emitted_preview(self):
        planned = np.zeros((2, 6, 7))
        planned[:, :, 3] = 1
        planned[:, 4, 1] = [0.20, 0.27]
        packet = planned.copy()
        packet[1, 4, 1] = 0.26
        measured = planned.copy()
        measured[1, 4, 1] = 0.16
        rows = [
            {"actual": pose, "foot_ground_N": np.array([150.0, 170.0])}
            for pose in measured
        ]
        report = station_sample(1, planned, [packet], rows)
        self.assertEqual(report["packet_frame"], 0)
        self.assertEqual(report["preview_offset"], 1)
        self.assertEqual(report["planned_ankle_width_m"], 0.27)
        self.assertEqual(report["emitted_fk_ankle_width_m"], 0.26)
        self.assertEqual(report["measured_ankle_width_m"], 0.16)

    def test_sway_uses_commanded_retreat_axis(self):
        poses = np.zeros((3, 6, 7))
        poses[:, :, 3] = 1
        poses[:, 0, :2] = [[2, 1], [1.9, 1.08], [1.8, 0.96]]
        report = retreat_motion(poses, [-0.18, 0.0])
        self.assertAlmostEqual(report["cross_track_peak_to_peak_m"], 0.12)
        self.assertAlmostEqual(report["cross_track_travel_m"], 0.20)
        self.assertAlmostEqual(report["pelvis_roll_peak_to_peak_deg"], 0.0)

    def test_packet_actual_and_following_physics_substeps_share_one_action_row(self):
        target = np.zeros((2, 6, 7))
        target[0, 4, 0] = 1
        packets = np.zeros((2, 2, 6, 7))
        packets[0, 0, 4, 0] = 2
        packets[0, 1, 4, 0] = 20
        replay = [
            {"actual": target[0] + k, "foot_ground_N": [80, 160]} for k in (2, 4, 6)
        ]
        forces = np.zeros((2, 4))
        forces[0, 3] = 12
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feet.csv.gz"
            write_foot_frames(
                path,
                target,
                np.ones((2, 2), bool),
                packets,
                replay,
                forces,
                [(0.1, 0.03, 0), (-0.001, None, 0)],
                {"turn": (0, 1)},
                1,
            )
            with gzip.open(path, "rt", newline="") as stream:
                first, second = csv.DictReader(stream)
        self.assertEqual(first["phase"], "turn")
        for key, value in {
            "left_planned_x": 1,
            "left_packet0_x": 2,
            "left_actual_x": 3,
            "interfoot_substep_3_N": 12,
        }.items():
            self.assertEqual(float(first[key]), value)
        self.assertEqual(second["left_planned_x"], "")
        self.assertEqual(second["left_sole_slip_mps"], "")
        self.assertEqual(float(second["sole_gap_m"]), -0.001)
