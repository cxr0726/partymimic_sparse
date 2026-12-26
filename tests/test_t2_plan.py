"""T2 spatial retargeting, scene perturbations and end-to-end regression."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.t2 import DEFAULT_ONNX
from partymimic.evokeypoint.t2.collector import _needs_settling, collect, layout
from partymimic.evokeypoint.t2.demo import DEFAULT_SKILL, load_skill
from partymimic.evokeypoint.t2.grasp_check import perturb
from partymimic.evokeypoint.t2.plan import REACH_TICKS, move, reach_to_bottle
from partymimic.evokeypoint.t2.scene import ASSET_DIR, HUSCALE_DIR


class T2PlanTest(unittest.TestCase):
    def test_reach_passes_through_pregrasp_without_a_stop_or_retreat(self):
        start = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (6, 1))
        goal = start.copy()
        goal[3, :3] = [0.16, 0.01, -0.11]
        pre = np.array([0.085, -0.04, -0.06])
        path = reach_to_bottle(start, pre, goal)
        mid = REACH_TICKS // 2 - 1
        np.testing.assert_allclose(path[mid, 3, :3], pre)
        np.testing.assert_allclose(path[-1], goal)
        speed = np.diff(path[:, 3, 0])
        self.assertTrue(np.all(speed > 0))
        self.assertGreater(speed[mid], 0.004)

    def test_wrist_probe_respects_heading_and_does_not_change_archive(self):
        cmd = np.zeros((60, 6, 7))
        cmd[..., 3] = 1
        yaw = Rotation.from_euler("z", np.full((60, 1), np.pi / 2))
        result = perturb(cmd, yaw, 40, [0, 0.02, 0])
        np.testing.assert_array_equal(result[:16], cmd[:16])
        np.testing.assert_allclose(result[35:, 3, 0], -0.02)
        np.testing.assert_allclose(result[:, 3, 1:], cmd[:, 3, 1:], atol=1e-12)
        np.testing.assert_array_equal(
            result[:, [0, 1, 2, 4, 5]], cmd[:, [0, 1, 2, 4, 5]]
        )
        self.assertFalse(cmd[..., 0].any())

    def test_station_sampling_is_reproducible_and_keeps_box_on_table(self):
        poses = {
            "box": [0.1, 0.2, 0.756, 1, 0, 0, 0],
            "target_table": [0, 0, 0.375, 1, 0, 0, 0],
            "source_table": [0, 2, 0.375, 1, 0, 0, 0],
            "bottle": [0, 2, 0.875, 1, 0, 0, 0],
        }
        skill = {"anchors": poses, "root_pose": [0, 0, 0.7, 1, 0, 0, 0]}
        first, spawn = layout(skill, 0)
        second, spawn2 = layout(skill, 0)
        nominal, root = layout(skill)
        np.testing.assert_array_equal(spawn, spawn2)
        np.testing.assert_array_equal(root, skill["root_pose"])
        for name in first:
            np.testing.assert_array_equal(nominal[name], poses[name])
            np.testing.assert_array_equal(first[name], second[name])
            np.testing.assert_array_equal(first[name][2:], nominal[name][2:])
        np.testing.assert_allclose(
            first["box"] - first["target_table"],
            nominal["box"] - nominal["target_table"],
        )
        self.assertGreater(np.linalg.norm(first["bottle"] - nominal["bottle"]), 0)

    def test_knots_use_local_ticks_and_no_duplicate_seam(self):
        start = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (6, 1))
        goal = start.copy()
        goal[3, 1] = 0.2
        result = move(start, (12, goal), (10, start))
        self.assertEqual(result.shape, (22, 6, 7))
        self.assertEqual(int(np.argmax(result[:, 3, 1])), 11)
        np.testing.assert_allclose(result[11], goal)
        np.testing.assert_allclose(result[-1], start)
        self.assertLess(result[12, 3, 1], 0.2)

    def test_extension_is_only_for_a_rolling_bottle(self):
        def result(reasons):
            return {"accepted": False, "trial": {"failures": reasons}}

        self.assertTrue(_needs_settling(result(["settled"])))
        self.assertFalse(_needs_settling(result(["settled", "no_drop"])))
        self.assertFalse(_needs_settling(result(["full_object_containment"])))
        self.assertFalse(_needs_settling({"accepted": True}))

    def test_existing_episode_is_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory) / "report.json"
            sentinel.write_text("original")
            with self.assertRaises(FileExistsError):
                collect({}, directory)
            self.assertEqual(sentinel.read_text(), "original")

    @unittest.skipUnless(
        all(
            f.is_file()
            for f in (
                DEFAULT_SKILL,
                DEFAULT_ONNX,
                DEFAULT_ONNX.with_suffix(".yaml"),
                HUSCALE_DIR / "tasks/task2/scene_room.xml",
                ASSET_DIR / "resources/robots/g1_sonic/g1_29dof_with_hand.xml",
            )
        ),
        "requires the T2 skill, meshes, and frozen Sparse5",
    )
    def test_sparse5_without_source_time_series(self):
        skill = load_skill()
        # No event indices, per-step HuScale states, or source joint targets.
        for event in skill["keyframes"].values():
            for name in ("frame", "joints", "hand", "poses", "bottle"):
                del event[name]
        with tempfile.TemporaryDirectory() as directory:
            report = collect(skill, directory)
            self.assertTrue(report["accepted"], report)
            self.assertEqual(report["approach_mode"], "registered")
            calibration = report["calibration"]
            feet = np.array(calibration["initial_feet"])
            np.testing.assert_allclose(feet[:, 2], 0.035)
            np.testing.assert_allclose(feet[:, 4:6], 0.0)
            for station in (calibration, calibration["delivery"]):
                distances = [
                    np.linalg.norm(attempt["arrival_error_xy_m"])
                    for attempt in station["station_attempts"]
                ]
                self.assertEqual(station["selected_station"], np.argmin(distances))
            self.assertEqual(report["max_qpos_error"], 0.0)
            self.assertEqual((report["physics_hz"], report["control_hz"]), (200, 50))
            self.assertLess(report["frames"], skill["provenance"]["source_steps"])
            self.assertGreater(report["trial"]["bottle_lift_m"], 0.1)
            grip = report["trial"]["grip"]
            self.assertLess(grip["median_palm_clearance_m"], 0.015)
            self.assertGreater(grip["four_or_more_links_fraction"], 0.9)
            self.assertTrue(report["vla_replay"]["passed"])
            with np.load(Path(directory) / "reference_1d.npz") as saved:
                self.assertEqual(
                    saved["cmd_ref_kp_pose_w"].shape, (report["frames"], 6, 7)
                )
                self.assertEqual(set(saved["stage_id"]), set(range(5)))
                frames = report["stage_frames"]
                pick = frames["approach"]
                place = pick + frames["grasp"] + frames["carry"]
                for boundary in (pick, place):
                    for key in ("fk_witness", "cmd_ref_kp_pose_w"):
                        array = saved[key]
                        np.testing.assert_allclose(
                            array[boundary], array[boundary - 1], atol=1e-10, rtol=0
                        )
                self.assertFalse(saved["cmd_hand"][:, 0].any())
                self.assertEqual(saved["cmd_hand"][-1, 1], 0.0)
