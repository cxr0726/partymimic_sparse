import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.layout import (
    carton_support_margin,
    load_spawn_stance,
    place_carton,
    place_table,
    sample_layout,
    setback_spawn,
)


class A3LayoutTest(unittest.TestCase):
    def test_carton_displacement_and_rotated_footprint_use_table_axes(self):
        yaw = Rotation.from_euler("z", 90, degrees=True).as_quat(scalar_first=True)
        table = np.r_[[2.0, 1.0, 0.6], yaw]
        carton = np.array([2.0, 1.0, 0.65, 1, 0, 0, 0.0])
        anchors = {"milk": carton, "table": table}
        size = [1.0, 0.6, 0.1]
        corners = np.array([[x, y, 0] for x in (-0.10, 0.10) for y in (-0.02, 0.02)])
        source_xy = carton[:2].copy()
        place_carton(anchors, source_xy, (0.1, -0.15))
        np.testing.assert_allclose(carton[:3], [2.15, 1.10, 0.65])
        self.assertAlmostEqual(
            carton_support_margin(table, size, carton, corners), 0.05
        )
        # The anchor is inside the tabletop but the rotated envelope overhangs.
        place_carton(anchors, source_xy, (0.1, -0.24))
        self.assertAlmostEqual(
            carton_support_margin(table, size, carton, corners), -0.04
        )
        place_carton(anchors, source_xy, (0, 0))
        np.testing.assert_array_equal(carton[:2], source_xy)
        for invalid in ((1, 2, 3), (1, np.nan)):
            with self.assertRaises(ValueError):
                place_carton(anchors, source_xy, invalid)

    def test_spawn_stance_transports_only_donor_reset(self):
        from partymimic.g1.g1_constants import G1_JOINT_NAMES

        def pose(xyz, roll_pitch_yaw):
            rotation = Rotation.from_euler("xyz", roll_pitch_yaw, degrees=True)
            return [*xyz, *rotation.as_quat(scalar_first=True)]

        initial = {
            "joint_names": list(G1_JOINT_NAMES),
            "root_pose": pose([1, 2, 0.78], [-1, -2, 75]),
        }
        donor = {
            "joint_names": list(G1_JOINT_NAMES),
            "root_pose": pose([9, 8, 0.75], [-8, 6, -15]),
            "root_qvel": [1.0, 0.0, -0.15, 0.2, -0.1, 0.3],
            "joint_pos": np.linspace(-0.6, 0.6, 29).tolist(),
            "joint_vel": np.linspace(0.2, -0.1, 29).tolist(),
            "hand": [0.0, 1.0],
            "anchors": {"milk": [8, 8, 8, 1, 0, 0, 0]},
        }
        skill = {"source": {"task": "test", "episode_index": 1}, "initial": donor}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "donor.json"
            path.write_text(json.dumps(skill))
            reset, provenance = load_spawn_stance(initial, path)
            self.assertEqual(
                set(reset), {"root_pose", "root_qvel", "joint_pos", "joint_vel"}
            )
            np.testing.assert_array_equal(reset["root_pose"][:3], [1, 2, 0.75])
            angles = Rotation.from_quat(
                reset["root_pose"][3:], scalar_first=True
            ).as_euler("xyz", degrees=True)
            np.testing.assert_allclose(angles, [-8, 6, 75], atol=1e-12)
            np.testing.assert_allclose(
                reset["root_qvel"], [0, 1, -0.15, 0.2, -0.1, 0.3], atol=1e-12
            )
            np.testing.assert_array_equal(reset["joint_pos"], donor["joint_pos"])
            np.testing.assert_array_equal(reset["joint_vel"], donor["joint_vel"])
            self.assertEqual(
                provenance["sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
            )
            self.assertEqual(provenance["source_episode"], 1)
            same, _ = load_spawn_stance(donor, path)
            for key, value in same.items():
                self.assertEqual(
                    value.tobytes(), np.asarray(donor[key], dtype=float).tobytes()
                )
            donor["joint_names"][0], donor["joint_names"][1] = (
                donor["joint_names"][1],
                donor["joint_names"][0],
            )
            path.write_text(json.dumps(skill))
            with self.assertRaisesRegex(ValueError, "SDK joint names"):
                load_spawn_stance(initial, path)

    def test_carton_stays_on_table_while_bin_stays_on_floor(self):
        anchors = {
            key: np.array([0.0, 0, z, 1, 0, 0, 0])
            for key, z in (("table", 0.6), ("milk", 0.75), ("bin", 0.0))
        }
        size = (0.65, 1.0, 0.1)
        self.assertEqual(place_table(anchors, size, None), (0.65, 0.0))
        top, dz = place_table(anchors, size, 0.58)
        self.assertAlmostEqual(top, 0.58)
        self.assertAlmostEqual(dz, -0.07)
        self.assertAlmostEqual(anchors["milk"][2] - top, 0.10)
        self.assertEqual(anchors["bin"][2], 0.0)
        with self.assertRaises(ValueError):
            place_table(anchors, size, 0.06)

    def test_setback_uses_oriented_edge_and_preserves_robot_pose(self):
        yaw = Rotation.from_euler("z", 90, degrees=True).as_quat(scalar_first=True)
        table = np.r_[[2.0, 1.0, 0.65], yaw]
        spawn = np.array([2.0, 2.5, 0.78, 1, 0, 0, 0])
        size = (2.0, 1.0, 0.1)
        moved, gap = setback_spawn(spawn, table, size, 0.8)
        self.assertAlmostEqual(gap, 1.3)
        np.testing.assert_allclose(moved, spawn + [0, 0.8, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(setback_spawn(spawn, table, size, 0)[0], spawn)
        with self.assertRaises(ValueError):
            setback_spawn(table, table, size, 0.1)

    def test_independent_reproducible_layout_streams(self):
        self.assertEqual(
            sample_layout(42), {"start_setback": 0.0, "table_height": None}
        )
        ranges = ((0.2, 1.0), (0.55, 0.75))
        both = sample_layout(42, *ranges)
        self.assertEqual(both, sample_layout(42, *ranges))
        self.assertNotEqual(both, sample_layout(43, *ranges))
        self.assertEqual(
            both["start_setback"], sample_layout(42, ranges[0])["start_setback"]
        )
        self.assertEqual(
            both["table_height"], sample_layout(42, None, ranges[1])["table_height"]
        )
        with self.assertRaises(ValueError):
            sample_layout(42, (1.0, -0.1))
        random_carton = sample_layout(42, *ranges, (-0.005, 0.05), (-0.10, 0.10))
        self.assertEqual(random_carton["start_setback"], both["start_setback"])
        self.assertEqual(random_carton["table_height"], both["table_height"])
        depth, lateral = random_carton["milk_offset_xy"]
        self.assertLessEqual(-0.005, depth)
        self.assertLessEqual(depth, 0.05)
        self.assertEqual(
            sample_layout(42, milk_lateral_range=(-0.10, 0.10))["milk_offset_xy"],
            [0.0, lateral],
        )
        with self.assertRaises(ValueError):
            sample_layout(42, milk_depth_range=(0.05, -0.05))
