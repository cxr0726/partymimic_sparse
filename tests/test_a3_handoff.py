import unittest
from importlib.util import find_spec

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.handoff import (
    planted_pick_support,
    register_manipulation,
)
from partymimic.evokeypoint.skill import compose, inverse


class ManipulationHandoffTest(unittest.TestCase):
    def test_pick_pins_short_shuffle_but_preserves_clearance_and_steps(self):
        feet = np.zeros((32, 2, 3))
        stance = np.ones((32, 2), dtype=bool)
        stance[2:8, :] = False
        feet[2:8, :, 0] = np.linspace(0.0, 0.05, 6)[:, None]
        feet[8:, :, 0] = 0.05
        feet[4, 0, 2] = 0.003
        feet[4, 1, 2] = 0.025
        stance[12:18, 0] = False
        feet[12:18, 0, 0] += np.linspace(0.0, 0.14, 6)
        feet[18:, 0, 0] += 0.14
        stance[23:, 1] = False
        support, held = planted_pick_support(feet, stance)
        self.assertEqual(len(held), 1)
        self.assertEqual(held[0]["side"], "left")
        expected = stance.copy()
        expected[2:8, 0] = True
        np.testing.assert_array_equal(support, expected)
        self.assertFalse(stance[4, 0])

    def test_world_contacts_survive_pelvis_registration_and_object_pose_changes(self):
        frames = 19
        poses = np.zeros((frames, 6, 7))
        poses[..., 3] = 1
        poses[:, 0, :3] = [1.0, 1.0, 0.7]
        poses[:, 2, :3] = [1.0, 1.25, 0.72]
        poses[:, 3, :3] = np.c_[
            np.linspace(1.27, 1.15, frames), np.ones(frames), np.full(frames, 0.62)
        ]
        poses[:, 3, 3:] = Rotation.from_euler("x", 0.24).as_quat(scalar_first=True)
        anchors = {
            "milk": np.array([1.4, 1.1, 0.5, 1, 0, 0, 0]),
            "bin": np.array([1.1, 0.7, 0.1, 1, 0, 0, 0]),
        }
        live = {
            "milk": np.r_[
                [1.37, 1.13, 0.475],
                Rotation.from_euler("z", 0.18).as_quat(scalar_first=True),
            ],
            "bin": np.r_[
                [1.15, 0.67, 0.1],
                Rotation.from_euler("z", -0.25).as_quat(scalar_first=True),
            ],
        }
        measured = np.r_[
            [1.03, 0.98, 0.65],
            Rotation.from_euler("xyz", [0.06, -0.1, np.pi / 2]).as_quat(
                scalar_first=True
            ),
        ]
        close = 5
        placed, info = register_manipulation(
            poses,
            measured,
            anchors,
            live,
            [{"name": "transfer", "start": 7, "end": 14}],
            close,
        )
        np.testing.assert_allclose(placed[0, 0, :3], [1.03, 0.98, 0.7], atol=1e-12)
        np.testing.assert_allclose(
            placed[:, 2, :3], np.tile([0.78, 0.98, 0.72], (frames, 1)), atol=1e-12
        )
        np.testing.assert_allclose(placed[0, 3, :3], [1.03, 1.25, 0.62], atol=1e-12)
        self.assertAlmostEqual(info["yaw_displacement_deg"], 90)
        for t, obj in ((close, "milk"), (7, "milk"), (14, "bin"), (18, "bin")):
            original_local = compose(inverse(anchors[obj]), poses[t, 3])
            grounded_local = compose(inverse(live[obj]), placed[t, 3])
            np.testing.assert_allclose(original_local, grounded_local, atol=1e-12)

        # A passive wrist captured at the table follows the full pelvis frame,
        # including pitch and height, without moving the carton contact.
        left_local = np.r_[
            [0.08, 0.18, 0.01],
            Rotation.from_euler("xyz", [0.2, -0.3, 0.15]).as_quat(scalar_first=True),
        ]
        poses[:, 0, 2] -= np.linspace(0, 0.1, frames)
        poses[:, 0, 3:] = Rotation.from_euler(
            "y", np.linspace(0, 0.25, frames)[:, None]
        ).as_quat(scalar_first=True)
        placed, info = register_manipulation(
            poses,
            measured,
            anchors,
            live,
            [{"name": "transfer", "start": 7, "end": 14}],
            close,
            passive_left_wrist=compose(measured, left_local),
        )
        np.testing.assert_allclose(info["passive_left_wrist_in_pelvis"], left_local)
        np.testing.assert_allclose(
            compose(inverse(placed[:, 0]), placed[:, 2]),
            np.tile(left_local, (frames, 1)),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            compose(inverse(live["milk"]), placed[close, 3]),
            compose(inverse(anchors["milk"]), poses[close, 3]),
            atol=1e-12,
        )

    @unittest.skipUnless(find_spec("osqp") and find_spec("mjlab"), "requires A-3 IK")
    def test_passive_wrist_follows_the_solved_pelvis_during_a_low_reach(self):
        import mujoco as mj

        from partymimic.evokeypoint.ik import WholeBodyIK
        from partymimic.robot import get_robot

        model = mj.MjModel.from_xml_path(get_robot("g1mj").mjcf_path)
        ik = WholeBodyIK(model)
        data = ik.data
        data.qpos[ik.root_q : ik.root_q + 3] = [0, 0, 0.78]
        for side in ("left", "right"):
            for part, value in (
                ("hip_pitch", -0.3),
                ("knee", 0.6),
                ("ankle_pitch", -0.3),
                ("elbow", 1),
            ):
                data.qpos[model.joint(f"{side}_{part}_joint").qposadr] = value
        mj.mj_forward(model, data)
        initial = data.qpos.copy()
        start = np.c_[data.xpos[ik.bodies], data.xquat[ik.bodies]]
        targets = np.tile(start, (40, 1, 1))
        targets[:, 3, 2] -= 0.28 * np.linspace(0, 1, len(targets))
        support = np.ones((len(targets), 2), dtype=bool)
        relative = compose(inverse(start[0]), start[2])[:3]
        for bind, bound in ((False, 0.09), (True, 0.04)):
            solved, _ = ik.solve(targets, support, initial, passive_left_in_pelvis=bind)
            hip, wrist = solved[-1, [0, 2]]
            self.assertGreater(start[0, 2] - hip[2], 0.09)
            error = np.linalg.norm(compose(inverse(hip), wrist)[:3] - relative)
            if bind:
                self.assertLess(error, bound)
            else:
                self.assertGreater(error, bound)

    @unittest.skipUnless(find_spec("osqp") and find_spec("mjlab"), "requires A-3 IK")
    def test_low_pick_waist_preference_fades_before_transport(self):
        import mujoco as mj

        from partymimic.evokeypoint.ik import WholeBodyIK
        from partymimic.robot import get_robot

        model = mj.MjModel.from_xml_path(get_robot("g1mj").mjcf_path)
        ik = WholeBodyIK(model)
        data = ik.data
        data.qpos[ik.root_q : ik.root_q + 3] = [0, 0, 0.70]
        for side in ("left", "right"):
            for name, angle in (
                ("hip_pitch", -0.5),
                ("knee", 1),
                ("ankle_pitch", -0.5),
                ("elbow", 1),
            ):
                data.qpos[model.joint(f"{side}_{name}_joint").qposadr] = angle
        for name in ("waist_roll_joint", "waist_pitch_joint"):
            data.qpos[model.joint(name).qposadr] = 0.35
        mj.mj_forward(model, data)
        target = np.c_[data.xpos[ik.bodies], data.xquat[ik.bodies]]
        start = data.qpos.copy()
        targets = np.tile(target, (85, 1, 1))
        stance = np.ones((len(targets), 2), bool)
        _, ordinary = ik.solve(targets, stance, start)
        _, low = ik.solve(targets, stance, start, sagittal_pick_end=48)
        waist = np.array(ik.waist_indices) + 7
        self.assertLess(abs(low[20, waist[0]]), np.deg2rad(10))
        self.assertGreater(low[20, waist[1]], np.deg2rad(10))
        np.testing.assert_allclose(low[-1, waist], ordinary[-1, waist], atol=1e-4)
