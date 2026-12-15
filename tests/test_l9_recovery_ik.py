"""L-9 state-fork geometry, with a real G1 skeleton but no dataset or GPU."""

import json
import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.ik import WholeBodyIK, verify_fk_packets
from partymimic.evokeypoint.l9.recovery_utils.ik import (
    project_reference,
    project_repair,
    replay_fk_certificate,
)
from partymimic.evokeypoint.scene import BODY_NAMES
from partymimic.robot import get_robot


class RecoveryGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        robot = get_robot("g1mj")
        model = mj.MjModel.from_xml_path(robot.mjcf_path)
        joints = [model.joint(n).id for n in robot.joint_names]
        data = mj.MjData(model)
        ids = np.array([model.body(name).id for name in BODY_NAMES])
        cls.scene = SimpleNamespace(
            model=model,
            data=data,
            robot=robot,
            body_ids=ids,
            root_qadr=0,
            q_indices=model.jnt_qposadr[joints],
        )
        data.qpos[cls.scene.q_indices] = robot.default_joint_pos_list()
        mj.mj_forward(model, data)
        cls.start = data.qpos.copy()
        cls.pose = np.c_[data.xpos[ids], data.xquat[ids]]

    def test_relative_offset_respects_both_gauges_and_boundaries(self):
        actual = np.tile(self.pose, (60, 1, 1))
        actual[:, :, 0] += np.linspace(0, 0.01, len(actual))[:, None]
        nominal = actual.copy()
        nominal[..., :2] += [1.5, -0.4]
        delta = np.zeros((len(actual), 3))
        delta[10:-10, 0] = 0.025 * np.sin(np.linspace(0, np.pi, 40)) ** 2
        for side, k in (("left", 2), ("right", 3)):
            result, info = project_repair(
                self.scene, nominal, actual, delta, side, start_qpos=self.start
            )
            self.assertTrue(info["ok"], info)
            json.dumps(info, allow_nan=False)
            self.assertLess(info["max_support_error_m"], 0.001)
            np.testing.assert_array_equal(result[:10], nominal[:10])
            np.testing.assert_array_equal(result[-10:], nominal[-10:])
            inactive = np.arange(6) != k
            np.testing.assert_array_equal(result[:, inactive], nominal[:, inactive])
            np.testing.assert_array_equal(result[..., 3:], nominal[..., 3:])
            np.testing.assert_allclose(
                result[:, k, :3], nominal[:, k, :3] + delta, atol=0.001
            )
        np.testing.assert_array_equal(self.scene.data.qpos, self.start)

    def test_unreachable_wrist_is_rejected(self):
        target = self.pose[None]
        _, info = project_repair(self.scene, target, target, [[1.5, 0, 0]], "right")
        self.assertFalse(info["ok"])
        with self.assertRaises(ValueError):
            project_repair(self.scene, target, target, [[0, 0, np.nan]], "right")

    def test_projection_and_independent_certificate(self):
        raw = np.tile(self.pose, (40, 1, 1))
        # The VLA only predicts torso rotation. The decoded position is a placeholder.
        raw[:, 1, :3] = raw[:, 0, :3]
        raw[:, 3, 1] += np.linspace(0, -0.04, len(raw))
        projected, witness, info = project_reference(self.scene, raw)
        self.assertTrue(info["ok"])
        self.assertLess(info["max_projection_m"], 0.001)
        ik = WholeBodyIK(self.scene.model)
        cert = verify_fk_packets(ik, projected[None], witness[None])
        self.assertTrue(cert["passed"], cert)
        self.assertFalse(replay_fk_certificate(self.scene, witness, raw)["ok"])
        projected[..., 3:] *= -1
        self.assertTrue(replay_fk_certificate(self.scene, witness, projected)["ok"])
        projected[-1, 3, 1] += 0.0005
        self.assertFalse(replay_fk_certificate(self.scene, witness, projected)["ok"])
        projected[-1, 3, 1] = np.nan
        self.assertFalse(replay_fk_certificate(self.scene, witness, projected)["ok"])
        np.testing.assert_array_equal(self.scene.data.qpos, self.start)

    def test_locked_prefix_witness_limits_motion_at_replan(self):
        first, q, _ = project_reference(self.scene, self.pose[None])
        seed = self.start.copy()
        seed[:7], seed[self.scene.q_indices] = q[-1, :7], q[-1, 7:]
        target = self.pose[None].copy()
        target[:, 3, 2] += 0.24
        second, q2, _ = project_reference(self.scene, target, start_qpos=seed)
        ik = WholeBodyIK(self.scene.model)
        cert = verify_fk_packets(ik, np.stack([first, second]), np.stack([q, q2]))
        self.assertTrue(cert["passed"], cert)
        self.assertGreater(cert["max_emitted_speed_ratio"], 0)

    def test_straight_limb_singularity_does_not_flip_the_next_reach(self):
        scene = self.scene
        data = mj.MjData(scene.model)
        data.qpos[:] = self.start
        poses = []
        for reach in np.sin(np.linspace(0, np.pi, 65)) ** 2:
            data.joint("right_knee_joint").qpos[0] = 0.5 * (1.0 - reach)
            data.joint("right_elbow_joint").qpos[0] = 0.6 + 0.80 * reach
            mj.mj_kinematics(scene.model, data)
            p = np.c_[data.xpos[scene.body_ids], data.xquat[scene.body_ids]]
            # Simulate a small learned overshoot near full extension.
            p[3, 2] -= 0.003 * reach
            p[5, 2] -= 0.002 * reach
            poses.append(p)
        p, q, cert = project_reference(scene, poses)
        self.assertTrue(cert["ok"])
        self.assertLess(cert["max_projection_m"], 0.010)
        self.assertTrue(
            verify_fk_packets(WholeBodyIK(scene.model), p[None], q[None])["passed"]
        )
        knee = 7 + scene.robot.joint_names.index("right_knee_joint")
        elbow = 7 + scene.robot.joint_names.index("right_elbow_joint")
        self.assertGreater(q[:, knee].min(), 0)
        self.assertLess(q[:, elbow].max(), np.pi / 2)
