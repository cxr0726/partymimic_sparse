"""Reduced recovery IK on the G1 skeleton, without a policy or dataset."""

import json
import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.l9.recovery_utils.ik import (
    project_repair,
    project_upper_queue,
    replay_fk_certificate,
)
from partymimic.evokeypoint.l9.recovery_utils.stream import LOOKAHEAD, Queue
from partymimic.evokeypoint.scene import BODY_NAMES
from partymimic.robot import get_robot


def _fixture(table=None):
    robot = get_robot("g1mj")
    spec = mj.MjSpec.from_file(robot.mjcf_path)
    if table is not None:
        spec.worldbody.add_geom(
            name="table_guard",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.02] * 3,
            pos=table,
        )
    model = spec.compile()
    data = mj.MjData(model)
    joints = [model.joint(n).id for n in robot.joint_names]
    ids = np.array([model.body(name).id for name in BODY_NAMES])
    q = model.jnt_qposadr[joints]
    data.qpos[q] = robot.default_joint_pos_list()
    mj.mj_forward(model, data)
    return SimpleNamespace(
        model=model, data=data, robot=robot, body_ids=ids, root_qadr=0, q_indices=q
    )


def _sample(scene):
    data = mj.MjData(scene.model)
    poses, q = [], []
    for t in range(80):
        # Both the base and nominal support articulation move. Freezing either
        # at the last consumed row would silently break the next packet.
        data.qpos[:] = scene.data.qpos
        data.qpos[0] += 0.001 * t
        data.joint("right_knee_joint").qpos[0] += 0.12 * np.sin(0.04 * t)
        mj.mj_kinematics(scene.model, data)
        poses.append(np.c_[data.xpos[scene.body_ids], data.xquat[scene.body_ids]])
        q.append(np.r_[data.qpos[:7], data.qpos[scene.q_indices]])
    return np.stack(poses), np.stack(q)


class UpperRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = _fixture()
        cls.measured, cls.q = _sample(cls.scene)

    def test_workspace_repair_and_frozen_fk_are_separate(self):
        scene = self.scene
        start = scene.data.qpos.copy()
        cmd = self.measured.copy()
        cmd[..., :2] += [2.0, -1.5]
        lock = self.q[:LOOKAHEAD].copy()
        lock[:, :2] += [2.0, -1.5]
        delta = np.zeros((len(cmd), 3))
        delta[10:62, 0] = 0.10 * np.sin(np.linspace(0, np.pi, 52)) ** 2
        fitted, audit = project_repair(
            scene, cmd, self.measured, delta, "right", upper_only=True
        )
        self.assertTrue(audit["ok"], audit)
        np.testing.assert_array_equal(fitted[:10], cmd[:10])
        np.testing.assert_array_equal(fitted[62:], cmd[62:])
        np.testing.assert_array_equal(
            fitted[:, [0, 1, 2, 4, 5]], cmd[:, [0, 1, 2, 4, 5]]
        )
        hands = np.zeros((len(cmd), 2))
        hands[36:, 1] = 1.0
        ticks, stop = 52, 52 + LOOKAHEAD
        fitted[stop:, 3, 0] += 2.0  # Tentative hints must not enter the solve.
        queue = Queue(fitted, hands)
        queue.seal()
        out, q, info = project_upper_queue(scene, queue, lock, ticks, start_qpos=start)
        self.assertTrue(info["ok"], info)
        json.dumps(info, allow_nan=False)
        self.assertEqual(q.shape, (stop, 36))
        self.assertTrue(replay_fk_certificate(scene, q, out.pose[:stop])["ok"])
        self.assertLessEqual(info["fk"]["max_in_window_speed_ratio"], 1.002)
        np.testing.assert_array_equal(out.pose[:LOOKAHEAD], cmd[:LOOKAHEAD])
        np.testing.assert_array_equal(out.pose[stop:], fitted[stop:])
        np.testing.assert_array_equal(out.hands, hands)
        np.testing.assert_array_equal(q[:LOOKAHEAD], lock)
        np.testing.assert_allclose(out.pose[:stop, 0], cmd[:stop, 0], atol=1e-10)
        np.testing.assert_allclose(out.pose[:stop, 4:], cmd[:stop, 4:], atol=1e-6)
        self.assertGreater(info["max_torso_rotation_rad"], 0.01)
        self.assertLess(info["max_passive_wrist_error_m"], 0.001)
        np.testing.assert_array_equal(scene.data.qpos, start)

    def test_unreachable_target_cannot_pull_root_or_legs(self):
        scene = self.scene
        cmd = self.measured[:24]
        lock = self.q[:LOOKAHEAD]
        hands = np.zeros((len(cmd), 2))
        _, baseline, info = project_upper_queue(scene, Queue(cmd, hands), lock, 14)
        self.assertTrue(info["ok"], info)
        bad = cmd.copy()
        bad[LOOKAHEAD:, 3, 0] += 1
        _, w, audit = project_upper_queue(scene, Queue(bad, hands), lock, 14)
        self.assertFalse(audit["ok"])
        self.assertIn("max_wrist_error_m", audit["violations"])
        self.assertTrue(audit["fk"]["passed"])  # Feasible robot, missed target.
        np.testing.assert_array_equal(w[:, :7], baseline[:, :7])
        # MuJoCo expresses joint Jacobians about the subtree CoM, so even
        # independent limbs can differ by floating-point rounding.
        np.testing.assert_allclose(w[:, 7:19], baseline[:, 7:19], rtol=0, atol=1e-12)
        bad = cmd.copy()
        bad[LOOKAHEAD:, 4, 2] -= 0.40
        _, _, audit = project_upper_queue(scene, Queue(bad, hands), lock, 14)
        self.assertIn("max_support_error_m", audit["violations"])

    def test_guard_collision_is_checked_only_in_the_physical_frame(self):
        scene = _fixture(table=self.scene.data.geom("right_wrist_collision").xpos)
        cmd = self.measured[:20]
        _, info = project_repair(
            scene, cmd, cmd, np.zeros((len(cmd), 3)), "right", upper_only=True
        )
        self.assertFalse(info["ok"])
        self.assertIn("guard_collision", info["violations"])
        self.assertIn("table_guard", info["guard_pair"])
        self.assertEqual(info["guard_space"], "measured")
        # An arbitrary XY gauge may coincidentally put the command over a table.
        _, _, info = project_upper_queue(
            scene, Queue(cmd, np.zeros((len(cmd), 2))), self.q[:LOOKAHEAD], 10
        )
        self.assertTrue(info["ok"], info)
        self.assertEqual(info["guard_space"], "self_only")

    def test_locked_witness_is_required_and_audited(self):
        lock = self.q[:LOOKAHEAD].copy()
        queue = Queue(self.measured[:20], np.zeros((20, 2)))
        for bad_lock, ticks in ((None, 10), (lock[:-1], 10), (lock, 11)):
            with self.assertRaises(ValueError):
                project_upper_queue(self.scene, queue, bad_lock, ticks)
        lock[0, -1] += 1.0
        _, q, info = project_upper_queue(self.scene, queue, lock, 10)
        self.assertFalse(info["ok"])
        self.assertGreater(info["fk"]["max_in_window_speed_ratio"], 1.0)
        self.assertIn("fk_joint_or_speed", info["violations"])
        np.testing.assert_array_equal(q[:LOOKAHEAD], lock)
