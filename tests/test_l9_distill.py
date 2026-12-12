import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.l9.distill import (
    fit_teacher_wrist_offsets,
    project_wrist_offsets,
)
from partymimic.evokeypoint.l9.replay import sliding_indices


class WristProjectionTest(unittest.TestCase):
    def test_pure_rotation_is_bounded_and_does_not_change_the_other_arm(self):
        model = mj.MjModel.from_xml_string("""
<mujoco><compiler angle="radian"/><worldbody>
<body name="root"><freejoint/><geom size=".1"/>
  <body name="head"/><body name="l_ankle"/><body name="r_ankle"/>
  <body name="l_hand"><joint name="left_wrist_pitch" range="-.8 .8"/><geom size=".02"/></body>
  <body name="r_hand"><joint name="right_wrist_pitch" range="-.8 .8"/><geom size=".02"/></body>
</body></worldbody></mujoco>""")
        scene = SimpleNamespace(
            model=model, root_qadr=0, q_indices=np.array([7, 8]),
            body_ids=np.array([model.body(k).id for k in ("root", "head", "l_hand", "r_hand", "l_ankle", "r_ankle")]),
            robot=SimpleNamespace(joint_names=("left_wrist_pitch", "right_wrist_pitch")),
        )
        witness = np.tile(model.qpos0, (4, 1))
        poses = np.zeros((4, 6, 7))
        poses[..., 3] = 1.0
        offsets = np.zeros((4, 2, 3))
        rotvec = np.zeros_like(offsets)
        rotvec[1:3, 1, 2] = [0.2, -1.2]
        projected, q = project_wrist_offsets(scene, poses, witness, offsets, rotvec_offsets=rotvec)
        np.testing.assert_array_equal(q[:, :-1], witness[:, :-1])
        np.testing.assert_array_equal(projected[:, [0, 1, 2, 4, 5]], poses[:, [0, 1, 2, 4, 5]])
        np.testing.assert_array_equal(projected[[0, 3]], poses[[0, 3]])
        self.assertAlmostEqual(q[1, -1], 0.2, delta=0.005)
        self.assertAlmostEqual(q[2, -1], -0.58)
        np.testing.assert_allclose(projected[:, 3, -1], np.sin(q[:, -1] / 2))
        with self.assertRaises(ValueError):
            project_wrist_offsets(scene, poses, witness, offsets, rotvec_offsets=rotvec[:-1])
        rotvec[2, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            project_wrist_offsets(scene, poses, witness, offsets, rotvec_offsets=rotvec)

    def test_fit_removes_navigation_and_excludes_duplicate_previews(self):
        length = 42
        cmd = np.zeros((length, 6, 7))
        cmd[:, :, 3] = 1
        # The current frame already contains a wrist correction. The fit is
        # only the extra residual in other packets, not that correction again.
        cmd[:, 2, 2] = 0.13
        ideal_indices = sliding_indices(length)
        indices = ideal_indices.copy()
        indices[:5] = np.minimum(indices[:5], 6)
        indices[12:16] = np.minimum(indices[12:16], 16)
        teacher = cmd[indices]
        teacher[:, 1:, :, :2] += np.arange(1, 11)[None, :, None, None] * 0.09
        teacher[:, 1:, 2, 2] += 0.02
        stage = np.zeros((length, 2), dtype=int)
        stage[9:32, 0] = 1
        fitted = fit_teacher_wrist_offsets(cmd, teacher, indices, stage)
        teacher[:, :, 2, 2][indices != ideal_indices] += 0.18
        np.testing.assert_array_equal(
            fit_teacher_wrist_offsets(cmd, teacher, indices, stage), fitted
        )
        np.testing.assert_allclose(fitted[:, :, :2], 0, atol=1e-13)
        np.testing.assert_array_equal(fitted[:10], 0)
        np.testing.assert_array_equal(fitted[31:], 0)
        np.testing.assert_array_equal(fitted[:, 1], 0)
        self.assertGreater(fitted[20, 0, 2], 0.004)
        self.assertLess(fitted[20, 0, 2], 0.02)

    def test_projection_changes_only_requested_arm_and_keeps_exact_fk(self):
        model = mj.MjModel.from_xml_string("""
<mujoco><worldbody><body name="root" pos="0 0 1"><freejoint/>
<geom size=".1"/><body name="head" pos="0 0 .4"/>
<body name="left_ankle" pos="0 -.1 -1"/><body name="right_ankle" pos="0 .1 -1"/>
<body name="left_wrist" pos=".2 -.3 .2"><joint name="left_elbow_joint" type="slide" axis="0 0 1" range="-.2 .2"/><geom size=".03"/></body>
<body name="right_wrist" pos=".2 .3 .2"><joint name="right_elbow_joint" type="slide" axis="0 0 1" range="-.2 .2"/><geom size=".03"/></body>
</body></worldbody></mujoco>""")
        bodies = [
            "root",
            "head",
            "left_wrist",
            "right_wrist",
            "left_ankle",
            "right_ankle",
        ]
        arm_names = ("left_elbow_joint", "right_elbow_joint")
        scene = SimpleNamespace(
            model=model,
            root_qadr=0,
            q_indices=np.array([7, 8]),
            body_ids=np.array([model.body(name).id for name in bodies]),
            robot=SimpleNamespace(joint_names=arm_names),
        )
        data = mj.MjData(model)
        mj.mj_kinematics(model, data)
        poses = np.tile(
            np.c_[data.xpos[scene.body_ids], data.xquat[scene.body_ids]], (4, 1, 1)
        )
        q = np.tile(data.qpos, (4, 1))
        offsets = np.zeros((4, 2, 3))
        offsets[1, 0, 2] = 0.012
        offsets[2, 1, 2] = -0.018
        projected, witness = project_wrist_offsets(scene, poses, q, offsets)
        np.testing.assert_array_equal(projected[[0, 3]], poses[[0, 3]])
        np.testing.assert_array_equal(
            projected[:, [0, 1, 4, 5]], poses[:, [0, 1, 4, 5]]
        )
        np.testing.assert_array_equal(witness[:, :7], q[:, :7])
        np.testing.assert_allclose(
            projected[:, 2:4, :3] - poses[:, 2:4, :3], offsets, atol=0.0003
        )
        for i, config in enumerate(witness):
            data.qpos[:] = config
            mj.mj_kinematics(model, data)
            fk = np.c_[data.xpos[scene.body_ids], data.xquat[scene.body_ids]]
            np.testing.assert_array_equal(projected[i], fk)
