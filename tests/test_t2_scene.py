"""HuScale T2 object geometry, DEX-3 channel ordering and physics replay."""

import unittest

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.scene import HAND_CLOSED
from partymimic.evokeypoint.t2.render import ORANGE, _overlay_reference
from partymimic.evokeypoint.t2.scene import (
    ASSET_DIR,
    BOX_BOTTOM,
    HUSCALE_DIR,
    T2Scene,
    default_anchors,
)

HAS_ASSETS = (HUSCALE_DIR / "tasks/task2/scene_room.xml").is_file() and (
    ASSET_DIR / "resources/robots/g1_sonic/g1_29dof_with_hand.xml"
).is_file()


@unittest.skipUnless(HAS_ASSETS, "requires the HuScale T2 release and HUMANO G1")
class T2SceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = T2Scene()

    def setUp(self):
        self.scene.set_layout(default_anchors())
        self.root = [-2.8, -3, 0.79, 1, 0, 0, 0]
        self.scene.reset(self.root, self.scene.default_q, [0, 0])

    def test_released_objects_and_box_frame(self):
        s = self.scene
        m = s.model
        anchors = s.anchors()
        self.assertEqual(
            set(anchors), {"source_table", "target_table", "bottle", "box"}
        )
        self.assertAlmostEqual(anchors["source_table"][2], 0.375)
        self.assertAlmostEqual(anchors["target_table"][2], 0.375)
        np.testing.assert_allclose(anchors["box"][:3], [-0.7075167, -4.20810495, 0.756])
        np.testing.assert_allclose(s.data.geom(BOX_BOTTOM).xpos, anchors["box"][:3])
        np.testing.assert_allclose(
            s.box_bounds, [[-0.195, -0.27, 0.005], [0.195, 0.27, 0.106]]
        )
        np.testing.assert_allclose(m.geom(BOX_BOTTOM).size, [0.21, 0.285, 0.006])
        self.assertEqual(m.body("box").geomnum.item(), 5)
        self.assertEqual(m.joint("bottle_free").type.item(), mj.mjtJoint.mjJNT_FREE)
        self.assertAlmostEqual(m.body("bottle").mass.item(), 0.35)
        self.assertEqual(m.neq, 0)
        self.assertEqual(m.npair, 21)
        for section in ("lower", "mid", "upper"):
            geom = m.geom(f"scene_pantene_bottle_col_{section}")
            self.assertEqual(geom.type.item(), mj.mjtGeom.mjGEOM_CYLINDER)
            self.assertGreater(geom.contype.item(), 0)

    def test_layout_reset_and_physical_support(self):
        s = self.scene
        layout = s.anchors()
        for pose in layout.values():
            pose[:2] += [0.08, 0.04]
        layout["bottle"][2] += 0.03
        s.set_layout(layout)
        s.reset(self.root, s.default_q, [0, 0])
        for name, pose in layout.items():
            np.testing.assert_allclose(s.anchors()[name], pose)
        for _ in range(20):
            s.step(np.zeros(29), [0, 0])
        bottle = s.anchors()["bottle"]
        np.testing.assert_allclose(bottle[:2], layout["bottle"][:2], atol=1e-3)
        self.assertAlmostEqual(bottle[2], 0.875, delta=1e-3)
        layout["box"][3:] = 0
        with self.assertRaisesRegex(ValueError, "box"):
            s.set_layout(layout)

    def test_sonic_sim_hand_and_l9_control_order(self):
        s = self.scene
        m = s.model
        self.assertEqual((m.nq, m.nu), (57, 43))
        self.assertAlmostEqual(m.vis.map.znear * m.stat.extent, 0.05)
        self.assertEqual(s.keypoints().shape, (6, 7))
        np.testing.assert_allclose(
            m.body("right_hand_index_0_link").pos, [0.1192, -0.0046, 0.0285]
        )
        # Sim2Sim's MJCF lists the right middle finger first, the command lists index first.
        self.assertLess(s.hand_q[1, 5], s.hand_q[1, 3])
        self.assertEqual(s.hand_act[1, 3], m.actuator("right_hand_index_0_joint").id)
        self.assertEqual(
            s.hand_q[1, 5], m.joint("right_hand_middle_0_joint").qposadr.item()
        )
        self.assertEqual(
            s.geom_part[m.geom("right_dex3_palm_collision").id], (3, "right")
        )
        for invalid in (np.nan, -0.01, 1.01):
            with self.assertRaises(ValueError):
                s.step(np.zeros(29), [0, invalid])

    def test_world_reference_overlay_adds_only_robot_and_preserves_state(self):
        s = self.scene
        visual = mj.MjvScene(s.model, maxgeom=512)
        mj.mjv_addGeoms(
            s.model,
            s.data,
            mj.MjvOption(),
            mj.MjvPerturb(),
            mj.mjtCatBit.mjCAT_ALL,
            visual,
        )
        n = visual.ngeom
        ids = [
            g.objid
            for g in visual.geoms[:n]
            if g.objtype == mj.mjtObj.mjOBJ_GEOM and s.geom_part[g.objid][0] >= 0
        ]
        self.assertTrue(0 < len(ids) < n)
        initial = s.snapshot()
        reference = mj.MjData(s.model)
        witness = np.r_[self.root, s.default_q]
        witness[0] += 0.2
        _overlay_reference(s, visual, reference, witness, [0, 0.88])
        self.assertEqual(visual.ngeom, n + len(ids))
        np.testing.assert_array_equal(s.snapshot(), initial)
        np.testing.assert_allclose(reference.qpos[s.hand_q], s._fingers([0, 0.88]))
        self.assertTrue(0 < ORANGE[3] < 1)
        for i, idx in enumerate(ids, n):
            ghost = visual.geoms[i]
            np.testing.assert_array_equal(ghost.rgba, ORANGE)
            np.testing.assert_allclose(ghost.pos, reference.geom_xpos[idx], atol=1e-6)
        np.testing.assert_allclose(
            visual.geoms[n].pos - s.data.geom_xpos[ids[0]], [0.2, 0, 0], atol=1e-6
        )

    def test_snapshot_and_substep_replay(self):
        s = self.scene
        initial = s.snapshot()
        clock = []
        targets = s.step(
            np.zeros(29),
            [0.25, 0.75],
            substep_observer=lambda scene, k: clock.append((k, scene.data.time)),
        )
        np.testing.assert_allclose(clock, [[i, (i + 1) / 200] for i in range(4)])
        self.assertAlmostEqual(s.data.time, 1 / 50)
        np.testing.assert_allclose(targets[s.hand_act], HAND_CLOSED * [[0.25], [0.75]])
        final = s.snapshot()
        s.restore(initial)
        s.step_ctrl(targets)
        np.testing.assert_allclose(s.snapshot(), final, atol=1e-12)
