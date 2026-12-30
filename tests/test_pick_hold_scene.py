"""Single-object G1 scene. All checks run without a tracker checkpoint or renderer."""

import unittest
from importlib.util import find_spec
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.pick_hold.scene import ASSETS, SingleScene
from partymimic.evokeypoint.scene import BODY_NAMES, HAND_CLOSED

DATA = Path(__file__).resolve().parents[1] / "data"
ASSET_ROOTS = (
    DATA / "humano_l9/resources/robots/g1_sonic/g1_29dof_with_hand.xml",
    DATA / "humano_l9/resources/objects/rigid/apple/apple_001",
    DATA / "humano_a3/resources/objects/rigid/Carton_Toy_3C923930_Milk",
    DATA / "huscale/release-08b3c35/tasks/task2/scene_room.xml",
    DATA / "huscale/release-08b3c35/scene/scene/task10/g1/assets/task_assets",
)


class SceneArgumentsTest(unittest.TestCase):
    def test_invalid_asset_or_pose(self):
        for args in [
            ("basket", 0.6, [0, 0]),
            ("apple", 0.0, [0, 0]),
            ("milk", 0.6, [0, 0, 1]),
            ("can", 0.6, [0, np.nan]),
            ("bottle", 0.6, [0, 0], np.inf),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                SingleScene(*args)


@unittest.skipUnless(
    all(p.exists() for p in ASSET_ROOTS), "requires local HUMANO and HuScale assets"
)
class SingleSceneTest(unittest.TestCase):
    def test_one_free_target_settles_on_l9_table(self):
        offsets = {"apple": 0.0316, "bottle": 0.1250, "can": 0.06177, "milk": 0.00105}
        masses = {"apple": 0.1, "bottle": 0.35, "can": 0.125, "milk": 0.1}
        self.assertEqual(set(ASSETS), set(offsets))
        xy = np.array([-0.46, -0.11])
        for name in ASSETS:
            with self.subTest(asset=name):
                scene = SingleScene(name, 0.6, xy)
                m = scene.model
                np.testing.assert_allclose(m.body("table").pos, [0, 0, 0.55])
                np.testing.assert_allclose(
                    m.geom("table_geom").size, [0.625, 0.395, 0.05], atol=2e-6
                )
                self.assertEqual(m.geom("ground").pos[2], 0.0)
                self.assertEqual(
                    m.geom("table_geom").matid.item(), m.material("workcell_table").id
                )
                self.assertEqual(
                    m.geom("ground").matid.item(), m.material("workcell_floor").id
                )
                self.assertEqual(m.camera("ego").bodyid.item(), m.body("torso_link").id)
                self.assertEqual(m.nq, 7 + 29 + 14 + 7)
                self.assertEqual(int((m.jnt_type == mj.mjtJoint.mjJNT_FREE).sum()), 2)
                self.assertEqual(set(scene.anchors()), {name, "table"})
                self.assertAlmostEqual(m.body(name).mass.item(), masses[name])
                np.testing.assert_allclose(scene.anchors()[name][:2], xy)
                start_z = scene.anchors()[name][2]
                # The default untracked robot is deliberately parked clear of the workcell.
                heights = []
                for _ in range(100):
                    scene.step(np.zeros(29), [0, 0])
                    heights.append(scene.data.xpos[scene.object_id, 2])
                pose = scene.anchors()[name]
                self.assertLess(pose[2], start_z)
                self.assertAlmostEqual(pose[2] - 0.6, offsets[name], delta=0.001)
                self.assertLess(np.ptp(heights[-25:]), 0.0005)
                self.assertLess(np.linalg.norm(pose[:2] - xy), 0.004)
                self.assertGreater(scene.data.body(name).xmat[8], 0.99)
                contacts = scene.data.contact.geom
                pair = {m.body("table").id, scene.object_id}
                self.assertTrue(any(set(m.geom_bodyid[g]) == pair for g in contacts))

    def test_reset_and_four_substep_replay(self):
        scene = SingleScene("can", 0.72, [-0.4, 0.1], yaw=0.63)
        rot = Rotation.from_quat(scene.anchors()["can"][3:], scalar_first=True)
        self.assertAlmostEqual(rot.as_euler("xyz")[2], 0.63)
        self.assertAlmostEqual(scene.model.body("table").pos[2], 0.67)
        root = np.array([-1.1, 0.1, 0.78, 1, 0, 0, 0])
        joints = scene.default_q.copy()
        joints[0] += 0.02
        hands = [0.25, 0.5]
        scene.reset(root, joints, hands, np.full(6, 0.01), np.full(29, 0.02))
        self.assertEqual(
            [scene.model.body(i).name for i in scene.body_ids], list(BODY_NAMES)
        )
        np.testing.assert_allclose(scene.keypoints()[0], root)
        np.testing.assert_allclose(scene.data.qpos[scene.q_indices], joints)
        np.testing.assert_allclose(scene.data.qvel[scene.v_indices], 0.02)
        np.testing.assert_allclose(
            scene.data.qvel[scene.root_vadr : scene.root_vadr + 6], 0.01
        )
        np.testing.assert_allclose(
            scene.data.qpos[scene.hand_q], HAND_CLOSED * np.array(hands)[:, None]
        )
        initial = scene.snapshot()
        calls = []
        action = np.linspace(-0.05, 0.05, 29)
        targets = scene.step(
            action, hands, substep_observer=lambda s, i: calls.append((s, i))
        )
        self.assertEqual(calls, [(scene, i) for i in range(4)])
        self.assertAlmostEqual(scene.data.time, 0.02)
        np.testing.assert_allclose(
            targets[scene.act_indices], scene.default_q + scene.scale * action
        )
        saved = scene.data.qpos.copy()
        scene.restore(initial)
        scene.step(action, hands)
        np.testing.assert_array_equal(scene.data.qpos, saved)
        scene.reset(root, joints, [0, 0])
        np.testing.assert_allclose(scene.anchors()["can"], scene.initial_anchors["can"])
        np.testing.assert_allclose(scene.data.qvel, 0)

    @unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
    def test_sparse5_fk_certificate(self):
        from partymimic.evokeypoint.ik import verify_fk_packets
        from partymimic.evokeypoint.stabilize import WalkingIK

        scene = SingleScene("apple", 0.6, [-0.44, -0.08])
        nominal = np.repeat(scene.keypoints()[None], 11, axis=0)
        solver = WalkingIK(scene.model)
        projected, witness = solver.solve(
            nominal, np.ones((11, 2), dtype=bool), scene.data.qpos.copy()
        )
        audit = verify_fk_packets(solver, projected[None], witness[None])
        self.assertTrue(audit["passed"])
        self.assertEqual(witness.shape, (11, 36))
        self.assertEqual(projected.shape, (11, 6, 7))


if __name__ == "__main__":
    unittest.main()
