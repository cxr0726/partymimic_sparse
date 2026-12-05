import unittest
from importlib.util import find_spec

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from partymimic.motion import MotionLib
from partymimic.rotations import quat_to_mat


@unittest.skipUnless(
    find_spec("osqp") and find_spec("onnxruntime"), "requires the humano-a3 extra"
)
class A3CollectorTest(unittest.TestCase):
    def test_fk_certifies_the_transmitted_wrist_and_the_emitted_joint_speed(self):
        import mujoco as mj

        from partymimic.evokeypoint.ik import WholeBodyIK, verify_fk_packets
        from partymimic.robot import get_robot

        # The G1 bundled with mjlab needs no HUMANO files or checkpoint.
        model = mj.MjModel.from_xml_path(get_robot("g1mj").mjcf_path)
        ik = WholeBodyIK(model)
        data = mj.MjData(model)
        root = np.r_[
            [0.4, -0.2, 0.75], Rotation.from_euler("z", 0.4).as_quat(scalar_first=True)
        ]
        states = np.tile(np.r_[root, ik.limits.mean(axis=1)], (2, 11, 1))
        states[..., 7] += 0.01 * (np.arange(2)[:, None] + np.arange(11))

        def calculate_poses():
            windows = np.empty((*states.shape[:2], 6, 7))
            for tick, packet in enumerate(states):
                for lookahead, q in enumerate(packet):
                    data.qpos[ik.root_q : ik.root_q + 7] = q[:7]
                    data.qpos[ik.qidx] = q[7:]
                    mj.mj_forward(model, data)
                    windows[tick, lookahead] = np.c_[
                        data.xpos[ik.bodies], data.xquat[ik.bodies]
                    ]
            return windows

        windows = calculate_poses()
        self.assertTrue(verify_fk_packets(ik, windows, states)["passed"])
        windows[0, 7, 3, 0] += 0.02
        bad_wrist = verify_fk_packets(ik, windows, states)
        self.assertFalse(bad_wrist["passed"])
        self.assertAlmostEqual(bad_wrist["max_position_m"], 0.02)

        # Every pose in the new packet has an exact FK witness and legal joints.
        # A jump between consecutive emitted packets still invalidates the batch.
        states[1, :, 7] += 1.5 * ik.max_step[0]
        jump = verify_fk_packets(ik, calculate_poses(), states)
        self.assertFalse(jump["passed"])
        self.assertLess(jump["max_in_window_speed_ratio"], 1.0)
        self.assertGreater(jump["max_emitted_speed_ratio"], 1.0)
        self.assertEqual(jump["max_joint_limit_excess_rad"], 0.0)

    def test_failed_release_forks_restore_original_scene_and_controller_endpoint(self):
        from partymimic.evokeypoint.release import verified_release

        class Scene:
            def __init__(self):
                self.state = np.zeros(2)

            def snapshot(self):
                return self.state.copy()

            def restore(self, state):
                self.state[:] = state

            def step(self, action, hand):
                self.state += [1, action + hand[1]]

        class Controller:
            def reset(self):
                self.history = 0

            def snapshot(self):
                return self.history

            def restore(self, history):
                self.history = history

            def act(self, window):
                self.history += window
                return self.history

        grasp, recorded, n = 3, 18, 25
        scene, controller = Scene(), Controller()
        controller.reset()
        initial = scene.snapshot()
        poses = np.zeros((n + 1, 6, 7))
        poses[..., 3] = 1
        hand = np.zeros((n, 2))
        hand[grasp:recorded, 1] = 1

        def observe(scene):
            f = int(scene.state[0])
            held = grasp <= f < recorded
            return {
                "actual": poses[f],
                "milk": np.array([0.0, 0.0, 0.6 + 0.1 * held]),
                "task_contact": np.array([0.0, float(held), 0.0]),
                "state": scene.snapshot(),
            }

        rows, actions = [], []
        windows = np.arange(1, n + 1)
        for f, window in enumerate(windows):
            rows.append(observe(scene))
            actions.append(controller.act(window))
            scene.step(actions[-1], hand[f])
        rows.append(observe(scene))
        scene_end, history_end = scene.snapshot(), controller.snapshot()

        def reject_drop(trial, target, grasp, release, bin_xy):
            # Each fork must start at the original held state, even after an earlier failed drop.
            np.testing.assert_array_equal(
                trial[release]["state"], rows[release]["state"]
            )
            self.assertLess(
                trial[release + 1]["state"][1], rows[release + 1]["state"][1]
            )
            return {"passed": False, "checks": {"release_in_bin": False}}, None

        branch, attempts = verified_release(
            scene,
            controller,
            initial,
            rows,
            actions,
            windows,
            hand,
            grasp,
            recorded,
            poses,
            np.zeros(2),
            observe,
            reject_drop,
            0.012,
        )
        self.assertIsNone(branch)
        self.assertGreaterEqual(len(attempts), 2)
        self.assertTrue(all(p["failed_checks"] == ["release_in_bin"] for p in attempts))
        np.testing.assert_array_equal(scene.snapshot(), scene_end)
        self.assertEqual(controller.snapshot(), history_end)

    def test_synthesized_labels_agree_with_training_goal(self):
        from partymimic.evokeypoint.ik import encode_windows

        rng = np.random.default_rng(7)
        poses = rng.normal(size=(42, 6, 7)).astype(np.float32)
        q = poses[..., 3:]
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        # Exercise the real MotionLib.goal method on named world poses without creating a simulator.
        motion = object.__new__(MotionLib)
        motion.interface = "sparse5"
        motion.kp_p = torch.from_numpy(poses[..., :3])
        motion.kp_R = quat_to_mat(torch.from_numpy(q))
        motion.root_p, motion.root_R = motion.kp_p[:, 0], motion.kp_R[:, 0]
        motion.clip_end = torch.tensor([len(poses) - 1])
        motion.clip_id = torch.zeros(len(poses), dtype=torch.long)
        frames = torch.tensor([0, 12, 40, 41])
        future = motion.future_frames(frames, 10)
        windows = torch.cat((frames[:, None], future), dim=1)
        np.testing.assert_allclose(
            encode_windows(poses[windows]),
            motion.goal(frames, 10).reshape(-1, 10, 51),
            atol=2e-6,
        )

    def test_early_drop_cannot_pass_even_if_carton_lands_in_bin(self):
        from partymimic.evokeypoint.collector import CONTACT_KEYS, measure

        close, release, n = 5, 25, 40
        poses = np.zeros((n, 6, 7))
        poses[:, :, 2] = 0.8
        poses[:, :, 3] = 1.0
        rows = []
        for t in range(n):
            contact = np.zeros(len(CONTACT_KEYS))
            contact[1] = 2.0 if close + 1 <= t <= release else 0.0
            contact[3] = 1.0 if t > release else 0.0
            milk = np.array(
                [0.0, 0.0, 0.70 if close < t <= release else 0.65, 1.0, 0.0, 0.0, 0.0]
            )
            rows.append(
                {
                    "actual": poses[t],
                    "milk": milk,
                    "task_contact": contact,
                    "qpos": milk,
                    "qvel": np.zeros(6),
                    "in_bin": t > release,
                }
            )
        self.assertTrue(measure(rows, poses, close, release, np.zeros(2))[0]["passed"])
        for row in rows[release - 6 :]:
            row["task_contact"][1] = 0.0
        checks = measure(rows, poses, close, release, np.zeros(2))[0]["checks"]
        self.assertTrue(checks["right_hand_lift"] and checks["release_in_bin"])
        self.assertFalse(checks["carry_to_release"])

        rows[close]["milk"][3:] = Rotation.from_euler("x", 0.6).as_quat(
            scalar_first=True
        )
        self.assertFalse(
            measure(rows, poses, close, release, np.zeros(2))[0]["checks"][
                "undisturbed_before_close"
            ]
        )
