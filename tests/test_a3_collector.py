import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from partymimic.motion import MotionLib
from partymimic.rotations import quat_to_mat


@unittest.skipUnless(
    find_spec("osqp") and find_spec("onnxruntime"), "requires the humano-a3 extra"
)
class A3CollectorTest(unittest.TestCase):
    def test_walking_retry_requires_contact_and_excess_carton_travel(self):
        from partymimic.evokeypoint.collector import walking_carton_disturbance

        def row(x, force):
            return {"milk": np.array([x, 0, 0]), "task_contact": [0, force]}

        self.assertIsNone(walking_carton_disturbance([row(0, 0), row(0.04, 0)]))
        self.assertIsNone(walking_carton_disturbance([row(0, 0), row(0.005, 5)]))
        result = walking_carton_disturbance([row(0, 0), row(0.01, 5), row(0.03, 0)])
        self.assertEqual(result["first_contact_frame"], 1)
        self.assertEqual(result["first_excess_frame"], 2)
        self.assertAlmostEqual(result["max_carton_travel_m"], 0.03)

    def test_reach_torque_distinguishes_joint_positions_and_actuator_effort(self):
        from partymimic.evokeypoint.joint_load import PICK_JOINTS, PickJointLoad

        def joint(name):
            i = PICK_JOINTS.index(name.removesuffix("_joint"))
            return SimpleNamespace(qposadr=np.array([i + 7]), dofadr=np.array([i + 6]))

        audit = PickJointLoad(
            SimpleNamespace(joint=joint, opt=SimpleNamespace(timestep=0.005))
        )
        data = SimpleNamespace(qpos=np.zeros(13), qfrc_actuator=np.zeros(12))
        data.qpos[7], data.qfrc_actuator[6] = np.deg2rad(8), -5
        audit.observe(data)
        data.qpos[7], data.qfrc_actuator[6] = np.deg2rad(4), 1
        audit.observe(data)
        result = audit.report(10, 11)["joints"]["waist_roll"]
        self.assertAlmostEqual(result["angle_at_close_deg"], 4)
        self.assertAlmostEqual(result["peak_abs_angle_deg"], 8)
        self.assertEqual(result["peak_abs_actuator_torque_Nm"], 5)
        self.assertAlmostEqual(result["rms_actuator_torque_Nm"], np.sqrt(13))

    def test_grasp_response_uses_only_the_observed_direction(self):
        from partymimic.evokeypoint.collector import grasp_response_error

        error = np.array([0.01, 0.02, 0.0])
        prior_error = np.array([0.03, 0.02, 0.0])
        old_goal = np.zeros(3)
        goal = np.array([-0.03, 0.0, 0.0])
        corrected = grasp_response_error(error, goal, (prior_error, old_goal))
        np.testing.assert_allclose(corrected, [0.015, 0.02, 0.0])
        # Reverse motion invalidates the measured response.
        np.testing.assert_allclose(
            grasp_response_error(error, -goal, (prior_error, old_goal)), error
        )

    def test_a_single_preclose_physics_impact_survives_the_next_empty_substep(self):
        from partymimic.evokeypoint.collector import preclose_contact_observer

        stats, observe = preclose_contact_observer()
        model = SimpleNamespace(
            opt=SimpleNamespace(timestep=0.005),
            geom_bodyid=[7, 9],
            body=lambda i: SimpleNamespace(name={9: "right_hand_index_1_link"}[i]),
        )
        data = SimpleNamespace(time=3.655, contact=[SimpleNamespace(geom1=0, geom2=1)])
        scene = SimpleNamespace(
            model=model, data=data, geom_part=[(-1, "milk"), (3, "right")]
        )

        def write_force(model, data, i, wrench):
            wrench[:] = [3.7, 0, 0, 0, 0, 0]

        with patch("mujoco.mj_contactForce", side_effect=write_force):
            observe(scene, 2)
            data.contact = []
            observe(scene, 3)
        self.assertEqual(stats["loaded_substeps"], 1)
        self.assertEqual(stats["peak_normal_force_N"], 3.7)
        self.assertEqual(stats["first_impact"]["control_frame"], 182)
        self.assertEqual(stats["first_impact"]["physics_substep"], 2)
        self.assertEqual(stats["first_impact"]["body"], "right_hand_index_1_link")
        self.assertAlmostEqual(stats["first_impact"]["time_s"], 3.65)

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

    def test_replanned_packets_obey_the_previous_emitted_configuration_on_each_branch(
        self,
    ):
        import mujoco as mj

        from partymimic.evokeypoint.ik import WholeBodyIK, verify_fk_packets
        from partymimic.evokeypoint.stabilize import FeasibleReference
        from partymimic.robot import get_robot

        model = mj.MjModel.from_xml_path(get_robot("g1mj").mjcf_path)
        ik = WholeBodyIK(model)
        initial = mj.MjData(model).qpos.copy()
        # A sudden correction independently fits each packet's internal speed limit.
        # Only the newly emitted first frame would jump when the planner changes branches.
        states = np.tile(
            np.r_[initial[ik.root_q : ik.root_q + 7], ik.limits.mean(axis=1)], (2, 1)
        )
        joint = 0
        states[1, 7 + joint] += 1.7 * ik.max_step[joint]
        projection = FeasibleReference(ik, states, range(2), initial)
        zero = np.zeros(3)
        w0, q0 = projection.window(np.zeros(3, int), zero, zero[:2])

        def next_packet():
            return projection.window(
                np.ones(3, int), zero, zero[:2], previous_joints=q0[0, 7:]
            )

        w1, q1 = next_packet()
        self.assertAlmostEqual(q1[0, 7 + joint] - q0[0, 7 + joint], ik.max_step[joint])
        self.assertAlmostEqual(q1[1, 7 + joint], states[1, 7 + joint])
        self.assertTrue(verify_fk_packets(ik, [w0, w1], [q0, q1])["passed"])
        # Trying an independent packet cannot consume the restored branch's velocity budget.
        projection.window(np.ones(3, int), zero, zero[:2])
        np.testing.assert_array_equal(next_packet()[1], q1)

        # A stop command can continue the entire previously announced preview.
        # Its first forecast and joint witness must describe identical motion.
        announced = q1[[1, 2, 2]]
        w2, q2 = projection.window(
            np.zeros(3, int),
            zero,
            zero[:2],
            previous_joints=q1[0, 7:],
            previous_forecast=announced,
            blend=0.0,
        )
        np.testing.assert_allclose(w2, w1[[1, 2, 2]], atol=1e-12)
        np.testing.assert_allclose(q2, announced, atol=1e-12)
        self.assertTrue(verify_fk_packets(ik, [w1, w2], [q1, q2])["passed"])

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

    def _carton_drop(self):
        from partymimic.evokeypoint.collector import CONTACT_KEYS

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
                    "in_bin_bounds": t > release,
                    "centers_inside_bin": False,
                    "bin_interior_load_N": 0.0,
                    "center_depth_m": 0.0,
                    "com_depth_m": 0.0,
                }
            )
        return rows, poses.copy(), close, release

    def test_an_interior_supported_landing_tolerates_transient_contact_loss_and_wrist_bias(
        self,
    ):
        from partymimic.evokeypoint.collector import measure

        rows, goals, close, release = self._carton_drop()
        goals[release, 3, 0] += 0.04
        rows[-5]["in_bin"] = False  # Sliding down the inside wall.

        def audit():
            return measure(rows, goals, close, release, np.zeros(2))[0]

        self.assertTrue(audit()["passed"])
        self.assertAlmostEqual(audit()["release_wrist_error_m"], 0.04)
        self.assertEqual(audit()["terminal_landing"]["samples_with_in_bin_contact"], 9)
        rows[-5]["in_bin_bounds"] = False
        self.assertFalse(audit()["checks"]["release_in_bin"])
        rows[-5]["in_bin_bounds"] = True
        rows[-1]["in_bin"] = False
        self.assertFalse(audit()["checks"]["release_in_bin"])
        for row in rows[-10:]:
            row["centers_inside_bin"] = True
        # Suspended over the bucket floor.
        self.assertFalse(audit()["checks"]["release_in_bin"])
        rows[-1]["bin_interior_load_N"] = 0.8
        self.assertTrue(audit()["checks"]["release_in_bin"])
        rows[-3]["centers_inside_bin"] = False
        self.assertFalse(audit()["checks"]["release_in_bin"])
        rows[-1]["in_bin"] = True
        rows[-2]["task_contact"][0] = 1.0
        self.assertFalse(audit()["checks"]["release_in_bin"])
        rows[-2]["task_contact"][0] = 0.0
        goals[close, 3, 0] += 0.04
        self.assertFalse(audit()["checks"]["contact_anchor"])

    def test_early_drop_cannot_pass_even_if_carton_lands_in_bin(self):
        from partymimic.evokeypoint.collector import measure

        rows, poses, close, release = self._carton_drop()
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
