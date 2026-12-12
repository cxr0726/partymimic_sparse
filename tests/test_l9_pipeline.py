"""Unit tests for the isolated HUMANO L-9 task subpackage."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

DATA_ROOT = Path("data/humano_l9")
HAS_L9_ASSETS = (
    DATA_ROOT / "resources/objects/rigid/apple/apple_001/original/output_mjcf"
).exists()
HAS_L9_DEMO = (
    DATA_ROOT
    / "train/long/G1WholebodyLongGroundBasketToTableAppleToBasketTeleop/data/chunk-000/episode_000002.parquet"
).exists()


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class L9PlanningTest(unittest.TestCase):
    def test_delivery_hold_does_not_change_the_original_lookahead(self):
        from partymimic.evokeypoint.l9.collector import (
            FUTURE,
            SETTLED_DELIVERY_EXTRA_TICKS,
            _with_delivery_hold,
        )
        from partymimic.evokeypoint.l9.replay import sliding_windows

        command = np.arange(12 * 6 * 7).reshape(12, 6, 7)
        held = _with_delivery_hold(command)
        self.assertEqual(len(held), len(command) + SETTLED_DELIVERY_EXTRA_TICKS)
        np.testing.assert_array_equal(
            sliding_windows(held, FUTURE)[:len(command)], sliding_windows(command, FUTURE),
        )

    def test_settled_delivery_uses_basket_frame_and_allows_brief_terminal_contact_loss(self):
        from partymimic.evokeypoint.l9.collector import SETTLED_DELIVERY_WINDOW_TICKS, _settled_apple_delivery

        count = SETTLED_DELIVERY_WINDOW_TICKS + 2
        rotations = Rotation.from_rotvec(np.linspace(0.0, 1.0, count)[:, None] * np.array([0.0, 0.0, 1.0]))
        translations = np.linspace(0.0, 0.4, count)[:, None] * np.array([1.0, 0.0, 0.0])
        baskets = np.c_[translations, rotations.as_quat(scalar_first=True)]
        apples = baskets.copy()
        apples[:, :3] += rotations.apply([0.08, -0.01, -0.04])
        rows = [
            dict(basket_on_table=True, apple_left_N=0.0, apple_right_N=0.0,
                 apple_basket_contact=i < count - 2)
            for i in range(count)
        ]

        accepted = _settled_apple_delivery(rows, baskets, apples, release_frame=0)
        self.assertTrue(accepted["passed"])
        self.assertEqual(accepted["longest_contact_gap_ticks"], 2)
        self.assertLess(accepted["terminal_relative_speed_mps"], 1e-10)
        self.assertFalse(_settled_apple_delivery(rows, baskets, apples, release_frame=1)["passed"])

        rows[-3]["apple_basket_contact"] = False
        self.assertFalse(_settled_apple_delivery(rows, baskets, apples, release_frame=0)["passed"])
        rows[-3]["apple_basket_contact"] = True

        moving_apples = apples.copy()
        drift = np.linspace(0.0, 0.015, count)[:, None] * np.array([1.0, 0.0, 0.0])
        moving_apples[:, :3] += rotations.apply(drift)
        moving = _settled_apple_delivery(rows, baskets, moving_apples, release_frame=0)
        self.assertTrue(moving["held"])
        self.assertFalse(moving["passed"])

        jittered = apples.copy()
        jittered[:, 0] += 0.002 * (-1.0) ** np.arange(count)
        self.assertTrue(_settled_apple_delivery(rows, baskets, jittered, release_frame=0)["passed"])
        jittered[:, 0] += 0.012 * (-1.0) ** np.arange(count)
        self.assertFalse(_settled_apple_delivery(rows, baskets, jittered, release_frame=0)["passed"])

        rows[-4]["apple_right_N"] = 0.1
        self.assertFalse(_settled_apple_delivery(rows, baskets, apples, release_frame=0)["held"])
        rows[-4]["apple_right_N"] = 0.0
        apples[-4, :3] = translations[-4] + rotations[-4].apply([0.2, 0.0, -0.04])
        self.assertFalse(_settled_apple_delivery(rows, baskets, apples, release_frame=0)["held"])

    def test_short_delivery_audit_accepts_rolling_but_not_flying_or_supported_apple(self):
        from partymimic.evokeypoint.l9.collector import _settled_apple_delivery

        baskets = np.tile([0., 0., 0., 1., 0., 0., 0.], (17, 1))
        apples = baskets.copy()
        apples[:, 2] = -0.04
        apples[:, 0] = np.linspace(-0.04, 0.04, len(apples))
        rows = [
            {"basket_on_table": True, "apple_left_N": 0., "apple_right_N": 0.,
             "apple_basket_contact": i < 11}
            for i in range(len(apples))
        ]

        def audit(release=0):
            return _settled_apple_delivery(rows, baskets, apples, release, short_audit=True)

        verdict = audit()
        self.assertTrue(verdict["passed"])
        self.assertFalse(verdict["settled"])
        self.assertEqual(verdict["longest_contact_gap_ticks"], 6)
        self.assertFalse(audit(release=1)["passed"])
        apples[1, 2] = 0.09  # Inside the original bounding box, still above the rim.
        self.assertTrue(audit()["held"])
        self.assertFalse(audit()["passed"])
        apples[1, 2] = -0.04
        apples[-2, 0] = 0.15
        self.assertFalse(audit()["passed"])
        apples[-2, 0] = 0.03
        for key, invalid in (("apple_left_N", 0.1), ("apple_right_N", 0.1), ("basket_on_table", False)):
            original = rows[4][key]
            rows[4][key] = invalid
            self.assertFalse(audit()["passed"])
            rows[4][key] = original

    def _dummy_pose(self, xy=(0.0, 0.0), yaw=0.0):
        rot = Rotation.from_euler("z", yaw)
        pose = np.zeros((6, 7))
        pose[:, 3:] = rot.as_quat(scalar_first=True)
        local = np.array(
            [
                [0.0, 0.0, 0.78],
                [0.0, 0.0, 1.05],
                [0.12, 0.22, 0.85],
                [0.12, -0.22, 0.85],
                [0.0, 0.11, 0.035],
                [0.0, -0.11, 0.035],
            ]
        )
        pose[:, :3] = rot.apply(local) + np.array([xy[0], xy[1], 0.0])
        return pose

    def test_plan_approach_noop_when_already_at_station(self):
        from partymimic.evokeypoint.l9.collector import _plan_approach_to_station

        anchor = np.array([-0.62, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0])
        stand = {"xy": [-0.31, 0.0], "yaw": 0.0, "xy_tol": 0.08, "yaw_tol_deg": 12.0}
        start = self._dummy_pose(xy=(-0.93, 0.0), yaw=0.0)
        walk, stance, goal = _plan_approach_to_station(start, stand, anchor)
        self.assertEqual(len(walk), 1)
        self.assertTrue(stance.all())
        np.testing.assert_allclose(goal[:2], [-0.93, 0.0])

    def test_plan_approach_large_yaw_prepivots_and_reaches_goal(self):
        from partymimic.evokeypoint.l9.collector import _plan_approach_to_station
        from partymimic.evokeypoint.walking import _angle_difference, _yaw

        anchor = np.array([-0.62, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0])
        stand = {"xy": [-0.31, 0.0], "yaw": 0.0, "xy_tol": 0.08, "yaw_tol_deg": 12.0}
        for yaw_deg in (-65.0, 0.0, 65.0):
            with self.subTest(yaw_deg=yaw_deg):
                start = self._dummy_pose(xy=(-1.55, 0.25), yaw=np.deg2rad(yaw_deg))
                walk, stance, goal = _plan_approach_to_station(start, stand, anchor)
                self.assertGreater(len(walk), 40)
                self.assertTrue(stance[-1].all())
                np.testing.assert_allclose(walk[-1, 0, :2], goal[:2], atol=1e-5)
                self.assertLess(
                    abs(_angle_difference(_yaw(walk[-1, 0]), goal[2])), 1e-4
                )

    def test_sample_random_spawn_deterministic_and_clears_basket(self):
        from partymimic.evokeypoint.l9.collector import _sample_random_spawn

        base_root = np.array([-0.93, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0])
        basket_xy = np.array([-0.62, 0.0])
        a = _sample_random_spawn(np.random.default_rng(42), base_root, basket_xy)
        b = _sample_random_spawn(np.random.default_rng(42), base_root, basket_xy)
        self.assertEqual(a, b)
        for seed in range(25):
            dxy, dyaw = _sample_random_spawn(
                np.random.default_rng(seed), base_root, basket_xy
            )
            spawn_xy = base_root[:2] + np.asarray(dxy)
            self.assertGreaterEqual(np.linalg.norm(spawn_xy - basket_xy), 0.45)
            self.assertLessEqual(abs(dyaw), 45.0)

    def test_wrist_compensation_smooth_and_bounded(self):
        from partymimic.evokeypoint.l9.collector import _apply_wrist_compensation

        target = np.zeros((100, 6, 7))
        _apply_wrist_compensation(
            target, body_idx=3, error_xyz=np.array([0.5, 0.0, 0.0]),
            grasp_frame=50, start_frame=20, end_frame=80,
        )
        np.testing.assert_allclose(target[20, 3, :3], 0.0)
        np.testing.assert_allclose(target[80, 3, :3], 0.0)
        np.testing.assert_allclose(target[50, 3, :3], [-0.8 * 0.12, 0.0, 0.0])
        np.testing.assert_allclose(target[:, 2, :3], 0.0)

    def test_se2_transform_preserves_z_and_relative_distances(self):
        from partymimic.evokeypoint.l9.collector import _transform_poses_se2

        src = np.array([0.32, 0.02, 0.30, 1.0, 0.0, 0.0, 0.0])
        rot_q = Rotation.from_euler("z", np.deg2rad(20.0)).as_quat(scalar_first=True)
        dst = np.array([0.62, -0.18, 0.30, *rot_q])
        poses = np.stack([self._dummy_pose((-0.4, 0.0), 0.1), self._dummy_pose((-0.3, 0.1), 0.2)])
        moved = _transform_poses_se2(poses, src, dst)
        np.testing.assert_allclose(moved[..., 2], poses[..., 2], atol=1e-12)
        for t in range(len(poses)):
            d0 = np.linalg.norm(poses[t, 2, :3] - poses[t, 0, :3])
            d1 = np.linalg.norm(moved[t, 2, :3] - moved[t, 0, :3])
            self.assertAlmostEqual(d0, d1, places=6)

    def test_sample_random_scene_guarantees_table_basket_clearance(self):
        from partymimic.evokeypoint.l9.collector import _sample_random_scene

        demo_anchors = {
            "table": np.array([0.32, 0.02, 0.30, 1.0, 0.0, 0.0, 0.0]),
            "basket": np.array([-0.62, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0]),
            "apple": np.array([-0.20, -0.18, 0.381, 1.0, 0.0, 0.0, 0.0]),
        }
        table_size = np.array([1.25, 0.79, 0.10])
        for seed in range(30):
            s = _sample_random_scene(np.random.default_rng(seed), demo_anchors, table_size)
            t_pos = demo_anchors["table"][:3] + np.r_[s["table_offset_xy"], 0.0]
            t_rot = Rotation.from_euler("z", np.deg2rad(s["table_yaw_deg"])).as_matrix()
            b_pos = demo_anchors["basket"][:3] + np.r_[s["basket_offset_xy"], 0.0]
            b_loc_x = float((t_rot.T @ (b_pos - t_pos))[0])
            # Basket rim radius 0.22 m + table half-length 0.625 m -> clear of front edge
            self.assertLess(b_loc_x, -(table_size[0] / 2.0 + 0.22 + 0.10))

    def test_build_lift_to_carry_pins_feet_and_clears_legs(self):
        from partymimic.evokeypoint.l9.collector import _build_lift_to_carry
        from partymimic.evokeypoint.skill import compose, inverse

        start = self._dummy_pose(xy=(-0.9, 0.0), yaw=0.05)
        w1 = self._dummy_pose(xy=(-0.4, 0.0), yaw=0.0)
        w1[2, :3] = [-0.20, 0.10, 0.82]  # deliberately too close/low to test corridor clamp
        seg, carry = _build_lift_to_carry(start, w1, b_hand=0, n_ticks=20)
        self.assertEqual(seg.shape, (20, 6, 7))
        np.testing.assert_allclose(seg[:, 4:6, :2], np.repeat(start[None, 4:6, :2], 20, axis=0), atol=1e-9)
        np.testing.assert_allclose(carry[4:6, 2], 0.034, atol=1e-9)
        bw_loc = compose(inverse(carry[0]), carry[2])
        self.assertGreaterEqual(bw_loc[2], 0.149)
        self.assertGreaterEqual(bw_loc[1], 0.219)

    def test_join_carry_to_place_trims_static_tail_and_stays_short(self):
        from partymimic.evokeypoint.l9.collector import _join_carry_to_place

        step_pose = self._dummy_pose(xy=(-0.6, 0.0), yaw=0.0)
        end_pose = self._dummy_pose(xy=(-0.45, 0.0), yaw=0.0)
        # 20 moving frames + 20 identical static hold frames (matching _walk_leg tail)
        walk = np.concatenate(
            [
                np.repeat(step_pose[None], 20, axis=0),
                np.repeat(end_pose[None], 20, axis=0),
            ]
        )
        walk[:20, 4:6, 0] += np.linspace(-0.15, 0.0, 20)[:, None]
        w_st = np.ones((40, 2), dtype=bool)
        t_poses = np.repeat(end_pose[None], 30, axis=0)
        t_st = np.ones((30, 2), dtype=bool)
        poses, support, arr_idx, table_rel = _join_carry_to_place(walk, w_st, t_poses, t_st)
        # 20 identical frames have 19 zero diffs -> 13 frames trimmed (40-13=27, arr_idx=26)
        self.assertEqual(arr_idx, 26)
        self.assertEqual(table_rel - arr_idx, 24)
        self.assertTrue(support[arr_idx:table_rel].all())

    def test_normalize_table_stage_posture_squares_split_lunge_on_ground(self):
        from partymimic.evokeypoint.l9.collector import _normalize_table_stage_posture
        from partymimic.evokeypoint.skill import compose, inverse

        table_act = np.array([0.47, 0.02, 0.30, 1.0, 0.0, 0.0, 0.0])
        table_size = np.array([1.25, 0.79, 0.10])
        base = self._dummy_pose(xy=(-0.45, 0.0), yaw=0.15)
        base[4, :3] = [-0.65, 0.16, 0.034]
        base[5, :3] = [-0.43, -0.12, 0.034]  # 22 cm split-lunge!
        base[2, :3] = [-0.20, 0.25, 1.05]  # floating idle left hand (+27 cm above pelvis)
        poses = np.repeat(base[None], 120, axis=0)
        stance = np.ones((120, 2), dtype=bool)
        hand = np.zeros((120, 2), dtype=float)
        out_p, out_s, _, _ = _normalize_table_stage_posture(
            poses, stance, hand, table_act, table_size, b_rel_rel=10, a_grasp_rel=90, a_hand=1
        )
        # Feet must be square (side-by-side) AND on the ground (z=0.034, NOT table z=0.334!)
        self.assertAlmostEqual(float(out_p[90, 4, 0]), float(out_p[90, 5, 0]), places=5)
        self.assertAlmostEqual(float(out_p[90, 4, 2]), 0.034, places=5)
        self.assertAlmostEqual(float(out_p[90, 5, 2]), 0.034, places=5)
        self.assertTrue(out_s.all())
        # Floating idle left wrist relaxed down near waist height
        lw_loc = compose(inverse(out_p[-1, 0]), out_p[-1, 2])
        self.assertLess(float(lw_loc[2]), 0.08)

    def test_rigid_ff_shift_preserves_joints_and_downstream_continuity(self):
        from partymimic.evokeypoint.l9.collector import (
            _rigid_leg_translation,
            _translate_rigid_fk,
        )

        T = 40
        feas = np.stack([self._dummy_pose((0.02 * i, 0.0), 0.1) for i in range(T)])
        q = np.zeros((T, 36))
        q[:, :2] = feas[:, 0, :2]
        q[:, 2] = feas[:, 0, 2]
        q[:, 3:7] = feas[:, 0, 3:]
        q[:, 7:] = 0.123
        orig_rel = feas[:, :, :3] - feas[:, 0:1, :3]
        orig_quat = feas[:, :, 3:].copy()
        orig_j = q[:, 7:].copy()
        extra = np.array([0.20, -0.08])
        offset = _rigid_leg_translation(feas[:, 0, :2], 10, 25, extra)
        _translate_rigid_fk(feas, q, offset)
        # Frames before a untouched; frames at/after b rigidly shifted by full extra
        np.testing.assert_allclose(feas[:11, 0, :2], np.c_[0.02 * np.arange(11), np.zeros(11)], atol=1e-12)
        np.testing.assert_allclose(
            feas[25:, 0, :2] - np.c_[0.02 * np.arange(25, T), np.zeros(T - 25)],
            np.repeat(extra[None], T - 25, axis=0),
            atol=1e-12,
        )
        np.testing.assert_allclose(q[25:, :2], feas[25:, 0, :2], atol=1e-12)
        # Zero relative body distortion, zero quaternion change, zero joint change
        np.testing.assert_allclose(feas[:, :, :3] - feas[:, 0:1, :3], orig_rel, atol=1e-12)
        np.testing.assert_allclose(feas[:, :, 3:], orig_quat, atol=1e-12)
        np.testing.assert_allclose(q[:, 7:], orig_j, atol=1e-12)

    def test_reconstruct_plan_b_1d_matches_nav_vel_integral(self):
        from partymimic.evokeypoint.l9.replay import integrate_navigation

        T = 30
        base = np.stack([self._dummy_pose((0.01 * i, 0.0), 0.0) for i in range(T)])
        witness0 = np.zeros((T, 36))
        witness0[:, :2] = base[:, 0, :2]
        nav_vels = np.tile(np.array([0.25, -0.10]), (T, 1))
        cmd_int, q_int, cum_xy = integrate_navigation(base, witness0, nav_vels)
        np.testing.assert_allclose(cum_xy[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(np.diff(cum_xy, axis=0), 0.02 * nav_vels[:-1], atol=1e-12)
        np.testing.assert_allclose(
            cmd_int[:, :, :2] - base[:, :, :2],
            np.broadcast_to(cum_xy[:, None, :], (T, 6, 2)),
            atol=1e-12,
        )
        np.testing.assert_allclose(q_int[:, :2] - witness0[:, :2], cum_xy, atol=1e-12)


@unittest.skipUnless(
    find_spec("osqp") and HAS_L9_ASSETS and HAS_L9_DEMO,
    "requires L-9 assets and episode_000002.parquet",
)
class L9SceneAndSkillTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partymimic.evokeypoint.l9.demo import TASK, extract_l9_skill

        pq = (
            DATA_ROOT
            / f"train/long/{TASK}/data/chunk-000/episode_000002.parquet"
        )
        cls.skill = extract_l9_skill(pq)

    def test_interfoot_prefilter_keeps_every_collision_load(self):
        from types import SimpleNamespace

        from partymimic.evokeypoint.gait_metrics import interfoot_force
        from partymimic.evokeypoint.l9.scene import L9Scene

        init = self.skill["initial"]
        scene = L9Scene(DATA_ROOT, init["anchors"], table_size=init["scene"]["table_size"])
        scene.reset(init["root_pose"], init["joint_pos"], init["hand"])
        original = SimpleNamespace(model=scene.model, data=scene.data, geom_part=scene.geom_part)
        expected = [
            [a == b == 5 and side != other for b, other in scene.geom_part]
            for a, side in scene.geom_part
        ]
        np.testing.assert_array_equal(scene.interfoot_pairs, expected)
        hips = [scene.model.joint(f"{side}_hip_roll_joint").qposadr.item() for side in ("left", "right")]
        q0 = scene.data.qpos[hips].copy()
        wrench = np.empty(6)
        loads = []
        for angle in np.linspace(0, 0.30, 61):
            scene.data.qpos[hips] = q0 + [-angle, angle]
            mj.mj_forward(scene.model, scene.data)
            loads.append(interfoot_force(scene, wrench))
            self.assertEqual(loads[-1], interfoot_force(original, wrench))
        self.assertEqual(min(loads), 0.0)
        self.assertGreater(max(loads), 1.0)

    @unittest.skipUnless(Path("results/humano_a3/sparse5.onnx").exists(), "requires Sparse5 ONNX")
    def test_approach_resume_preserves_mujoco_onnx_and_hand_off(self):
        from partymimic.evokeypoint.controller import Sparse5Controller
        from partymimic.evokeypoint.l9.collector import _replay_packets, _search_packets
        from partymimic.evokeypoint.l9.replay import sliding_windows
        from partymimic.evokeypoint.l9.scene import L9Scene
        from partymimic.evokeypoint.l9.search import FrozenPrefixes

        init = self.skill["initial"]
        scene = L9Scene(DATA_ROOT, init["anchors"], table_size=init["scene"]["table_size"])
        scene.reset(init["root_pose"], init["joint_pos"], init["hand"])
        controller = Sparse5Controller("results/humano_a3/sparse5.onnx", scene)
        initial = scene.snapshot()
        cache = FrozenPrefixes(scene, controller, initial)
        cmd = np.repeat(scene.keypoints()[None], 86, axis=0)
        hand = np.zeros((len(cmd), 2))
        windows = sliding_windows(cmd)
        for _ in range(2):
            _search_packets(
                scene, controller, initial, windows[:46], hand[:46], cache=cache, stage="approach",
            )
        self.assertEqual(cache.reused["approach"], 46)
        # At the handoff the new IK tail changes the old lookahead.
        cmd[46:, 3, 0] += 0.012
        windows = sliding_windows(cmd)
        trial = _search_packets(
            scene, controller, initial, windows, hand, cache=cache, stage="main", snapshot_frame=60,
        )
        self.assertEqual(cache.reused["main"], 36)
        saved_state = scene.snapshot()
        full = _replay_packets(scene, controller, initial, windows, hand, snapshot_frame=60)
        np.testing.assert_array_equal(scene.snapshot(), saved_state)
        np.testing.assert_array_equal(trial[1], full[1])
        np.testing.assert_array_equal(trial[2], full[2])
        for left, right in zip(trial[0], full[0], strict=True):
            self.assertEqual(left.keys(), right.keys())
            for name in left:
                np.testing.assert_array_equal(left[name], right[name])

    def test_skill_extraction_distills_sparse_keyframes_with_exact_hand_edges(self):
        from partymimic.evokeypoint.l9.demo import expand_l9_keyframes

        self.assertEqual(self.skill["schema_version"], 2)
        stages = self.skill["stages"]
        self.assertEqual(stages["basket_hand"], 0)
        self.assertEqual(stages["apple_hand"], 1)
        self.assertLess(stages["basket_grasp"], stages["basket_release"])
        self.assertLess(stages["basket_release"], stages["apple_grasp"])
        self.assertLess(stages["apple_grasp"], stages["apple_release"])
        counts = self.skill["keyframe_counts"]
        self.assertLess(counts["total"], 80)
        t_anc = np.asarray(self.skill["initial"]["anchors"]["table"], dtype=float)
        p_1c, h_1c = expand_l9_keyframes(
            self.skill["keyframes"]["stage1c_place"]["items"], t_anc
        )
        br_rel = stages["basket_release"] - stages["place_onset"]
        self.assertGreater(h_1c[br_rel - 1, 0], 0.9)
        self.assertLess(h_1c[br_rel, 0], 0.1)
        self.assertEqual(p_1c.shape[1:], (6, 7))

    def test_ik_prefix_keeps_touchdown_beyond_cutoff(self):
        from partymimic.evokeypoint.l9.scene import L9Scene
        from partymimic.evokeypoint.stabilize import WalkingIK

        init = self.skill["initial"]
        scene = L9Scene(DATA_ROOT, init["anchors"], table_size=init["scene"]["table_size"])
        scene.reset(init["root_pose"], init["joint_pos"], init["hand"])
        targets = np.repeat(scene.keypoints()[None], 12, axis=0)
        targets[2:, 4, 0] += np.linspace(0.02, 0.10, 10)
        stance = np.ones((len(targets), 2), dtype=bool)
        stance[2:10, 0] = False
        ik = WalkingIK(scene.model, anchor_liftoff=True)
        qpos = scene.data.qpos.copy()
        full_pose, full_state = ik.solve(targets, stance, qpos)
        short_pose, short_state = ik.solve(targets, stance, qpos, frame_count=6)
        np.testing.assert_array_equal(short_pose, full_pose[:6])
        np.testing.assert_array_equal(short_state, full_state[:6])

    def test_terminal_ik_keeps_both_feet_and_the_release_prefix(self):
        from partymimic.evokeypoint.l9.scene import L9Scene
        from partymimic.evokeypoint.l9.terminal_stance import upright_candidate

        init = self.skill["initial"]
        scene = L9Scene(DATA_ROOT, init["anchors"], table_size=init["scene"]["table_size"])
        scene.reset(init["root_pose"], init["joint_pos"], init["hand"])
        target = scene.keypoints()
        state = np.r_[target[0], scene.data.qpos[scene.q_indices]]
        cmd = np.repeat(target[None], 125, axis=0)
        witness = np.repeat(state[None], len(cmd), axis=0)
        # The command may have an arbitrary horizontal origin.
        offset = np.array([0.4, -0.2])
        cmd[:, :, :2] += offset
        witness[:, :2] += offset
        before = scene.snapshot()
        for side in (0, 1):
            poses, states, cert = upright_candidate(
                scene, cmd, witness, 15, 75, 50, side, target[4:], separation=0.20,
            )
            self.assertTrue(cert["passed"])
            np.testing.assert_array_equal(cmd[:16], poses[:16])
            np.testing.assert_array_equal(witness[:16], states[:16])
            np.testing.assert_allclose(poses[:, 4:, :3], cmd[:, 4:, :3], atol=0.003)
            np.testing.assert_array_equal(poses[-10:], np.repeat(poses[-1:], 10, axis=0))
            np.testing.assert_array_equal(scene.snapshot(), before)

    def test_reused_scene_matches_fresh_compilation(self):
        from partymimic.evokeypoint.l9.scene import L9Scene

        init = self.skill["initial"]
        original = init["anchors"]
        moved = {name: np.array(pose) for name, pose in original.items()}
        for index, pose in enumerate(moved.values(), 1):
            pose[:2] += np.array([0.12, -0.07]) * index
            pose[3:] = (
                Rotation.from_euler("z", index * 0.23)
                * Rotation.from_quat(pose[3:], scalar_first=True)
            ).as_quat(scalar_first=True)

        def make(anchors):
            return L9Scene(DATA_ROOT, anchors, table_size=init["scene"]["table_size"])

        warmed = make(original)
        for anchors in (moved, original):
            warmed.set_layout(anchors)
            fresh = make(anchors)
            np.testing.assert_array_equal(warmed.model.qpos0, fresh.model.qpos0)
            np.testing.assert_array_equal(warmed.basket_place_xy, fresh.basket_place_xy)
            for scene in (warmed, fresh):
                scene.reset(init["root_pose"], init["joint_pos"], init["hand"])
            for _ in range(10):
                warmed.step(np.zeros(29), [0, 0])
                fresh.step(np.zeros(29), [0, 0])
                np.testing.assert_array_equal(warmed.snapshot(), fresh.snapshot())
                np.testing.assert_array_equal(warmed.keypoints(), fresh.keypoints())

    def test_apple_probes_are_independent_in_rotated_table_frame(self):
        from partymimic.evokeypoint.l9.apple_approach import apple_probe_states
        from partymimic.evokeypoint.l9.scene import L9Scene

        init = self.skill["initial"]
        anchors = {k: np.array(v, dtype=float) for k, v in init["anchors"].items()}
        anchors["table"][3:] = Rotation.from_euler("z", 0.6).as_quat(scalar_first=True)
        scene = L9Scene(DATA_ROOT, anchors, table_size=init["scene"]["table_size"])
        scene.reset(init["root_pose"], init["joint_pos"], init["hand"])
        v = scene.model.joint("apple_free").dofadr.item()
        scene.data.qvel[v:v + 6] = 0.05
        snapshot = scene.snapshot()
        qpos, qvel = scene.data.qpos.copy(), scene.data.qvel.copy()
        probes = apple_probe_states(scene, snapshot)
        np.testing.assert_array_equal(scene.snapshot(), snapshot)
        self.assertEqual({tuple(xy) for xy, _ in probes}, {(-.02, 0), (.02, 0), (0, -.02), (0, .02)})
        qvel[v:v + 6] = 0
        for xy, state in probes:
            scene.restore(state)
            expected = qpos.copy()
            expected[scene.apple_qadr:scene.apple_qadr + 2] += scene.table_rot[:2, :2] @ xy
            np.testing.assert_array_equal(scene.data.qpos, expected)
            np.testing.assert_array_equal(scene.data.qvel, qvel)

    def test_scene_predicates_and_bimanual_projection(self):
        from partymimic.evokeypoint.l9.collector import BimanualFeasibleReference
        from partymimic.evokeypoint.l9.scene import BASKET_PLACE_XY, L9Scene
        from partymimic.evokeypoint.stabilize import WalkingIK

        init = self.skill["initial"]
        anchors = {k: np.asarray(v, dtype=float) for k, v in init["anchors"].items()}
        scene = L9Scene(DATA_ROOT, anchors, table_size=init["scene"]["table_size"])
        scene.reset(
            np.asarray(init["root_pose"], dtype=float),
            init["joint_pos"],
            init["hand"],
        )
        # Initial state: basket is on ground, apple is on table -> both predicates False
        self.assertFalse(scene.basket_on_table())
        self.assertFalse(scene.apple_in_basket())

        # Move basket onto the table center -> basket_on_table True, apple_in_basket False
        scene.data.qpos[scene.basket_qadr : scene.basket_qadr + 3] = [
            BASKET_PLACE_XY[0],
            BASKET_PLACE_XY[1],
            scene.table_top_z + 0.095,
        ]
        scene.data.qpos[scene.basket_qadr + 3 : scene.basket_qadr + 7] = [1, 0, 0, 0]
        mj.mj_forward(scene.model, scene.data)
        self.assertTrue(scene.basket_on_table())
        self.assertFalse(scene.apple_in_basket())

        # Place apple inside the basket cavity touching its floor -> both predicates True
        scene.data.qpos[scene.apple_qadr : scene.apple_qadr + 3] = [
            BASKET_PLACE_XY[0] - 0.08,
            BASKET_PLACE_XY[1],
            scene.table_top_z + 0.04,
        ]
        mj.mj_forward(scene.model, scene.data)
        self.assertTrue(scene.apple_in_basket())

        # Move basket outside placement radius -> basket_on_table False
        scene.data.qpos[scene.basket_qadr : scene.basket_qadr + 2] = [0.60, 0.02]
        mj.mj_forward(scene.model, scene.data)
        self.assertFalse(scene.basket_on_table())

        # Randomized shifted & rotated table moves the valid basket_on_table zone with it
        rot_q = Rotation.from_euler("z", np.deg2rad(18.0)).as_quat(scalar_first=True)
        rand_anchors = dict(anchors)
        rand_anchors["table"] = np.array([0.65, 0.25, 0.30, *rot_q])
        rscene = L9Scene(DATA_ROOT, rand_anchors, table_size=init["scene"]["table_size"])
        rscene.reset(
            np.asarray(init["root_pose"], dtype=float),
            init["joint_pos"],
            init["hand"],
        )
        rscene.data.qpos[rscene.basket_qadr : rscene.basket_qadr + 3] = [
            rscene.basket_place_xy[0],
            rscene.basket_place_xy[1],
            rscene.table_top_z + 0.095,
        ]
        rscene.data.qpos[rscene.basket_qadr + 3 : rscene.basket_qadr + 7] = rot_q
        mj.mj_forward(rscene.model, rscene.data)
        self.assertTrue(rscene.basket_on_table())

        # BimanualFeasibleReference shifts left and right wrists independently
        from partymimic.evokeypoint.l9.collector import _blend_ik_seam
        from partymimic.evokeypoint.l9.demo import expand_l9_keyframes

        scene.reset(
            np.asarray(init["root_pose"], dtype=float),
            init["joint_pos"],
            init["hand"],
        )
        p_lift, _ = expand_l9_keyframes(
            self.skill["keyframes"]["stage1a_lift"]["items"], anchors["basket"]
        )
        poses = p_lift[:10]
        stance = np.ones((10, 2), dtype=bool)
        ik = WalkingIK(scene.model, low_reach=False)
        q0 = scene.data.qpos.copy()
        feas, q = ik.solve(poses, stance, q0)
        # _blend_ik_seam starts bit-for-bit at q_prev and stays FK-certified
        q_prev = q[0].copy()
        q_prev[7:] += 0.05
        b_fk, b_q = _blend_ik_seam(ik, q_prev, q, feas, q0, n_blend=6)
        np.testing.assert_allclose(b_q[0], q_prev, atol=1e-12)
        np.testing.assert_allclose(b_q[6:], q[6:], atol=1e-12)
        proj = BimanualFeasibleReference(ik, q, feas, q0)
        p0, _ = proj.window(np.arange(5), [np.zeros(3), np.zeros(3)], np.zeros(2))
        pL, _ = proj.window(
            np.arange(5), [np.array([0.0, 0.0, 0.04]), np.zeros(3)], np.zeros(2)
        )
        pR, _ = proj.window(
            np.arange(5), [np.zeros(3), np.array([0.0, 0.0, 0.04])], np.zeros(2)
        )
        self.assertGreater(pL[0, 2, 2] - p0[0, 2, 2], 0.015)
        self.assertGreater(pR[0, 3, 2] - p0[0, 3, 2], 0.015)
        self.assertLess(abs(pL[0, 3, 2] - p0[0, 3, 2]), 0.01)
        self.assertLess(abs(pR[0, 2, 2] - p0[0, 2, 2]), 0.01)

        # Plan A rigid FF shift & Plan B 1D integral both preserve exact MuJoCo FK certification
        from partymimic.evokeypoint.l9.collector import (
            _fk_certificate_1d,
            _rigid_leg_translation,
            _translate_rigid_fk,
        )
        from partymimic.evokeypoint.l9.replay import integrate_navigation

        feas_ff, q_ff = feas.copy(), q.copy()
        offset = _rigid_leg_translation(feas_ff[:, 0, :2], 1, 8, np.array([0.18, -0.07]))
        _translate_rigid_fk(feas_ff, q_ff, offset)
        cert_a = _fk_certificate_1d(scene, feas_ff, q_ff)
        self.assertTrue(cert_a["passed"])
        self.assertLess(cert_a["max_pos_err_m"], 1e-12)

        cmd_b, q_b, _ = integrate_navigation(feas, q, np.full((len(feas), 2), [0.2, -0.1]))
        cert_b = _fk_certificate_1d(scene, cmd_b, q_b)
        self.assertTrue(cert_b["passed"])
        self.assertLess(cert_b["max_pos_err_m"], 1e-12)

    def test_pre_basket_hygiene_trim_bridge_shift_and_clearance_gate(self):
        from scipy.spatial.transform import Rotation

        from partymimic.evokeypoint.l9.collector import (
            _apply_apple_grasp_z_offset,
            _evaluate_l9,
            _join_approach_to_manip,
            _shift_stage1c_basket_place,
            _trim_stage1a_leading_idle,
        )
        from partymimic.evokeypoint.l9.demo import expand_l9_keyframes

        # 1. Leading idle trim removes ep2's 33 static frames and keeps 3 lead frames.
        anchors = {k: np.asarray(v, dtype=float) for k, v in self.skill["initial"]["anchors"].items()}
        p_lift, h_lift = expand_l9_keyframes(
            self.skill["keyframes"]["stage1a_lift"]["items"], anchors["basket"]
        )
        b_grasp = int(self.skill["stages"]["basket_grasp"])
        p_trim, h_trim, n_trim = _trim_stage1a_leading_idle(p_lift, h_lift, b_grasp)
        self.assertEqual(n_trim, 33)
        self.assertEqual(len(p_trim), len(p_lift) - 33)
        spd = 50.0 * np.linalg.norm(np.diff(p_trim[:, :, :3], axis=0), axis=-1).max(axis=1)
        self.assertEqual(int(np.flatnonzero(spd >= 0.05)[0]), 3)

        # 2. Compact pre-basket bridge has exact length and pins double-support feet.
        walk = np.repeat(p_trim[:1], 10, axis=0)
        walk[:, 4:6, :2] += np.array([0.02, -0.01])
        walk_s = np.ones((10, 2), dtype=bool)
        manip_s = np.ones((len(p_trim), 2), dtype=bool)
        joined, sup, manip_start = _join_approach_to_manip(
            walk, walk_s, p_trim, manip_s, bridge_ticks=12
        )
        self.assertEqual(manip_start, 10 + 11)
        self.assertTrue(sup[10:21].all())
        np.testing.assert_allclose(joined[10:21, 4:6], np.repeat(walk[-1:, 4:6], 11, axis=0))

        # 3. Leftward Stage 1c shift moves basket wrist by +0.09 m along table +Y and decays by a_grasp.
        p_s1c, _ = expand_l9_keyframes(
            self.skill["keyframes"]["stage1c_place"]["items"], anchors["table"]
        )
        p_s2, _ = expand_l9_keyframes(
            self.skill["keyframes"]["stage2_apple"]["items"], anchors["table"]
        )
        p_tbl = np.concatenate((p_s1c, p_s2[1:]))
        t_rot = Rotation.from_euler("z", np.deg2rad(15.0)).as_matrix()
        b_rel = int(self.skill["stages"]["basket_release"]) - int(self.skill["stages"]["place_onset"])
        a_grasp = int(self.skill["stages"]["apple_grasp"]) - int(self.skill["stages"]["place_onset"])
        shifted = _shift_stage1c_basket_place(p_tbl, t_rot, 2, b_rel, a_grasp, 0.09)
        y_axis = t_rot[:2, 1]
        np.testing.assert_allclose(shifted[0, 0], p_tbl[0, 0], atol=1e-12)
        np.testing.assert_allclose(shifted[:, 4:6], p_tbl[:, 4:6], atol=1e-12)
        self.assertAlmostEqual(
            float((shifted[b_rel, 2, :2] - p_tbl[b_rel, 2, :2]) @ y_axis), 0.09, places=6
        )
        self.assertAlmostEqual(
            float((shifted[a_grasp, 2, :2] - p_tbl[a_grasp, 2, :2]) @ y_axis), 0.0, places=6
        )
        self.assertAlmostEqual(
            float((shifted[a_grasp, 0, :2] - p_tbl[a_grasp, 0, :2]) @ y_axis), 0.0, places=6
        )

        # 3b. Deeper apple-grasp Z offset lowers right wrist at a_grasp and returns to 0 by a_rel.
        a_rel = int(self.skill["stages"]["apple_release"]) - int(self.skill["stages"]["place_onset"])
        lowered = _apply_apple_grasp_z_offset(p_tbl, 3, b_rel, a_grasp, a_rel, -0.008)
        self.assertAlmostEqual(float(lowered[a_grasp, 3, 2] - p_tbl[a_grasp, 3, 2]), -0.008, places=6)
        self.assertAlmostEqual(float(lowered[a_grasp + 10, 3, 2] - p_tbl[a_grasp + 10, 3, 2]), -0.008, places=6)
        self.assertAlmostEqual(float(lowered[b_rel, 3, 2] - p_tbl[b_rel, 3, 2]), 0.0, places=6)
        self.assertAlmostEqual(float(lowered[a_rel, 3, 2] - p_tbl[a_rel, 3, 2]), 0.0, places=6)
        np.testing.assert_allclose(lowered[0], p_tbl[0], atol=1e-12)

        # 4. Clearance gate rejects <0.26 m and accepts >=0.26 m settled basket-apple distance.
        def _fake_rows(basket_xy):
            base_actual = np.zeros((6, 7), dtype=float)
            base_actual[:, 3] = 1.0
            base_actual[0, 2] = 0.78
            rows = []
            for i in range(25):
                in_pick = i >= 12
                rows.append(
                    {
                        "actual": base_actual,
                        "basket": np.array(
                            [basket_xy[0], basket_xy[1], 0.50, 1, 0, 0, 0]
                            if i >= 2
                            else [0.0, 0.0, 0.10, 1, 0, 0, 0]
                        ),
                        "apple": np.array([0.0, 0.0, 0.55 if in_pick else 0.45, 1, 0, 0, 0]),
                        "foot_ground_N": np.array([150.0, 150.0]),
                        "basket_left_N": 10.0 if i == 1 else 0.0,
                        "basket_right_N": 0.0,
                        "basket_table_N": 3.0 if i >= 2 else 0.0,
                        "apple_left_N": 0.0,
                        "apple_right_N": 5.0 if i == 12 else 0.0,
                        "apple_basket_N": 1.0 if i >= 14 else 0.0,
                        "robot_table_N": 0.0,
                        "unexpected_robot_N": 0.0,
                        "basket_on_table": i >= 2,
                        "apple_in_basket": i >= 14,
                    }
                )
            return rows

        ok_arr = {"passed": True, "xy_error_m": 0.0, "yaw_error_deg": 0.0}
        st = {"basket_hand": 0, "apple_hand": 1}
        fail_eval = _evaluate_l9(
            _fake_rows((0.0, 0.22)), ok_arr, ok_arr, st,
            np.array([0.0, 0.0, 0.10]), np.array([0.0, 0.0, 0.45]),
            min_basket_apple_clearance_m=0.26,
        )
        self.assertFalse(fail_eval["checks"]["basket_apple_clearance"])
        self.assertFalse(fail_eval["passed"])
        self.assertAlmostEqual(fail_eval["settled_basket_apple_dist_m"], 0.22, places=6)

        pass_eval = _evaluate_l9(
            _fake_rows((0.0, 0.28)), ok_arr, ok_arr, st,
            np.array([0.0, 0.0, 0.10]), np.array([0.0, 0.0, 0.45]),
            min_basket_apple_clearance_m=0.26,
        )
        self.assertTrue(pass_eval["checks"]["basket_apple_clearance"])
        self.assertTrue(pass_eval["passed"])


if __name__ == "__main__":
    unittest.main()
