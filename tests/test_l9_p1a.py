"""Paired tabletop episodes share a robot state, with two independently moving goals."""

import io
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

if find_spec("osqp") and find_spec("pyarrow"):
    from partymimic.evokeypoint.l9 import p1a
    from partymimic.evokeypoint.l9.p1a_ik import phase_weights
    from partymimic.evokeypoint.l9.tabletop import TABLETOP_MODE, OperationStart
    from partymimic.evokeypoint.l9.vla_export import _export_segment, compute_stage_ids
    from tools.data.verify_l9_p1a import _verify_commands


@unittest.skipUnless(
    find_spec("osqp") and find_spec("pyarrow"), "requires L-9 export extras"
)
class TabletopInterventionTest(unittest.TestCase):
    def test_separated_random_directions_and_reproducibility(self):
        rng = np.random.default_rng(10)
        for _ in range(100):
            a = p1a.sample_delta(rng)
            b = p1a.sample_delta(rng, a)
            for delta in (a, b):
                self.assertLessEqual(0.025, np.linalg.norm(delta))
                self.assertLessEqual(np.linalg.norm(delta), 0.045)
            self.assertLessEqual(
                np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -0.5
            )
        rng1, rng2 = (np.random.default_rng([112, 7]) for _ in range(2))
        np.testing.assert_array_equal(p1a.sample_delta(rng1), p1a.sample_delta(rng2))

    def test_whole_apple_must_fit_on_both_axes(self):
        size = [1.25, 0.79, 0.1]
        self.assertGreater(p1a.edge_gap([0.56, -0.32], size, 0.043), p1a.EDGE_MARGIN)
        for xy in ([0.58, 0], [-0.59, 0.1], [0.2, -0.35], [0, 0.38]):
            self.assertLess(p1a.edge_gap(xy, size, 0.043), p1a.EDGE_MARGIN)
        self.assertLess(p1a.edge_gap([[0, 0], [0.7, 0]], size, 0.043), 0)

    def test_joint_sampling_moves_both_objects_and_separates_siblings(self):
        rng = np.random.default_rng(31)
        for _ in range(100):
            first = p1a.sample_layout(rng)
            second = p1a.sample_layout(rng, first)
            for i, limits in enumerate((p1a.APPLE_RANGE, p1a.BASKET_RANGE)):
                a, b = first[i], second[i]
                for shift in (a, b):
                    self.assertTrue(limits[0] <= np.linalg.norm(shift) <= limits[1])
                self.assertLessEqual(
                    np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -0.5
                )
            self.assertFalse(np.array_equal(first[0], first[1]))

    def test_support_and_clearance_use_both_offsets(self):
        parent = object.__new__(p1a.Parent)
        parent.scene = SimpleNamespace(table_size=[1.0, 0.8, 0.1])
        parent.radius = 0.04
        parent.clearance = 0.26
        parent.local = np.array([[0.0, 0.0], [-0.30, 0.0]])
        parent.basket_bounds = np.array([[-0.46, -0.16], [-0.14, 0.16]])
        self.assertIsNone(parent.geometry(np.array([[0.03, 0], [-0.02, 0]])))
        self.assertEqual(
            parent.geometry(np.array([[-0.03, 0], [0.03, 0]])), "clearance"
        )
        self.assertEqual(
            parent.geometry(np.array([[0.03, 0], [-0.04, 0]])), "basket_edge"
        )
        self.assertEqual(
            parent.geometry(np.array([[0.48, 0], [-0.02, 0]])), "apple_edge"
        )
        with self.assertRaises(ValueError):
            parent.geometry(np.array([[0.03, 0], [0, 0]]))

    def test_first_packet_can_change_and_both_targets_are_reached(self):
        shifts = np.array([[0.036, 0.01, 0.0], [-0.021, 0.009, 0.0]])
        weight = phase_weights(371, 138, 262)
        off = weight @ shifts
        np.testing.assert_array_equal(off[0], 0)
        self.assertGreater(np.linalg.norm(off[10]), 0.0)
        np.testing.assert_array_equal(off[[138, 262]], shifts)
        np.testing.assert_array_equal(off[308:], 0)
        self.assertLess(np.max(np.linalg.norm(np.diff(off, axis=0), axis=1)), 0.002)
        with self.assertRaises(ValueError):
            phase_weights(371, 10, 262)
        base = np.zeros((371, 6, 7))
        cmd = base.copy()
        cmd[:, 3, :3] = off
        cmd[:, 1, 4] = weight[:, 0] * 0.01
        info = {
            "mode": TABLETOP_MODE,
            "apple_grasp_frame": 138,
            "apple_release_frame": 262,
            "target_shifts_cmd_m": shifts,
            "apple_delta_table_xy_m": shifts[0, :2],
            "basket_delta_table_xy_m": shifts[1, :2],
        }
        _verify_commands(cmd, base, info, 3)
        bad = cmd.copy()
        bad[240, 4, 0] += 1e-3
        with self.assertRaises(AssertionError):
            _verify_commands(bad, base, info, 3)
        cmd[262] = base[262]
        with self.assertRaises(ValueError):
            _verify_commands(cmd, base, info, 3)

    def test_coordinated_reach_keeps_support_and_limits_waist(self):
        import mujoco as mj

        from partymimic.evokeypoint.scene import BODY_NAMES
        from partymimic.robot import get_robot

        robot = get_robot("g1mj")
        model = mj.MjModel.from_xml_path(robot.mjcf_path)
        data = mj.MjData(model)
        ids = [model.joint(n).id for n in robot.joint_names]
        scene = SimpleNamespace(
            model=model,
            robot=robot,
            body_ids=np.array([model.body(n).id for n in BODY_NAMES]),
            root_qadr=0,
            q_indices=model.jnt_qposadr[ids],
            v_indices=model.jnt_dofadr[ids],
        )
        # Near the arm's lateral reach limit, a 4 cm shift needs trunk assistance.
        data.qpos[scene.q_indices[-7:]] = [
            -0.992,
            -0.563,
            0.092,
            1.37,
            -0.424,
            0.005,
            -0.77,
        ]
        mj.mj_forward(model, data)
        witness = np.tile(np.r_[data.qpos[:7], data.qpos[scene.q_indices]], (170, 1))
        kp = np.c_[data.xpos[scene.body_ids], data.xquat[scene.body_ids]]
        cmd = np.tile(kp, (170, 1, 1))
        shifts = [[0, -0.04, 0], [-0.01, 0.02, 0]]
        poses, q, info = p1a.retarget_operation(scene, cmd, witness, 40, 110, 1, shifts)
        self.assertGreater(info["arm_only_error_m"][0], p1a.MAX_WRIST_ERROR)
        for name in ("grasp_error_m", "release_error_m"):
            self.assertLessEqual(info[name], p1a.MAX_WRIST_ERROR)
        np.testing.assert_array_equal(poses[:, [0, 4, 5]], cmd[:, [0, 4, 5]])
        np.testing.assert_array_equal(q[[0, -1]], witness[[0, -1]])
        for i, name in enumerate(robot.joint_names, start=7):
            if name in ("waist_yaw_joint", "waist_pitch_joint"):
                change = np.max(np.abs(q[:, i] - witness[:, i]))
                self.assertGreater(change, 0)
                self.assertLessEqual(change, np.deg2rad(3.0) + 1e-10)
            elif name == "waist_roll_joint" or i < 7 + 12:
                np.testing.assert_array_equal(q[:, i], witness[:, i])
        self.assertTrue(p1a._fk_certificate_1d(scene, poses, q)["passed"])

    def test_start_round_trip_contains_history_but_no_future_actions(self):
        state = (np.ones((5, 93)), np.ones((5, 8)), np.arange(29), False)
        start = OperationStart(
            np.arange(128), state, np.ones((6, 7)), np.array([0.0, 1.0])
        )
        buffer = io.BytesIO()
        start.save(buffer)
        buffer.seek(0)
        restored = OperationStart.load(buffer)
        prefix = restored.prefix()
        self.assertEqual(len(prefix.actions), 0)
        self.assertEqual(prefix.forces.shape, (0, 4))
        seen = []
        scene = SimpleNamespace(snapshot=lambda: start.physics, restore=seen.append)
        ctrl = SimpleNamespace(snapshot=lambda: state, restore=seen.append)
        restored.restore(scene, ctrl)
        np.testing.assert_array_equal(seen[0], start.physics)
        for key, expected in zip(seen[1], state, strict=True):
            np.testing.assert_array_equal(key, expected)
        np.testing.assert_array_equal(restored.previous_kp, start.previous_kp)
        cold = OperationStart(
            start.physics, (*state[:3], True), start.previous_kp, start.previous_hand
        )
        with self.assertRaises(ValueError):
            cold.restore(scene, ctrl)

    def test_basket_brush_is_not_a_failed_drop_but_target_motion_is_rejected(self):
        def row():
            return {
                "apple": np.array([0.36, 0, 0.04, 1.0, 0, 0, 0]),
                "basket": np.array([0.0, 0, 0.1, 1.0, 0, 0, 0]),
                "actual": np.array([[0.0, 0, 0.7, 1.0, 0, 0, 0]]),
                "apple_right_N": 0.0,
                "apple_left_N": 0.0,
                "basket_left_N": 0.0,
                "basket_right_N": 0.0,
                "basket_on_table": True,
                "apple_in_basket": False,
                "robot_table_N": 0.0,
                "apple_basket_contact": False,
            }

        rows = [row() for _ in range(200)]
        rows[80]["basket_left_N"] = 2.0
        rows[80]["basket_on_table"] = False
        rows[80]["apple_right_N"] = 2.0
        rows[80]["apple"][2] = 0.2
        for r in rows[120:]:
            r["apple"][:3] = [0.0, 0.0, 0.04]
            r["apple_in_basket"] = True

        def audit():
            return p1a._operation_audit(rows, 1, 60, 110, 0.26)

        self.assertTrue(audit()["passed"])
        rows[80]["basket"][0] = 0.013
        self.assertFalse(audit()["checks"]["basket_target_stable"])
        rows[80]["basket"][0] = 0
        rows[-1]["basket_on_table"] = False
        self.assertFalse(audit()["passed"])

    def test_cut_requires_matching_replay_and_state(self):
        report = {
            "stages": {
                "apple_hand": "right",
                "basket_release_frame": 72,
                "apple_grasp_frame": 240,
                "apple_release_frame": 350,
            },
            "vla_replay": {"start_frame": 100},
            "p1a": {
                "start_frame": 100,
                "same_state": True,
                "parent_episode_index": 3,
                "parent_case": "parent",
                "apple_delta_table_xy_m": [-0.03, 0.012],
            },
        }
        self.assertEqual(_export_segment({}, 480), (0, {}))
        start, meta = _export_segment(report, 480)
        self.assertEqual(
            (start, meta["apple_grasp_frame"], meta["apple_release_frame"]),
            (100, 140, 250),
        )
        for change in (
            {"start_frame": 71},
            {"start_frame": 101},
            {"same_state": False},
        ):
            bad = {**report, "p1a": {**report["p1a"], **change}}
            with self.assertRaises(ValueError):
                _export_segment(bad, 480)

        # A tabletop fork stores only its suffix and must not be sliced twice.
        report["mode"] = TABLETOP_MODE
        report["vla_replay"]["start_frame"] = 0
        report["p1a"].update(
            basket_delta_table_xy_m=[0.03, 0.02],
            target_shifts_cmd_m=[[-0.03, 0.012, 0.0], [0.03, 0.02, 0.0]],
            ik={},
        )
        start, meta = _export_segment(report, 367)
        self.assertEqual(start, 0)
        self.assertEqual(meta["parent_frame"], 100)
        self.assertEqual(meta["apple_release_frame"], 250)
        ids = compute_stage_ids(467, report)[100:]
        self.assertEqual((ids[0], ids[-1]), (4, 5))
        for key in ("apple_delta_table_xy_m", "basket_delta_table_xy_m"):
            single = {**report, "p1a": {**report["p1a"], key: [0, 0]}}
            with self.assertRaisesRegex(ValueError, "both objects"):
                _export_segment(single, 367)
        report["vla_replay"]["start_frame"] = 100
        with self.assertRaises(ValueError):
            _export_segment(report, 367)
