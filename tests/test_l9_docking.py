"""Regression checks for a corrective step planned between frozen replays."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class MeasuredDockingTest(unittest.TestCase):
    def test_two_steps_keep_the_support_foot_fixed(self):
        from partymimic.evokeypoint.l9.docking import measured_docking_steps

        start = np.zeros((6, 7))
        start[:, 3] = 1
        start[:4, 2] = [0.78, 1.05, 0.87, 0.86]
        start[4:, :3] = [[-0.035, 0.12, 0.034], [-0.035, -0.12, 0.034]]
        table = np.array([0.7, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])
        walk, support = measured_docking_steps(
            start, [0.20, 0.0, 0.0], table, [0.8, 0.75, 0.10]
        )
        np.testing.assert_allclose(walk[0], start)
        self.assertAlmostEqual(walk[-1, 0, 0], 0.16)
        self.assertTrue(support[-1].all())
        for leg in range(2):
            self.assertEqual(int((support[:-1, leg] & ~support[1:, leg]).sum()), 1)
            both = support[:-1, leg] & support[1:, leg]
            np.testing.assert_allclose(np.diff(walk[:, 4 + leg, :2], axis=0)[both], 0)
        self.assertIsNone(
            measured_docking_steps(start, [0.015, 0.0, 0.0], table, [0.8, 0.75, 0.10])
        )

    def test_splice_rebases_clock_and_replays_a_baked_wrist_target(self):
        from partymimic.evokeypoint.l9.docking import try_measured_docking

        cmd = np.zeros((32, 6, 7))
        cmd[:, :, 3] = 1.0
        cmd[:, 3, 0] = 0.15
        q = np.zeros((32, 36))
        q[:, 3] = 1.0
        q[:, 0] = 0.12
        measured_q = q[0].copy()
        measured_q[0] = 0.0
        stance = np.ones((len(cmd), 2), dtype=bool)
        hand = np.column_stack((np.arange(len(cmd)), np.zeros(len(cmd))))
        frames = {
            "carry_arrival_frame": 4,
            "basket_release_frame": 8,
            "basket_settle_frame": 12,
            "apple_grasp_frame": 17,
            "apple_release_frame": 26,
        }
        walk = cmd[:3].copy()
        walk[:, :4, 0] += np.array([0.0, 0.07, 0.14])[:, None]

        class IK:
            def solve(self, target, _stance, qpos):
                # The translated source witness must not seed the physical IK.
                np.testing.assert_array_equal(qpos, measured_q)
                witness = np.zeros((len(target), 36))
                witness[:, :7] = target[:, 0]
                return target.copy(), witness

        def join_to_place(plan, plan_stance, target, target_stance):
            together = np.concatenate((plan, target))
            support = np.concatenate((plan_stance, target_stance))
            return together, support, len(plan) - 1, len(plan)

        def blend_seam(_ik, _previous, q_new, fk_new, _qpos0, *, n_blend):
            self.assertEqual(n_blend, 16)
            return fk_new, q_new

        apple_target_x = []

        def audit(candidate, witness, hands, time):
            self.assertEqual(len(candidate), len(witness))
            self.assertEqual(len(candidate), len(hands))
            np.testing.assert_array_equal(candidate[:4], cmd[:4])
            self.assertEqual(time["carry_arrival_frame"], 6)
            self.assertEqual(time["apple_grasp_frame"], 19)
            np.testing.assert_array_equal(hands[4:7], hand[[4, 4, 4]])
            np.testing.assert_array_equal(hands[7:], hand[5:])
            apple_target_x.append(candidate[time["apple_grasp_frame"], 3, 0])
            passed = len(apple_target_x) == 2
            return {
                "task": {
                    "passed": passed,
                    "peak_robot_table_N": 0,
                    "checks": {
                        "basket_on_table": True,
                        "apple_lifted": passed,
                        "apple_in_basket": passed,
                    },
                },
                "arrival": {"passed": True},
                "rows": [{"actual": np.zeros((6, 7))}] * len(candidate),
                "interfoot_peak_N": 0,
                "fk_passed": True,
            }

        with patch(
            "partymimic.evokeypoint.l9.docking.measured_docking_steps",
            return_value=(walk, stance[:3]),
        ):
            result = try_measured_docking(
                ik=IK(),
                qpos0=q[0],
                cmd=cmd,
                witness=q,
                target=cmd,
                stance=stance,
                hand=hand,
                frames=frames,
                arrived_pose=cmd[4],
                arrived_qpos=measured_q,
                dock_goal=[0.14, 0.0, 0.0],
                table=np.zeros(7),
                table_size=[0.8, 0.7, 0.1],
                basket_body=2,
                apple_body=3,
                join_to_place=join_to_place,
                blend_seam=blend_seam,
                audit_candidate=audit,
            )
        self.assertIsNotNone(result)
        self.assertEqual(len(result.cmd), len(result.target))
        self.assertEqual(len(result.cmd), len(result.stance))
        self.assertEqual(result.diagnostics["frames_added"], 2)
        self.assertAlmostEqual(apple_target_x[1] - apple_target_x[0], 0.05)
        np.testing.assert_allclose(
            result.diagnostics["command_seam_translation_xy_m"], [0.12, 0]
        )
        grasp = result.frames["apple_grasp_frame"]
        self.assertAlmostEqual(result.cmd[grasp, 3, 0] - result.target[grasp, 3, 0], 0.12)

    def test_longer_correction_respects_clearance_from_measured_ankles(self):
        from partymimic.evokeypoint.l9.docking import measured_docking_steps

        start = np.zeros((6, 7))
        start[:, 3] = 1.0
        start[:4, 2] = [0.78, 1.05, 0.87, 0.86]
        start[4:, :3] = [[0.04, 0.12, 0.034], [-0.06, -0.12, 0.034]]
        table = np.array([0.62, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])
        walk, _ = measured_docking_steps(
            start, [0.19, 0.0, 0.0], table, [0.8, 0.75, 0.10],
            gain=1.25, max_shift=0.20, clearance=0.075,
        )
        self.assertAlmostEqual(walk[-1, 0, 0], 0.105)

    def test_second_correction_preserves_observed_lookahead_and_rebuilds_operation(self):
        from partymimic.evokeypoint.l9.docking import try_fresh_measured_docking

        def pose(x):
            keys = np.zeros((6, 7))
            keys[:, 3] = 1.0
            keys[:, :3] = [[x, 0, 0.75], [x, 0, 1.0], [x + 0.2, 0.2, 0.9],
                           [x + 0.2, -0.2, 0.9], [x, 0.12, 0.034], [x, -0.12, 0.034]]
            return keys

        frames = {
            "carry_arrival_frame": 12,
            "basket_release_frame": 48,
            "basket_settle_frame": 58,
            "apple_grasp_frame": 88,
            "apple_release_frame": 110,
        }
        operation_start = 42
        future = 10
        cmd = np.repeat(pose(0.0)[None], 120, axis=0)
        cmd[12:, :, 0] += 9  # The archived operation must not enter the new suffix.
        q = np.zeros((120, 36))
        q[:, :7] = cmd[:, 0]
        stance = np.ones((120, 2), dtype=bool)
        hand = np.ones((120, 2))
        operation = np.repeat(pose(0.4)[None], 120 - operation_start, axis=0)
        operation[:, 3, 0] = 0.64
        previews = []
        step_origins = []
        landed = iter((pose(0.0), pose(0.08), pose(0.19), pose(0.19)))

        class IK:
            def solve(self, target, _stance, _qpos, **_kwargs):
                witness = np.zeros((len(target), 36))
                witness[:, :7] = target[:, 0]
                return target.copy(), witness

        def steps(measured, *_args, **_kwargs):
            step_origins.append(measured[0, 0])
            return np.stack((measured, pose(measured[0, 0] + 0.14))), stance[:2]

        def measure(ref, hands, frame, *, through_frame=None):
            measured = next(landed)
            row = {"actual": measured, "qpos": q[0], "foot_ground_N": [100, 100],
                   "apple": pose(0.0)[3], "basket_on_table": False}
            self.assertEqual(len(ref), len(hands))
            previews.append((frame, ref[:frame + future + 1].copy(), row))
            if len(previews) == 4:
                self.assertEqual(through_frame - frame, frames["apple_grasp_frame"] - frames["basket_settle_frame"])
            else:
                self.assertIsNone(through_frame)
            last = frame if through_frame is None else through_frame
            return [row] * (last + 1), True

        def audit(ref, witness, hands, new_frames):
            self.assertEqual(len(ref), len(witness))
            self.assertEqual(len(ref), len(hands))
            self.assertLess(ref[:, :, 0].max(), 1.0)
            rows = [None] * (len(ref) + 1)
            for frame, visible_prefix, row in previews:
                np.testing.assert_array_equal(ref[:len(visible_prefix)], visible_prefix)
                rows[frame] = row
            self.assertEqual(new_frames["carry_arrival_frame"], previews[2][0])
            return {"task": {"passed": True, "peak_robot_table_N": 0}, "rows": rows,
                    "fk_passed": True, "interfoot_peak_N": 0}

        with patch("partymimic.evokeypoint.l9.docking.measured_docking_steps", side_effect=steps):
            result = try_fresh_measured_docking(
                ik=IK(), qpos0=q[0], cmd=cmd, witness=q, target=cmd, stance=stance,
                hand=hand, frames=frames, dock_goal=[0.20, 0, 0],
                dock_stand={"xy_tol": 0.10, "yaw_tol_deg": 12},
                table=[0.8, 0, 0.4, 1, 0, 0, 0], table_size=[0.8, 0.7, 0.10],
                basket_body=3, apple_body=3, operation=operation,
                operation_stance=stance[operation_start:], operation_hand=hand[operation_start:],
                operation_start=operation_start, future=future, measure=measure,
                blend_seam=lambda _ik, _qold, qnew, fk, _qpos, **_kwargs: (fk, qnew),
                audit_candidate=audit, apple_world=pose(0)[3, :3],
                apple_drop_world=pose(0)[3, :3], gain=1.0, max_shift=0.2, clearance=0.075,
            )
        self.assertIsNotNone(result)
        np.testing.assert_allclose(step_origins, [0.0, 0.08])
        self.assertEqual(len(result.diagnostics["measured_landings"]), 2)
        self.assertAlmostEqual(result.target[result.frames["basket_release_frame"], 3, 0], 0.64)


if __name__ == "__main__":
    unittest.main()
