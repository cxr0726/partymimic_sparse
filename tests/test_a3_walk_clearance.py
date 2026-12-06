import unittest
from importlib.util import find_spec

import numpy as np
from scipy.spatial.transform import Rotation


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class WalkClearanceTest(unittest.TestCase):
    def test_sagittal_start_uses_stagger_and_a_rotation_invariant_tie_break(self):
        from partymimic.evokeypoint.walking import _walk_leg

        for heading in (0.0, 1.79, -2.31):
            spin = Rotation.from_euler("z", heading)
            for left_x, expected in ((0.0, 1), (-0.04, 0), (0.04, 1)):
                with self.subTest(heading=heading, left_x=left_x):
                    start = np.zeros((6, 7))
                    start[:, 3:] = spin.as_quat(scalar_first=True)
                    start[4:, :3] = spin.apply(
                        [[left_x, 0.12, 0.035], [0.0, -0.12, 0.035]]
                    )
                    delta = spin.apply([0.42, 0.0, 0.0])[:2]
                    _, support = _walk_leg(start, delta, 0)
                    first = np.flatnonzero(~support.all(axis=1))[0]
                    self.assertFalse(support[first, expected])

    def test_midrange_approach_passes_the_support_foot_before_docking(self):
        from partymimic.evokeypoint.walking import _yaw, planar_approach

        start = np.zeros((6, 7))
        start[:, 3] = 1
        start[0, 2] = 0.76
        start[4:, :3] = [[-0.09, 0.12, 0.035], [-0.01, -0.12, 0.035]]
        # The approach runs slightly right; the operation needs a left-facing
        # station. Leading with the trailing (left) foot avoids step-to shuffling,
        # and each step advances forward along its own local curve heading.
        stand = {"xy": [0.86, -0.1], "yaw": np.deg2rad(26)}
        anchor = np.array([0, 0, 0, 1, 0, 0, 0])
        walk, support, goal = planar_approach(start, stand, anchor)
        frames, sides = np.nonzero(~support[:-1] & support[1:])
        self.assertEqual(sides[0], 0)
        self.assertLessEqual(len(frames), 6)
        local_advances = []
        for f, side in zip(frames[:-1], sides[:-1], strict=True):
            yaw = _yaw(walk[f + 1, 4 + side])
            fwd = np.array([np.cos(yaw), np.sin(yaw)])
            step = walk[f + 1, 4 + side, :2] - walk[f + 1, 5 - side, :2]
            local_advances.append(float(step @ fwd))
        self.assertGreater(min(local_advances), 0.10)
        np.testing.assert_allclose(walk[-1, 0, :2], stand["xy"])
        self.assertTrue(support[-1].all())

    def test_forward_walk_uses_longer_smooth_swings_before_collecting_at_goal(self):
        from partymimic.evokeypoint.walking import _walk_leg

        start = np.zeros((6, 7))
        start[:, 3] = 1
        start[0, 2] = 0.76
        start[4:, :3] = [[-0.035, 0.15, 0.035], [-0.035, -0.15, 0.035]]
        walk, support = _walk_leg(start, np.array([1.46, 0.0]), 0.0, stance_width=0.30)
        contacts = []
        for side in range(2):
            liftoffs = np.flatnonzero(support[:-1, side] & ~support[1:, side])
            landings = np.flatnonzero(~support[:-1, side] & support[1:, side]) + 1
            for lo, hi in zip(liftoffs, landings, strict=True):
                foot = walk[lo : hi + 1, 4 + side, :3]
                step = foot[-1, 0] - walk[hi, 5 - side, 0]
                contacts.append((hi, step, hi - lo, foot[-1, 0] - foot[0, 0]))
                self.assertGreater(foot[:, 2].max() - foot[0, 2], 0.043)
            pinned = support[:-1, side] & support[1:, side]
            np.testing.assert_allclose(
                np.diff(walk[:, 4 + side], axis=0)[pinned], 0, atol=1e-12
            )
        contacts.sort()
        _, advance, duration, travel = np.asarray(contacts).T
        self.assertGreater(np.median(advance[:3]), 0.23)
        self.assertLess(advance[-2], 0.18)
        self.assertAlmostEqual(advance[-1], 0.0)
        self.assertGreater(duration[np.argmax(travel)], duration[-1])
        np.testing.assert_allclose(walk[-1, 0, :2], [1.46, 0])

    def test_carton_clearance_retry_only_retracts_the_open_active_wrist(self):
        from partymimic.evokeypoint.walking import (
            APPROACH_WRIST_CLEARANCE_M,
            retract_approach_wrist,
        )

        walk = np.zeros((60, 6, 7))
        walk[:, 3, 0] = -0.20
        walk[:, 0, 0] = -0.50
        walk[30, 3, 0] = 0.0  # directly over the carton, withdraw toward pelvis
        walk[35:, 3, 0] = -0.50
        before = walk.copy()
        delta = retract_approach_wrist(walk, np.zeros(2))
        self.assertAlmostEqual(delta, APPROACH_WRIST_CLEARANCE_M)
        np.testing.assert_array_equal(walk[0], before[0])
        np.testing.assert_array_equal(
            walk[:, [0, 1, 2, 4, 5]], before[:, [0, 1, 2, 4, 5]]
        )
        np.testing.assert_array_equal(walk[:, 3, 2:], before[:, 3, 2:])
        np.testing.assert_array_equal(walk[35:], before[35:])
        np.testing.assert_allclose(walk[20:35, 3, 0], -APPROACH_WRIST_CLEARANCE_M)

    def test_oblique_station_reduces_last_advancing_footfall(self):
        from partymimic.evokeypoint.walking import _forward_progress

        distance = 0.90
        straight = _forward_progress(distance)
        oblique = _forward_progress(distance, oblique_docking=True)
        self.assertGreater(len(oblique), len(straight))
        self.assertLess(distance * (1 - oblique[-3]), 0.12)
        self.assertGreater(distance * (1 - straight[-3]), 0.15)
        np.testing.assert_array_equal(oblique[-2:], [1, 1])

    def test_terminal_loaded_cadence_uses_the_distance_each_foot_travels(self):
        from partymimic.evokeypoint.walking import _forward_progress, _swing_schedule

        start = np.zeros((6, 7))
        goal = start.copy()
        distance = 0.852
        goal[:, 0] += distance
        progress = _forward_progress(distance)
        offsets = np.zeros((len(progress), 2))
        for loaded in (False, True):
            ticks = _swing_schedule(start, goal, progress, offsets, 0, loaded)
            positions = np.r_[0, 0, distance * progress]
            travel = positions[2:] - positions[:-2]
            if loaded:
                np.testing.assert_array_less(
                    travel[-2:] / ((np.array(ticks[-2:]) - 6) / 50),
                    [0.780001, 0.320001],
                )
            else:
                self.assertEqual(ticks[-1], 26)

    def test_pivot_and_loaded_cruise_restore_the_carry_posture_at_both_ends(self):
        from partymimic.evokeypoint.walking import _walk_leg

        start = np.zeros((6, 7))
        start[:, 3] = 1
        start[0, 2] = 0.77
        start[0, 3:] = Rotation.from_euler("xyz", [3, 6, 0], degrees=True).as_quat(
            scalar_first=True
        )
        start[3, :3] = [0.26, -0.18, 0.81]
        start[4:, :3] = [[-0.035, 0.15, 0.035], [-0.035, -0.15, 0.035]]
        pivot, _ = _walk_leg(start, np.zeros(2), np.pi / 2, stance_width=0.30)
        np.testing.assert_allclose(pivot[[0, -1], 0, 2], start[0, 2])
        self.assertAlmostEqual(pivot[:, 0, 2].min(), 0.755)
        cruise, _ = _walk_leg(
            pivot[-1], np.array([0.0, 1.46]), 0.0, stance_width=0.30, loaded=True
        )
        angles = Rotation.from_quat(cruise[:, 0, 3:], scalar_first=True).as_euler(
            "xyz", degrees=True
        )
        np.testing.assert_allclose(angles[[0, -1]], [[3, 6, 90]] * 2, atol=1e-9)
        np.testing.assert_allclose(angles[len(angles) // 2], [0, 0, 90], atol=1e-9)
        grip_offset = cruise[:, 3, :3] - cruise[:, 0, :3]
        np.testing.assert_allclose(grip_offset - grip_offset[0], 0, atol=1e-9)

    def test_turn_lands_around_planted_foot_and_unwinds_splayed_toes(self):
        from partymimic.evokeypoint.walking import (
            _angle_difference,
            _landing_geometry,
            _landing_progress,
            _walk_leg,
            _yaw,
        )

        start = np.zeros((6, 7))
        start[:, 3] = 1
        start[0, 2] = 0.76
        start[4:, :3] = [[-0.04, 0.13, 0.035], [-0.03, -0.13, 0.035]]
        start[4:, 3:] = Rotation.from_euler("z", [[14], [-44]], degrees=True).as_quat(
            scalar_first=True
        )
        for turn in (np.pi / 2, -np.pi / 2):
            with self.subTest(turn=turn):
                walk, support = _walk_leg(start, np.zeros(2), turn, stance_width=0.30)
                first = int(turn < 0)
                swings = np.flatnonzero(~support[:, first])
                other_swings = np.flatnonzero(~support[:, 1 - first])
                self.assertLess(swings[0], other_swings[0])
                np.testing.assert_allclose(walk[0], start)
                goal = walk[-1]
                for side in range(2):
                    toe = _angle_difference(_yaw(goal[4 + side]), _yaw(goal[0]))
                    self.assertLessEqual(abs(np.rad2deg(toe)), 6.0 + 1e-10)
                progress, offsets = _landing_geometry(
                    start, goal, turn, _landing_progress(0, turn), first
                )
                feet = start[4:, :2].copy()
                for k, (u, correction) in enumerate(
                    zip(progress, offsets, strict=True)
                ):
                    side = (first + k) % 2
                    feet[side] = (
                        (1 - u) * start[4 + side, :2]
                        + u * goal[4 + side, :2]
                        + correction
                    )
                    left = np.array([-np.sin(turn * u), np.cos(turn * u)])
                    self.assertGreaterEqual((feet[0] - feet[1]) @ left, 0.26 - 1e-10)
                np.testing.assert_allclose(feet, goal[4:, :2], atol=1e-10)

    def test_loaded_pivot_limits_lateral_sway_without_straightening_the_pickup(self):
        from partymimic.evokeypoint.carry import LOADED_TURN_STANCE_WIDTH
        from partymimic.evokeypoint.walking import _walk_leg

        start = np.zeros((6, 7))
        start[:, 3] = 1
        start[0, 2] = 0.76
        start[0, 3:] = Rotation.from_euler("y", 17, degrees=True).as_quat(
            scalar_first=True
        )
        start[3, :3] = [0.34, -0.18, 0.81]
        start[4:, :3] = [[-0.035, 0.12, 0.04], [-0.035, -0.12, 0.04]]
        for turn in (-1.2, 1.2):
            with self.subTest(turn=turn):
                walk, support = _walk_leg(
                    start,
                    np.zeros(2),
                    turn,
                    stance_width=LOADED_TURN_STANCE_WIDTH,
                    loaded=True,
                )
                angles = Rotation.from_quat(walk[:, 0, 3:], scalar_first=True).as_euler(
                    "xyz"
                )
                left = np.column_stack((-np.sin(angles[:, 2]), np.cos(angles[:, 2])))
                center = walk[:, 4:, :2].mean(axis=1)
                lateral = np.sum((walk[:, 0, :2] - center) * left, axis=1)
                self.assertLess(np.ptp(lateral), 0.10)
                np.testing.assert_allclose(angles[:, 1], np.deg2rad(17))
                np.testing.assert_allclose(walk[:, 3, 2], start[3, 2])
                self.assertTrue(support.any(axis=1).all())
                for side in (0, 1):
                    planted = support[:-1, side] & support[1:, side]
                    ankle_change = np.diff(walk[:, 4 + side, :3], axis=0)
                    np.testing.assert_allclose(ankle_change[planted], 0, atol=1e-12)

    def test_narrow_pivot_opens_about_feet_on_each_turn_direction(self):
        from partymimic.evokeypoint.walking import _walk_leg, _yaw

        for sign in (-1, 1):
            with self.subTest(turn_sign=sign):
                start = np.zeros((6, 7))
                start[:, 3] = 1
                start[0, 2] = 0.77
                # At departure both ankles lie on the same side of the pelvis.
                start[4:, :3] = [
                    [0.05, 0.063 + sign * 0.075, 0.035],
                    [-0.04, -0.063 + sign * 0.075, 0.035],
                ]
                turn = sign * np.deg2rad(77)
                walk, support = _walk_leg(start, np.zeros(2), turn, stance_width=0.30)
                side = int(sign < 0)
                frame = np.flatnonzero(~support[:-1, side] & support[1:, side])[0] + 1
                step_yaw = _yaw(walk[frame, 4 + side])
                left = np.array([-np.sin(step_yaw), np.cos(step_yaw)])
                # First landing opens cleanly outward from the planted foot.
                self.assertGreaterEqual(
                    sign * ((walk[frame, 4 + side, :2] - start[5 - side, :2]) @ left),
                    0.18 - 1e-9,
                )
                np.testing.assert_allclose(
                    walk[: frame + 1, 5 - side] - start[5 - side], 0, atol=1e-12
                )

    def test_pivot_uses_bisector_yaw_and_compact_step_count(self):
        from partymimic.evokeypoint.walking import _angle_difference, _walk_leg, _yaw

        start = np.zeros((6, 7))
        start[:, 3] = 1
        start[0, 2] = 0.77
        start[4:, :3] = [[-0.035, 0.12, 0.035], [-0.035, -0.12, 0.035]]
        turn = np.deg2rad(108)
        walk, support = _walk_leg(start, np.zeros(2), turn, stance_width=0.24, loaded=True)
        # 108 deg at 0.48 rad/step needs 5 steps (odd count supported), not 10.
        lift_offs = support[:-1] & ~support[1:]
        self.assertEqual(int(lift_offs.sum()), 5)
        # During double-support transfer frames, pelvis yaw stays constant.
        double = support[:-1].all(axis=1) & support[1:].all(axis=1)
        yaws = np.array([_yaw(p) for p in walk[:, 0]])
        np.testing.assert_allclose(np.diff(yaws)[double], 0.0, atol=1e-10)
        # At every touchdown, pelvis yaw equals the bisector of both foot yaws.
        touchdowns = np.flatnonzero((~support[:-1] & support[1:]).any(axis=1)) + 1
        for f in touchdowns:
            bisector = 0.5 * (_yaw(walk[f, 4]) + _yaw(walk[f, 5]))
            self.assertAlmostEqual(_angle_difference(yaws[f], bisector), 0.0, places=9)
        # C2 zero initial/final velocity & acceleration (quintic entry step < 1 mm).
        np.testing.assert_allclose(walk[1, 0, :2] - walk[0, 0, :2], 0.0, atol=1e-3)
        np.testing.assert_allclose(walk[-1, 0, :2] - walk[-2, 0, :2], 0.0, atol=1e-12)
