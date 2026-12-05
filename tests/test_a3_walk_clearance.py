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
