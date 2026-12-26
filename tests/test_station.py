"""Task-independent flat-ground station search and command continuity."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.station import (
    Segment,
    StationPrefix,
    combine,
    level_feet,
    search_station,
    update_station,
)


def poses():
    return np.tile([0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0], (6, 1))


def segment(values):
    cmd = np.repeat(poses()[None], len(values), axis=0)
    cmd[:, 0, 0] = values
    return Segment(cmd, np.zeros((len(values), 36)), np.zeros((len(values), 2)))


class StationTest(unittest.TestCase):
    def test_level_initial_reference_keeps_heights_yaws_and_physical_input(self):
        physical = poses()
        physical[4:, :3] = [[0.4, -0.1, 0.035], [0.3, 0.1, 0.034]]
        physical[4:, 3:] = Rotation.from_euler(
            "xyz", [[0.1, 0.02, -2.7], [-0.1, -0.06, 1.25]]
        ).as_quat(scalar_first=True)
        original = physical.copy()
        targets = level_feet(physical)
        np.testing.assert_array_equal(physical, original)
        np.testing.assert_array_equal(targets[:4], original[:4])
        np.testing.assert_array_equal(targets[:, :3], original[:, :3])
        angles = Rotation.from_quat(targets[4:, 3:], scalar_first=True).as_euler("xyz")
        np.testing.assert_allclose(angles, [[0, 0, -2.7], [0, 0, 1.25]], atol=1e-12)

    def test_station_update_has_step_and_total_limits(self):
        shift = np.zeros(2)
        for expected in (0.15, 0.30, 0.33, 0.33):
            shift = update_station(
                shift, np.array([3.0, 4.0]), tolerance=0.045, limit=0.33
            )
            self.assertAlmostEqual(np.linalg.norm(shift), expected)
        np.testing.assert_array_equal(
            update_station(shift, np.array([0.0, 0.045]), tolerance=0.045, limit=0.33),
            shift,
        )

    def test_retry_replays_lookahead_and_selects_best_not_last(self):
        state = SimpleNamespace(qpos=np.zeros(36))
        scene = Mock(data=state)
        ctrl = Mock(future=2)
        scene.snapshot.side_effect = lambda: state.qpos.copy()
        scene.restore.side_effect = lambda s: np.copyto(state.qpos, s)
        trace = []
        ctrl.act.side_effect = lambda w: trace.append(w[:, 0, 0].tolist())

        def step(*_):
            state.qpos[0] += 1.0

        scene.step.side_effect = step
        points = [poses(), poses()]
        points[0][0, 0], points[1][0, 0] = 0.07, 0.12
        scene.keypoints.side_effect = points
        walks = [segment([6, 7, 8]), segment([9, 10, 11])]
        plan = Mock(side_effect=[(walks[0], 0.0), (walks[1], 0.2)])
        best, _, qpos, log = search_station(
            scene,
            ctrl,
            plan,
            np.zeros(2),
            0.0,
            tolerance=0.03,
            limit=0.33,
            max_updates=1,
            prefix=segment([1, 2, 3, 4, 5]),
        )
        self.assertIs(best, walks[0])
        self.assertEqual(log["selected_station"], 0)
        self.assertEqual(qpos[0], 8.0)
        self.assertEqual(state.qpos[0], 0.0)
        self.assertEqual(trace[:3], [[1, 2, 3], [2, 3, 4], [3, 4, 5]])
        self.assertEqual(trace[3:5], [[4, 5, 6], [5, 6, 7]])
        self.assertEqual(trace[8:10], [[4, 5, 9], [5, 9, 10]])
        self.assertEqual(trace[-1], [11, 11, 11])
        self.assertEqual(ctrl.restore.call_count, 2)
        self.assertEqual(ctrl.reset.call_count, 2)

    def test_failed_plan_restores_initial_before_returning_to_pool(self):
        scene, ctrl = Mock(), Mock()
        initial = scene.snapshot.return_value
        with self.assertRaisesRegex(RuntimeError, "IK"):
            search_station(
                scene,
                ctrl,
                Mock(side_effect=RuntimeError("IK")),
                np.zeros(2),
                0.0,
                tolerance=0.04,
                limit=0.33,
            )
        scene.restore.assert_called_with(initial)
        self.assertEqual(ctrl.reset.call_count, 2)

    def test_reuse_selected_station_only_before_lookahead_crosses_handoff(self):
        scene, ctrl = Mock(), Mock(future=2)
        qpos = np.zeros(36)
        scene.data.qpos = qpos
        scene.snapshot.side_effect = qpos.copy
        scene.restore.side_effect = lambda state: np.copyto(qpos, state)
        ctrl.snapshot.side_effect = lambda: ctrl.memory
        ctrl.restore.side_effect = lambda x: setattr(ctrl, "memory", x)
        ctrl.reset.side_effect = lambda: setattr(ctrl, "memory", 0)

        def action(window):
            ctrl.memory += window[-1, 0, 0]
            return ctrl.memory

        def step(a, hand):
            qpos[0] += a + hand[0]

        ctrl.act.side_effect = action
        scene.step.side_effect = step
        good, worse = poses(), poses()
        good[0, 0], worse[0, 0] = 0.05, 0.10
        scene.keypoints.side_effect = [good, worse] + [poses()] * 6
        reuse = StationPrefix(scene, ctrl)
        approach = segment([1, 2, 3, 4, 5])
        kwargs = {"tolerance": 0.01, "limit": 0.15, "max_updates": 1}
        search_station(
            scene,
            ctrl,
            Mock(side_effect=[(approach, 0), (segment([9] * 5), 0)]),
            np.zeros(2),
            0,
            reuse=reuse,
            **kwargs,
        )

        def trial(prefix, cache):
            _, _, terminal, info = search_station(
                scene,
                ctrl,
                lambda _: (segment([9, 8, 7]), 0),
                np.zeros(2),
                0,
                prefix=prefix,
                reuse=cache,
                **kwargs,
            )
            return terminal[0], info["reused_prefix_ticks"]

        for mutation, expected in (("new_suffix", 3), ("future_pose", 0), ("hand", 0)):
            prefix = combine(approach, segment([6, 7, 8]))
            if mutation == "future_pose":
                prefix.cmd[4, 0, 0] += 1
            if mutation == "hand":
                prefix.hand[2, 0] += 1
            actual, n = trial(prefix, reuse)
            self.assertEqual(n, expected)
            self.assertEqual(actual, trial(prefix, None)[0])
            self.assertEqual(qpos[0], 0)
