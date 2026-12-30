"""Check offline contact timing and perturbation-first grasp selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.pick_hold import replay
from partymimic.evokeypoint.pick_hold.closure import (
    ClosureLimits,
    closure_state,
    retime_closure,
    validate_window,
)
from partymimic.evokeypoint.pick_hold.plan import Plan
from partymimic.evokeypoint.pick_hold.replay import robust_rank


class TestClosure(unittest.TestCase):
    def setUp(self):
        n, g = 40, 12
        pose = np.array([0.0, 0, 0, 1, 0, 0, 0])
        cmd = np.tile(pose, (n, 6, 1))
        hand = np.zeros((n, 2))
        hand[g:, 1] = np.minimum(1.0, np.arange(1, n - g + 1) / 10)
        self.plan = Plan(cmd, np.zeros((n, 36)), hand, 3, g, 32, np.zeros(3), pose)
        self.obj = np.tile(pose, (n, 1))
        self.poses = cmd.copy()

    def test_pre_event_window_motion_and_heading(self):
        # Whole body tracks with 35 degrees of world yaw drift. The local
        # wrist has only 5 degrees of the remaining deviation.
        g = self.plan.close
        self.poses[:, 0, 3:] = Rotation.from_euler("z", 35, degrees=True).as_quat(
            scalar_first=True
        )
        self.poses[:, 3, 3:] = Rotation.from_euler("z", 40, degrees=True).as_quat(
            scalar_first=True
        )
        self.obj[g - 4 : g, 0] = [0, 0.003, 0.001, 0.002]
        self.poses[g - 4 : g, 3, 0] = [0, 0.004, 0.003, 0.005]
        self.poses[g:, 3, 0] = self.obj[g:, 0] = 100
        state = closure_state(
            self.plan, self.poses, self.obj, g, apple=True, nominal_close=g
        )
        self.assertAlmostEqual(state["cavity_m"], 0.003)
        self.assertAlmostEqual(state["attitude_deg"], 5.0)
        self.assertAlmostEqual(state["relative_m_s"], 0.05)
        self.assertAlmostEqual(state["shift_m"], 0.003)
        self.assertEqual(ClosureLimits().failures(state), [])
        self.assertEqual(
            ClosureLimits(relative_m_s=0.04, shift_m=0.002).failures(state),
            ["relative_m_s", "shift_m"],
        )

    def test_carton_band_tracks_object_rotation(self):
        self.plan.relative_wrist[:3] = [0.0, 0.0, 0.092]
        self.obj[:, 3:] = Rotation.from_euler("y", np.pi / 2).as_quat(scalar_first=True)
        self.poses[:, 3, 0] = 0.092
        state = closure_state(
            self.plan, self.poses, self.obj, 12, apple=False, nominal_close=12
        )
        self.assertAlmostEqual(state["cavity_m"], 0.0)

    def test_reschedule_uses_only_open_hand_states_and_preserves_ramp(self):
        sim = Mock()
        sim.cache.scene.asset = "apple"
        plan = self.plan
        g = plan.close
        for offset in (2, -1, None):
            with self.subTest(offset=offset):
                self.poses[:, 3, 0] = 0.1
                if offset is not None:
                    self.poses[g + offset - 1, 3, 0] = 0.01

                def run(cmd, hand, *, stop):
                    self.assertIs(cmd, plan.cmd)
                    self.assertEqual(stop, g + 3)
                    self.assertFalse(hand[:stop, 1].any())
                    return SimpleNamespace(
                        rows=[
                            {"actual": self.poses[i], "obj": self.obj[i]}
                            for i in range(stop)
                        ]
                    )

                sim.run.side_effect = run
                candidate = retime_closure(sim, plan, ClosureLimits(cavity_m=0.02), 3)
                if offset is None:
                    self.assertIsNone(candidate)
                    continue
                self.assertEqual(candidate.close, g + offset)
                self.assertIs(candidate.cmd, plan.cmd)
                self.assertIs(candidate.q, plan.q)
                self.assertEqual(np.flatnonzero(candidate.hand[:, 1])[0], g + offset)
                self.assertEqual(np.flatnonzero(plan.hand[:, 1])[0], g)
                np.testing.assert_equal(
                    candidate.hand[g + offset : g + offset + 10], plan.hand[g : g + 10]
                )

    def test_bounds(self):
        for value in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                ClosureLimits(attitude_deg=value)
        limits = ClosureLimits(relative_m_s=0.02)
        validate_window(None, 0)
        validate_window(limits, 9)
        for config, n in (
            (limits, 10),
            (limits, -1),
            (limits, 0.1),
            (None, 3),
            (ClosureLimits(), 1),
        ):
            with self.assertRaises(ValueError):
                validate_window(config, n)

    def test_rank_prioritizes_probes_then_push_then_wrap(self):
        a = {
            "passed_2cm": 4,
            "worst_preclose_shift_m": 0.01,
            "preclose_shift_m": 0.002,
            "four_links": 0.0,
            "three_finger": 1.0,
            "residual": [0, 0, 0],
            "palm_p90_m": 0.01,
            "slip_p90_m": 0.001,
        }
        deep = dict(a, four_links=1.0, palm_p90_m=0.002)
        self.assertLess(robust_rank(deep), robust_rank(a))
        for change in (
            {"passed_2cm": 3, "worst_preclose_shift_m": 0.003},
            {"worst_preclose_shift_m": 0.014},
            {"preclose_shift_m": 0.006},
        ):
            self.assertLess(robust_rank(a), robust_rank({**deep, **change}))

    def test_balanced_rank_prevents_a_shallow_or_slipping_pick(self):
        def score(**changes):
            measurements = {
                "passed_2cm": 4,
                "worst_preclose_shift_m": 0.009,
                "palm_p90_m": 0.007,
                "slip_p90_m": 0.006,
            }
            return replay.balanced_rank({**measurements, **changes}, "can")

        self.assertEqual(score()[1], 0.5)
        self.assertLess(score(), score(worst_preclose_shift_m=0.001, palm_p90_m=0.013))
        self.assertLess(score(), score(worst_preclose_shift_m=0.001, slip_p90_m=0.014))
        self.assertLess(score(), score(passed_2cm=3, palm_p90_m=0.002))
        with self.assertRaises(ValueError):
            replay._select(Mock(), self.plan, 1, robust=True, balanced=True)

    def test_probe_shortcut_and_strict_gate(self):
        sim = Mock()
        sim.cache.controller.future = 10
        sim.cache.scene.asset = "can"

        def propose(scene, base, original, run, rounds, residual):
            run("second", base)

        def measure(scene, plan, trial, **kwargs):
            return {
                "ok": True,
                "preclose_shift_m": 0,
                "four_links": 1,
                "three_finger": 1,
                "palm_p90_m": 0.01,
                "residual": [0, 0, 0],
                "slip_p90_m": 0.003,
            }

        def probes(count, shift):
            return {
                i: {"retained": i < count, "preclose_shift_m": shift} for i in range(4)
            }

        for robust, strict, count, name, ok, calls in (
            (False, False, 4, "source", True, 1),
            (True, False, 4, "second", True, 2),
            (True, False, 3, "second", True, 2),
            (True, True, 3, "second", False, 2),
        ):
            with (
                self.subTest(robust=robust, strict=strict, count=count),
                patch.object(replay, "side_candidates", propose),
                patch.object(replay, "metrics", measure),
                patch.object(
                    replay,
                    "wrist_probes",
                    side_effect=[probes(count, 0.014), probes(count, 0.004)],
                ) as probe,
            ):
                _, _, logs = replay._select(
                    sim, self.plan, 1, robust=robust, require_all=strict
                )
                self.assertEqual(probe.call_count, calls)
                self.assertEqual(logs[-1]["name"], name)
                self.assertEqual(logs[-1]["ok"], ok)
