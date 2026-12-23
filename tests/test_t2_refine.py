"""Causal search, side-grasp residuals and T2 candidate selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from partymimic.evokeypoint.refinement import FrozenTrials, wrist_event_offsets
from partymimic.evokeypoint.t2 import metrics, refine
from partymimic.evokeypoint.t2.grasp_check import DIAGONALS
from partymimic.evokeypoint.t2.plan import Segment


def reference(n=170):
    cmd = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (n, 6, 1))
    cmd[:, 0, 0] = np.arange(n) / 100
    return Segment(cmd, np.zeros((n, 36)), np.zeros((n, 2)))


class _Memory:
    future = 10

    def reset(self):
        self.value = 0.0

    def restore(self, state):
        self.value = float(state)

    def snapshot(self):
        return self.value

    def act(self, packet):
        self.value += packet[-1, 0, 0]
        return self.value

    def step(self, action, hands, *, substep_observer):
        for k in range(4):
            self.value += action + hands[1]
            substep_observer(self, k)


def engine():
    return FrozenTrials(
        _Memory(),
        _Memory(),
        0.0,
        lambda s: [s.value],
        lambda s, loads: {"value": s.value},
    )


class RefinementTest(unittest.TestCase):
    def test_reuse_requires_identical_future_and_hand(self):
        candidate = reference()
        cache = engine()
        cache.run(candidate.cmd, candidate.hand, checkpoints=(39, 40, 41, 50))
        for frame, fork, hand in [
            (50, 40, False),
            (49, 39, False),
            (41, 41, True),
            (14, 0, True),
        ]:
            with self.subTest(frame=frame):
                changed = reference()
                if hand:
                    changed.hand[frame, 1] = 0.4
                else:
                    changed.cmd[frame, 0, 0] += 0.5
                trial = cache.run(changed.cmd, changed.hand)
                fresh = engine().run(changed.cmd, changed.hand)
                self.assertEqual(trial.resumed_at, fork)
                self.assertEqual(trial.rows, fresh.rows)
                np.testing.assert_array_equal(trial.loads, fresh.loads)

    def test_seven_samples_before_close_robust_to_outlier(self):
        rows = []
        for i in range(12):
            actual = reference(1).cmd[0]
            actual[3, :3] = [1.0, -2.0, 1.2]
            actual[3, 3:] = [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
            bottle = np.array([1.005, -1.89, 1.24])
            if i in (0, 1, 2, 3, 10, 11):
                bottle += 10
            rows.append({"actual": actual, "bottle": bottle})
        err = refine._residual(rows, 10, [0.1, 0.0, 0.036])
        np.testing.assert_allclose(err, [0.005, 0.010, 0.004], atol=1e-12)

    def test_wrist_offset_uses_heading_only_and_fades_out(self):
        ref = reference()
        rows = [{"actual": p.copy()} for p in ref.cmd]
        ref.cmd[:, 0, 0] += 5
        ref.cmd[:, 0, 3:] = [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
        offset, info = wrist_event_offsets(
            ref.cmd, rows, 60, 150, 0, 1, [0.02, 0.0, 0.01]
        )
        self.assertEqual(info["start_frame"], 22)
        self.assertFalse(offset[:23].any() or offset[105:].any() or offset[:, 0].any())
        np.testing.assert_allclose(offset[60, 1], [0.0, 0.02, 0.01], atol=1e-12)
        for axis in DIAGONALS.values():
            self.assertAlmostEqual(np.linalg.norm(axis), 1.0)

    def test_contact_after_release_does_not_trigger_carry_rollback(self):
        loads = np.zeros((20, 4, 8))
        loads[4:13, :, metrics.RIGHT] = 4.0
        loads[14:, :, metrics.OUTSIDE] = 3.0
        self.assertFalse(refine._lost_before_open(loads, 4, 13))
        loads[9:, :, metrics.RIGHT] = 0.0
        self.assertTrue(refine._lost_before_open(loads, 4, 13))

    def test_wall_touching_success_is_kept(self):
        # The original accepted task has no wall clearance requirement.
        search = object.__new__(refine.Search)
        search.scene = SimpleNamespace(
            data=SimpleNamespace(
                body=lambda _: SimpleNamespace(xpos=np.zeros(3), xmat=np.eye(3))
            )
        )
        search.release = 95
        search.log = {"delivery": []}
        segment = reference()
        run = SimpleNamespace(rows=[{"bottle": np.array([0.16, 0, 0.25])}] * 170)
        report = {"accepted": True, "failures": [], "lift_frame": 12}
        with (
            patch.object(search, "_delivery_trial", return_value=(run, report, 0, 0)),
            patch.object(refine, "_shift") as edit,
        ):
            index, original, extra = next(search.delivery(segment, 2, 100))
            self.assertIs(original, segment)
            self.assertEqual((index, extra), (0, 0))
            edit.assert_not_called()

    def test_certification_fallback_retains_original_exactly_once(self):
        search = object.__new__(refine.Search)
        base = reference()
        alternative = reference()
        with (
            patch.object(search, "pickup", return_value=alternative),
            patch.object(search, "delivery", return_value=[(2, alternative, 0)]),
        ):
            proposals = list(search.proposals(base, 2, 100))
            self.assertEqual(len(proposals), 2)
            self.assertIs(proposals[-1][1], base)
        with (
            patch.object(search, "pickup", return_value=base),
            patch.object(search, "delivery", return_value=[(0, base, 0)]),
        ):
            self.assertEqual(len(list(search.proposals(base, 2, 100))), 1)

    def test_higher_probe_score_beats_smaller_nominal_residual(self):
        base, alternative = reference(), reference()
        search = object.__new__(refine.Search)
        search.z = 0.0
        search.cavity = np.ones(3)
        search.close = 50
        search.forks = (2, 15, 126, 130)
        search.pick_end = 150
        search.log = {"pickup": []}
        rows = [{"bottle": np.array([0.0, 0.0, 0.12]), "grip": (0.003, 4)}] * 150
        loads = np.zeros((150, 4, 8))
        loads[:, :, metrics.RIGHT] = 1.0
        trial = SimpleNamespace(rows=rows, loads=loads, resumed_at=0)
        search.sim = SimpleNamespace(run=lambda *a, **kw: trial)
        search.scene = None
        with (
            patch.object(refine, "_pickup", return_value=True),
            patch.object(refine, "_shift", return_value=alternative),
            patch.object(
                refine, "_residual", side_effect=[np.full(3, 0.003), np.full(3, 0.004)]
            ),
            patch.object(search, "_probe", side_effect=[3, 4]) as probe,
        ):
            self.assertIs(search.pickup(base, 1), alternative)
            self.assertEqual(probe.call_count, 2)
            self.assertEqual(search.log["pickup_round"], 1)

    def test_missed_landing_corrects_actual_overshoot(self):
        bounds = np.array([[-0.2, -0.3, 0.0], [0.2, 0.3, 0.1]])
        opening = np.array([0.01, -0.02, 0.25])
        result = {
            "failures": ["full_object_containment"],
            "huscale": {"observed_bounds_m": [[0.15, -0.12, 0.0], [0.35, 0.12, 0.1]]},
        }
        np.testing.assert_allclose(
            refine._drop_error(bounds, opening, result), [-0.25, 0]
        )
        result["failures"] = ["settled"]
        np.testing.assert_allclose(
            refine._drop_error(bounds, opening, result), [-0.01, 0.02]
        )
