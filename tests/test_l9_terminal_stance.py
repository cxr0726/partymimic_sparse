"""Terminal balance is measured at the recording boundary, across every replay."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np


def observations(count=51):
    return [
        {"actual": np.zeros((6, 7)), "foot_ground_N": np.full(2, 140.0)}
        for _ in range(count)
    ]


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class TerminalStanceTest(unittest.TestCase):
    def test_window_includes_recorded_endpoint_but_excludes_extra_audit(self):
        from partymimic.evokeypoint.l9.terminal_stance import measure_stance

        rows = observations(122)
        rows[0]["foot_ground_N"][:] = 0
        rows[52]["foot_ground_N"][:] = 0
        rows[51]["actual"][4, 0] = 0.020
        rows[51]["foot_ground_N"][0] = 20
        result = measure_stance(rows, 50, 70)
        self.assertTrue(result["passed"])
        self.assertEqual((result["first_frame"], result["last_frame"]), (1, 51))
        rows[51]["actual"][4, 1] = 0.002
        result = measure_stance(rows, 50, 70)
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_violation"], 51)
        self.assertGreater(result["ankle_max_xy_m"][0], 0.02)
        self.assertEqual(result["unloaded_observations"], [0, 0])

    def test_single_foot_excursion_cannot_hide_by_returning_to_start(self):
        from partymimic.evokeypoint.l9.terminal_stance import measure_stance

        rows = observations()
        rows[10]["actual"][5, 1] = -0.021
        rows[7]["foot_ground_N"][0] = 19.99
        result = measure_stance(rows, 50)
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_violation"], 7)
        self.assertEqual(result["unloaded_observations"], [1, 0])
        self.assertEqual(result["ankle_max_xy_m"], [0, 0.021])
        rows[10]["actual"][5, 1] = 0
        rows[7]["foot_ground_N"][0] = np.nan
        self.assertFalse(measure_stance(rows, 50)["passed"])
        with self.assertRaises(ValueError):
            measure_stance(rows[:-1], 50)

    def test_any_deployment_chunk_can_trigger_repair(self):
        from partymimic.evokeypoint.l9.collector import _stance_audit

        rows = observations()

        def chunks(ok=True):
            return {"variants": {
                "50_15": {"terminal_stance": {"passed": True}},
                "50_20": {"terminal_stance": {"passed": ok}},
            }}

        self.assertTrue(_stance_audit(rows, None, None, 0)["passed"])
        self.assertTrue(_stance_audit(rows, chunks(), None, 0)["passed"])
        cpu = rows, {"vla_replay": chunks(False)}
        audit = _stance_audit(rows, chunks(), cpu, 0)
        self.assertTrue(audit["search"]["passed"])
        self.assertFalse(audit["cpu"]["passed"])
        self.assertFalse(audit["passed"])
        self.assertFalse(_stance_audit(rows, chunks(False), None, 0)["passed"])

    def test_recovery_is_bounded_and_never_uses_an_infeasible_pose(self):
        from partymimic.evokeypoint.l9 import collector

        attempts = []
        hand = np.zeros((125, 2))
        with (
            patch.object(collector, "upright_candidate", side_effect=ValueError("IK failed")),
            patch.object(collector, "_replay_packets") as replay,
        ):
            candidate = collector._recover_terminal_stance(
                None, None, None, None, None, None, hand, None, release=15, side=1,
                recorded_ticks=len(hand), measured_feet=None, vla_check=True,
                foot_audit=False, attempts=attempts,
            )
        self.assertIsNone(candidate)
        replay.assert_not_called()
        self.assertEqual([trial["passive_abduction_rad"] for trial in attempts], [0.2, 0.1, 0.0])
        self.assertTrue(all(trial["reason"] == "IK failed" for trial in attempts))
