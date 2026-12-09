"""Regression checks for the selective basket station fallback and its archives."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _write_rollout(
    path, radius, *, accepted, dual, attempts, table_force=0.0, oracle_force=0.0
):
    archive = "reference_1d" if accepted else "rejected_reference_1d"
    report = {
        "accepted": accepted,
        "arrival": {"xy_tolerance_m": radius},
        "attempts": [
            {
                "attempt": index,
                "approach_xy_error_m": error,
                "failed_checks": ["arrived_at_stance"] if stance_failed else [],
            }
            for index, (error, stance_failed) in enumerate(attempts)
        ],
        "vla_replay": {
            "passed": dual,
            "variants": {
                "50_15": {"robot_table_peak_50hz_N": 0.0},
                "50_20": {"robot_table_peak_50hz_N": oracle_force},
            },
        },
        "replay": {
            "checks": {"apple_in_basket": accepted},
            "peak_robot_table_N": table_force,
        },
        archive: f"{archive}.npz",
    }
    np.savez(
        path / report[archive],
        test_selected_radius_m=radius,
        vla_chunk_replay_passed=dual,
    )
    (path / "foot_frames.csv.gz").write_text(str(radius))
    (path / "report.json").write_text(json.dumps(report))
    return report


@unittest.skipUnless(
    all(find_spec(module) for module in ("mujoco", "onnxruntime", "osqp")),
    "requires the humano-a3 extra",
)
class BasketFallbackTest(unittest.TestCase):
    def setUp(self):
        from partymimic.evokeypoint.l9.collector import _collect_with_basket_fallback

        self.collect_with_basket_fallback = _collect_with_basket_fallback

    def test_default_dual_pass_wins_even_with_earlier_border_attempt(self):
        def run(path, *, basket_arrival_tol_m=None):
            self.assertIsNone(basket_arrival_tol_m)
            return _write_rollout(
                path, 0.08, accepted=True, dual=True, attempts=[(0.095, True)]
            )

        with TemporaryDirectory() as directory:
            out = Path(directory)
            report = self.collect_with_basket_fallback(run, out)
            self.assertTrue(report["vla_replay"]["passed"])
            self.assertFalse(report["basket_arrival_fallback"]["attempted"])
            self.assertFalse(report["basket_arrival_fallback"]["selected"])
            self.assertEqual(report["basket_arrival_fallback"]["border_attempts"], [0])
            self.assertEqual(
                {p.name for p in out.iterdir()},
                {"report.json", "reference_1d.npz", "foot_frames.csv.gz"},
            )

    def test_default_failure_requires_basket_stance_failure_inside_border(self):
        def run(path, *, basket_arrival_tol_m=None):
            self.assertIsNone(basket_arrival_tol_m)
            return _write_rollout(
                path, 0.08, accepted=False, dual=False,
                attempts=[(0.08, True), (0.101, True), (0.09, False)],
            )

        with TemporaryDirectory() as directory:
            out = Path(directory)
            report = self.collect_with_basket_fallback(run, out)
            self.assertFalse(report["basket_arrival_fallback"]["attempted"])
            self.assertEqual(report["basket_arrival_fallback"]["border_attempts"], [])
            self.assertFalse(report["accepted"])
            self.assertFalse((out / "reference_1d.npz").exists())

    def test_selected_border_pass_keeps_primary_diagnostics_separate(self):
        calls = []

        def run(path, *, basket_arrival_tol_m=None):
            calls.append(basket_arrival_tol_m)
            if basket_arrival_tol_m is None:
                return _write_rollout(
                    path, 0.08, accepted=False, dual=False, attempts=[(0.10, True)]
                )
            return _write_rollout(
                path, basket_arrival_tol_m, accepted=True, dual=True, attempts=[]
            )

        with TemporaryDirectory() as directory:
            out = Path(directory)
            report = self.collect_with_basket_fallback(run, out)
            self.assertEqual(calls, [None, 0.10])
            self.assertEqual(report["arrival"]["xy_tolerance_m"], 0.10)
            fallback = report["basket_arrival_fallback"]
            self.assertTrue(fallback["attempted"])
            self.assertTrue(fallback["selected"])
            primary_path = out / fallback["primary_report"]
            primary = json.loads(primary_path.read_text())
            self.assertEqual(primary["arrival"]["xy_tolerance_m"], 0.08)
            self.assertFalse(primary["accepted"])
            self.assertFalse((out / "rejected_reference_1d.npz").exists())
            self.assertEqual((out / "foot_frames.csv.gz").read_text(), "0.1")
            self.assertEqual((primary_path.parent / "foot_frames.csv.gz").read_text(), "0.08")
            with np.load(primary_path.parent / primary["rejected_reference_1d"]) as archived:
                self.assertFalse(archived["vla_chunk_replay_passed"])
                self.assertEqual(float(archived["test_selected_radius_m"]), 0.08)
            with np.load(out / report["reference_1d"]) as archived:
                self.assertTrue(archived["vla_chunk_replay_passed"])
                self.assertEqual(float(archived["test_selected_radius_m"]), 0.10)

    def test_fallback_with_missing_dual_pass_or_contact_cannot_replace(self):
        outcomes = [
            {"accepted": True, "dual": False},
            {"accepted": True, "dual": True, "table_force": 1.01},
            {"accepted": True, "dual": True, "oracle_force": 1.01},
        ]
        for alternate in outcomes:
            with self.subTest(alternate=alternate), TemporaryDirectory() as directory:
                out = Path(directory)

                def run(path, *, basket_arrival_tol_m=None):
                    if basket_arrival_tol_m is None:
                        return _write_rollout(
                            path, 0.08, accepted=False, dual=False, attempts=[(0.083, True)]
                        )
                    return _write_rollout(path, basket_arrival_tol_m, attempts=[], **alternate)

                report = self.collect_with_basket_fallback(run, out)
                fallback = report["basket_arrival_fallback"]
                self.assertTrue(fallback["attempted"])
                self.assertFalse(fallback["selected"])
                self.assertFalse(report["accepted"])
                self.assertEqual(report["arrival"]["xy_tolerance_m"], 0.08)
                self.assertFalse((out / "reference_1d.npz").exists())
                self.assertEqual((out / "foot_frames.csv.gz").read_text(), "0.08")
                alternate_report = json.loads((out / fallback["candidate_report"]).read_text())
                self.assertEqual(alternate_report["arrival"]["xy_tolerance_m"], 0.10)
                self.assertNotIn("reference_1d", alternate_report)
                self.assertFalse(any(p.is_dir() for p in out.iterdir()))


if __name__ == "__main__":
    unittest.main()
