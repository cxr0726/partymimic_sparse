"""Regression tests for L-9 CPU retries sharing the environment pool."""

import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.data import collect_l9_vla_batch as batch


class BatchScheduleTest(unittest.TestCase):
    def test_resume_cannot_mix_terminal_stance_policies(self):
        with tempfile.TemporaryDirectory() as directory:
            plan_dir = Path(directory)
            run = plan_dir / "stance"
            run.mkdir()
            for enabled in (True, False):
                (run / "report.json").write_text(json.dumps({
                    "settled_delivery": True, "short_delivery_audit": True,
                    "delivery_hold_ticks": 50, "terminal_stance": {"enabled": enabled},
                }))
                with patch.object(batch, "_runtime", SimpleNamespace(predictor=None), create=True):
                    result = batch.run_one_case(
                        {"case": run.name}, plan_dir=plan_dir, data_root=plan_dir,
                        onnx=plan_dir, timeout=60, foot_audit=False,
                        save_rejected_reference=False, settled_delivery=True,
                        terminal_stance_check=not enabled,
                    )
                self.assertEqual(result["reason"], "existing_report_has_different_stance_gate")
                self.assertFalse(result["vla_accepted"])

    def test_resume_rejects_mixing_grasp_scores_or_tail_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            plan_dir = Path(directory)
            run = plan_dir / "legacy"
            run.mkdir()
            (run / "report.json").write_text(json.dumps({
                "settled_delivery": True, "delivery_hold_ticks": 50,
                "delivery_audit_only_ticks": 70, "center_apple_grasp": True,
            }))
            for options, reason in (
                ({}, "existing_report_has_different_delivery_gate"),
                ({"robust_apple_grasp": True, "long_delivery_audit": True}, "existing_report_has_different_grasp_scoring"),
            ):
                with patch.object(batch, "_runtime", SimpleNamespace(predictor=None), create=True):
                    result = batch.run_one_case(
                        {"case": run.name}, plan_dir=plan_dir, data_root=plan_dir,
                        onnx=plan_dir, timeout=60, foot_audit=False,
                        save_rejected_reference=False, settled_delivery=True,
                        center_apple_grasp=True, **options,
                    )
                self.assertEqual(result["reason"], reason)
                self.assertFalse(result["vla_accepted"])

    def test_resume_does_not_count_old_lateral_grasp_as_adaptive(self):
        with tempfile.TemporaryDirectory() as directory:
            plan_dir = Path(directory)
            run = plan_dir / "old-grasp"
            run.mkdir()
            (run / "report.json").write_text(json.dumps({
                "center_apple_grasp": True,
                "apple_grasp_centering": {"selected": True},
            }))
            with patch.object(batch, "_runtime", SimpleNamespace(predictor=None), create=True):
                result = batch.run_one_case(
                    {"case": run.name}, plan_dir=plan_dir, data_root=plan_dir,
                    onnx=plan_dir, timeout=60, foot_audit=False,
                    save_rejected_reference=False, center_apple_grasp=True,
                )
        self.assertTrue(result["resumed"])
        self.assertFalse(result["vla_accepted"])
        self.assertEqual(result["reason"], "existing_report_has_different_apple_centering_method")

    def test_retry_uses_a_free_slot_before_the_search_queue_drains(self):
        rejected = {"case": "rejected"}
        blocked = {"case": "other_active_search"}
        queued = {"case": "next_manifest_case"}
        beyond_target = {"case": "not_needed"}
        args = SimpleNamespace(
            target=3, workers=2, sparse5_pt=None, gpu_cpu_fallback=True,
            timeout=60, foot_audit=False, save_rejected_reference=False,
            basket_arrival_tol_m=0.08, settled_delivery=True, center_apple_grasp=False,
            long_delivery_audit=False, robust_apple_grasp=False, terminal_stance_check=True,
            apple_stage_rollback=False,
            manifest=Path("panel.json"),
        )
        retry_started = threading.Event()
        lock = threading.Lock()
        order = []

        def fake_worker(case, *, plan_dir, cpu_fallback, **kwargs):
            name = case["case"]
            with lock:
                order.append((name, cpu_fallback))
            if case is blocked and not retry_started.wait(5):
                raise AssertionError("CPU retry waited for all searches to drain")
            if cpu_fallback:
                retry_started.set()
            return {
                "case": name,
                "vla_accepted": case is not rejected or cpu_fallback,
                "reason": "probe",
                "wall_time_s": 0.0,
                "run_dir": str(plan_dir / name),
            }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [rejected, blocked, queued, beyond_target]
            effort = {case["case"]: -i for i, case in enumerate(cases)}
            with (
                patch.object(batch, "run_one_case", side_effect=fake_worker),
                patch.object(batch, "ProcessPoolExecutor") as executor,
            ):
                executor.side_effect = lambda max_workers, **kwargs: ThreadPoolExecutor(max_workers)
                result = batch.collect_waves(
                    args, cases, {}, effort, root / "plan_a", root, root, time.monotonic(),
                )
                executor.assert_called_once()
                self.assertEqual(executor.call_args.kwargs["max_workers"], 2)
            summary = json.loads((root / "collection_summary_fallback.json").read_text())

        self.assertEqual(result, 0)
        self.assertEqual(summary["accepted_cases"], [case["case"] for case in cases[:3]])
        self.assertEqual(summary["peak_in_flight_workers"], 2)
        self.assertEqual(summary["gpu_cpu_fallback"]["attempted"], 1)
        self.assertLess(order.index(("rejected", True)), order.index((queued["case"], False)))
        winner = summary["results"][0]
        self.assertFalse(winner["gpu_attempt"]["vla_accepted"])
        self.assertIn("cpu_fallback", winner["run_dir"])
