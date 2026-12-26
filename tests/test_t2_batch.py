"""Exercise the T2 retry, resume and publication contract without running physics."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from partymimic.evokeypoint.t2 import batch


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for subdir in ("runs", "timings", "renders"):
            (self.root / subdir).mkdir()
        slots = patch.object(batch, "EXTENDED_SLOTS", 2)
        slots.start()
        self.addCleanup(slots.stop)
        skill = patch("partymimic.evokeypoint.t2.demo.load_skill", return_value={})
        skill.start()
        self.addCleanup(skill.stop)

    def collect(
        self, skill, out, *, seed, layout_index, layout_profile, refine_rounds, **rules
    ):
        out.mkdir()
        slot = layout_index % 2
        report = {
            **rules,
            "randomization": {
                "seed": seed,
                "slot": slot,
                "index": layout_index,
                "profile": layout_profile,
                "lateral_strip": 1 - slot,
            },
            "refinement": {"rounds": refine_rounds},
            "accepted": layout_index != 0,
            "trial": {"failures": ["settled"] if layout_index == 0 else []},
        }
        (out / "report.json").write_text(json.dumps(report))
        return report

    def test_failed_trial_survives_restart_and_counts_toward_rate(self):
        with patch(
            "partymimic.evokeypoint.t2.collector.collect", side_effect=self.collect
        ) as collect:
            with self.assertRaisesRegex(RuntimeError, "No accepted"):
                batch.collect_slot(self.root, 42, 0, 1)
            with self.assertRaisesRegex(ValueError, "one success"):
                batch._inventory(self.root, 42)
            one = batch.collect_slot(self.root, 42, 1, 2)
            zero = batch.collect_slot(self.root, 42, 0, 2)
            self.assertEqual(zero.name, "case_0002")
            # Restart at the boundary after renaming a complete run.
            (self.root / "timings/case_0002.json").unlink()
            self.assertEqual(zero, batch.collect_slot(self.root, 42, 0, 2))
            self.assertEqual(collect.call_count, 3)
        self.assertEqual(batch._inventory(self.root, 42)[1], [zero, one])
        with self.assertRaisesRegex(ValueError, "Unexpected configuration"):
            batch._inventory(self.root, 41)
        with patch(
            "partymimic.evokeypoint.t2.export.finalize",
            return_value={"total_frames": 120},
        ):
            report = batch.publish(self.root, self.root / "out", 42)
        self.assertEqual(report["success_rate"], 2 / 3)
        self.assertEqual(report["layout_profile"], "extended")
        self.assertEqual(report["first_try_successes"], 1)
        self.assertEqual(report["failed_cases"], [0])
        self.assertAlmostEqual(report["demo_duration_s"], 2.4)

    def test_missing_attempt_or_duplicate_strip_cannot_publish(self):
        with patch(
            "partymimic.evokeypoint.t2.collector.collect", side_effect=self.collect
        ):
            a = batch.collect_slot(self.root, 42, 0, 2)
            batch.collect_slot(self.root, 42, 1, 2)
        missed = self.root / "runs/case_0000"
        missed.rename(self.root / "omitted")
        with self.assertRaisesRegex(ValueError, "Missing or extra"):
            batch._inventory(self.root, 42)
        (self.root / "omitted").rename(missed)
        report = batch._load(a / "report.json")
        report["randomization"]["lateral_strip"] = 0
        batch._save(a / "report.json", report)
        with self.assertRaisesRegex(ValueError, "one success"):
            batch._inventory(self.root, 42)

    def test_gpu_rejection_resume_and_same_index_cpu_fallback(self):
        attempts = []

        def draw(
            skill, out, *, runtime, cpu_fallback, delivery_gate, approach_mode, **kwargs
        ):
            attempts.append((kwargs["layout_index"], cpu_fallback))
            self.assertEqual(approach_mode, "measured")
            report = self.collect(skill, out, **kwargs)
            report.update(
                approach_mode=approach_mode,
                delivery_gate=delivery_gate,
                search_backend="cpu_onnx" if cpu_fallback else "gpu_pt",
                certification_backend="cpu_onnx",
                accepted=cpu_fallback,
            )
            batch._save(out / "report.json", report)
            return report

        options = {
            "gate": "retained",
            "gpu": True,
            "retry": True,
            "approach_mode": "measured",
        }
        with (
            patch.object(batch, "_runtime", object()),
            patch("partymimic.evokeypoint.t2.collector.collect", side_effect=draw),
        ):
            self.assertFalse(batch._attempt(self.root, 42, 0, **options))
            self.assertTrue(
                (self.root / "gpu_rejected/case_0000/attempt.json").is_file()
            )
            self.assertFalse((self.root / "runs/case_0000").exists())
            # A restart after the GPU rejection must not schedule it twice.
            self.assertFalse(batch._attempt(self.root, 42, 0, **options))
            self.assertTrue(batch._attempt(self.root, 42, 0, True, **options))
        self.assertEqual(attempts, [(0, False), (0, True)])
        row = batch._load(self.root / "timings/case_0000.json")
        self.assertTrue(row["accepted"])
        self.assertFalse(row["gpu_attempt"]["accepted"])
        self.assertEqual(row["search_backend"], "cpu_onnx")
        self.assertEqual(row["gpu_attempt"]["search_backend"], "gpu_pt")
        self.assertAlmostEqual(
            row["elapsed_s"], row["cpu_elapsed_s"] + row["gpu_attempt"]["elapsed_s"]
        )

    def test_slot_uses_default_then_preserves_old_mode_on_retry(self):
        with patch(
            "partymimic.evokeypoint.t2.collector.collect", side_effect=self.collect
        ):
            with self.assertRaises(RuntimeError):
                batch.collect_slot(self.root, 42, 0, 1)
            before = self.root / "runs/case_0000/report.json"
            first = batch._load(before)
            self.assertEqual(first["approach_mode"], "registered")
            batch._save(before, dict(first, approach_mode="measured"))
            after = batch.collect_slot(self.root, 42, 0, 2)
            self.assertEqual(
                batch._load(after / "report.json")["approach_mode"], "measured"
            )

    def test_resume_reuses_legacy_gate_but_rejects_mixed_gates(self):
        with patch(
            "partymimic.evokeypoint.t2.collector.collect", side_effect=self.collect
        ):
            batch.collect_slot(self.root, 42, 0, 2)
            one = batch.collect_slot(self.root, 42, 1, 2)
        for path in self.root.glob("runs/case_*/report.json"):
            legacy = batch._load(path)
            del legacy["approach_mode"], legacy["delivery_gate"]
            batch._save(path, legacy)
        cli = ["batch", "--root", str(self.root), "--seed", "42", "--collect-only"]
        with (
            patch("sys.argv", cli),
            patch.object(batch, "_run", return_value={"exhausted_slots": []}) as run,
        ):
            batch.main()
            self.assertEqual(run.call_args.args[0].delivery_gate, "strict")
            self.assertEqual(run.call_args.args[0].approach_mode, "direct")
        with (
            patch("sys.argv", cli + ["--approach-mode", "measured"]),
            self.assertRaisesRegex(ValueError, "Unexpected configuration"),
        ):
            batch.main()
        with (
            patch("sys.argv", cli + ["--delivery-gate", "retained"]),
            self.assertRaisesRegex(ValueError, "Unexpected configuration"),
        ):
            batch.main()
        old = batch._load(one / "report.json")
        batch._save(one / "report.json", dict(old, delivery_gate="retained"))
        with self.assertRaisesRegex(ValueError, "Unexpected configuration"):
            batch._inventory(self.root, 42)
        batch._save(one / "report.json", dict(old, approach_mode="measured"))
        with self.assertRaisesRegex(ValueError, "Unexpected configuration"):
            batch._inventory(self.root, 42)

    def test_resumes_recorded_approach_across_gpu_and_cpu_directories(self):
        cli = ["batch", "--root", str(self.root), "--seed", "42", "--collect-only"]
        with patch.object(batch, "_run", return_value={"exhausted_slots": []}) as run:
            with patch("sys.argv", cli):
                batch.main()
                self.assertEqual(run.call_args.args[0].approach_mode, "registered")
            with patch("sys.argv", cli + ["--approach-mode", "measured"]):
                batch.main()
                self.assertEqual(run.call_args.args[0].approach_mode, "measured")
            with patch("sys.argv", cli + ["--approach-mode", "adaptive"]):
                batch.main()
                self.assertEqual(run.call_args.args[0].approach_mode, "adaptive")
            pending = self.root / "gpu_rejected/case_0000"
            pending.parent.mkdir()
            rejected = self.collect(
                {},
                pending,
                seed=42,
                layout_index=0,
                layout_profile="extended",
                refine_rounds=2,
            )
            batch._save(
                pending / "report.json", dict(rejected, approach_mode="measured")
            )
            with patch("sys.argv", cli):
                batch.main()
                self.assertEqual(run.call_args.args[0].approach_mode, "measured")
            self.collect(
                {},
                self.root / "runs/case_0001",
                seed=42,
                layout_index=1,
                layout_profile="extended",
                refine_rounds=2,
            )
            with (
                patch("sys.argv", cli),
                self.assertRaisesRegex(ValueError, "Unexpected configuration"),
            ):
                batch.main()

    def test_resume_centered_profile_and_reject_mixed_starts(self):
        cli = ["batch", "--root", str(self.root), "--seed", "42", "--collect-only"]
        with (
            patch.object(batch, "_run", return_value={"exhausted_slots": []}) as run,
            patch(
                "partymimic.evokeypoint.t2.collector.collect", side_effect=self.collect
            ),
        ):
            with patch("sys.argv", cli):
                batch.main()
                self.assertEqual(run.call_args.args[0].layout_profile, "extended")
            self.assertFalse(batch._attempt(self.root, 42, 0, profile="centered"))
            with patch("sys.argv", cli):
                batch.main()
                self.assertEqual(run.call_args.args[0].layout_profile, "centered")
            with (
                patch("sys.argv", cli + ["--layout-profile", "extended"]),
                self.assertRaisesRegex(ValueError, "Unexpected configuration"),
            ):
                batch.main()
            retry = batch.collect_slot(self.root, 42, 0, 2)
            record = batch._load(retry / "report.json")
            self.assertEqual(record["randomization"]["profile"], "centered")
            self.assertTrue(batch._attempt(self.root, 42, 1, profile="extended"))
            with self.assertRaisesRegex(ValueError, "Unexpected configuration"):
                batch._inventory(self.root, 42)

    def test_pilot_finishes_other_slots_then_renders_without_overwriting_summary(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace

        def draw(*args, delivery_gate, approach_mode, **kwargs):
            self.assertEqual(approach_mode, "direct")
            return self.collect(*args, **kwargs)

        options = SimpleNamespace(
            root=self.root,
            out=None,
            seed=42,
            max_attempts=1,
            workers=1,
            render_workers=1,
            sparse5_pt=None,
            collect_only=True,
            delivery_gate="strict",
            approach_mode="direct",
            layout_profile="extended",
        )
        with (
            patch.object(
                batch,
                "ProcessPoolExecutor",
                side_effect=lambda workers, **_: ThreadPoolExecutor(workers),
            ),
            patch.object(
                batch,
                "_effort",
                side_effect=lambda skill, seed, index, **kwargs: -index,
            ),
            patch("partymimic.evokeypoint.t2.collector.collect", side_effect=draw),
            patch.object(batch, "render_slot") as render,
        ):
            stats = batch._run(options, [0, 1])
            self.assertEqual(stats["approach_mode"], "direct")
            self.assertEqual(stats["exhausted_slots"], [0])
            self.assertEqual(stats["accepted_indices"], [1])
            self.assertAlmostEqual(stats["success_rate"], 0.5)
            self.assertFalse((self.root / "summary.json").exists())
            render.assert_not_called()
            options.collect_only = False
            options.out = self.root / "dataset"
            resumed = batch._run(options, [1])
            self.assertEqual(resumed["resumed"], 1)
            render.assert_called_once_with(
                self.root, options.out, 1, self.root / "runs/case_0001"
            )
            self.assertEqual(batch._load(self.root / "collection_summary.json"), stats)
