"""The acceptance policy can be tested without importing a VLM or touching a GPU."""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.eval import l9_recovery_fm as fm


class WindowTests(unittest.TestCase):
    def test_multiple_interventions_include_even_short_repairs(self):
        starts = fm.block_starts(1200, [(320, 490), (920, 970)])
        self.assertEqual(len(set(starts)), 4)
        self.assertIn(920, starts)
        self.assertEqual(starts[0], 320)
        for t in starts:
            self.assertLessEqual(t + 50, 1200)
            self.assertFalse(any(t < b < t + 50 for b in (490, 920, 970)))

    def test_truncated_and_invalid_inputs_fail_closed(self):
        for spans in ([], [(0, 49)], [(0, 51), (49, 100)], [(40, 101)], [(50, 100)]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                fm.block_starts(100, spans)
        self.assertEqual(fm.block_starts(103, [(50, 103)]), [50, 51, 52, 53])

    def test_only_pre_step_rgb_at_complete_starts_is_sampled(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            pose = np.zeros((120, 6, 7))
            pose[:, :, 3] = 1
            np.savez(
                path / "trajectory.npz",
                cmd=pose,
                hands=np.zeros((120, 2)),
                measured=pose,
                proprio=np.zeros((120, 46)),
            )
            rgb = np.lib.format.open_memmap(
                path / "rgb.npy", mode="w+", dtype="uint8", shape=(120, 360, 640, 3)
            )
            rgb[:, 0, 0, 0] = np.arange(120)
            segment = {"stage_id": "apple", "takeover_t": 10, "handback_t": 70}
            data, ticks, phase = fm.recovery_data(path, {"segments": [segment]})
            self.assertEqual(phase, "apple")
            np.testing.assert_array_equal(ticks, data["rgb"][:, 0, 0, 0])

            cached = path / "frames.npz"
            np.savez(cached, ticks=ticks, frames=data["rgb"])
            state, ids, stage = fm.recovery_data(path, {"segments": [segment]}, cached)
            np.testing.assert_array_equal(state["rgb"], data["rgb"])
            self.assertEqual((ids, stage), (ticks, phase))
            np.savez(cached, ticks=ticks[::-1], frames=data["rgb"])
            with self.assertRaisesRegex(ValueError, "Cached FM ticks"):
                fm.recovery_data(path, {"segments": [segment]}, cached)

    def test_insufficient_calibration_has_no_q95(self):
        self.assertIsNone(fm.cutoff([0.1] * 19))
        self.assertIsNone(fm.cutoff([0.1] * 19 + [float("nan")]))
        self.assertAlmostEqual(fm.cutoff(list(range(20))), 18.05)


class GateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ckpt = self.root / "ckpt"
        self.bundle = self.ckpt / "data_bundle"
        self.stats = self.bundle / "stats" / "p0.json"
        self.stats.parent.mkdir(parents=True)
        (self.bundle / "train").mkdir()
        indices = list(range(20))
        self.stats.write_text(
            json.dumps({"dataset_name": "p0", "training_episodes": {"p0": indices}})
        )
        self.digest = hashlib.sha256(self.stats.read_bytes()).hexdigest()
        self.items = [
            {
                "case": f"a{i}",
                "episode_index": i,
                "tasks": ["task"],
                "vla_50_15_passed": True,
                "vla_50_20_passed": True,
            }
            for i in indices
        ]
        self.write_train(self.items)
        manifest = {
            "validation_parents": ["held"],
            "datasets": {"p0": {"train": indices, "validation": [20]}},
        }
        (self.bundle / "manifest.json").write_text(json.dumps(manifest))
        self.train_config = self.ckpt / "training_config.json"
        self.train_config.write_text(json.dumps({"freeze_vlm": True}))

    def write_train(self, items):
        meta = {"dataset_name": "p0", "datalist": items, "fps": 50, "embodiment_id": 1}
        (self.bundle / "train" / self.stats.name).write_text(json.dumps(meta))

    def test_frozen_reference_reuse(self):
        scores = [{"case": f"a{i}", "fm_loss_score": i} for i in range(20)]
        r = {
            "model": str(self.ckpt),
            "stats_sha256": self.digest,
            "seed": 6,
            "k": fm.BLOCKS,
            "noise_samples": fm.SAMPLES,
            "calibration": {"apple": {"references": scores, "q95": -1}},
        }
        result = fm.reference_scores(r, self.ckpt, self.digest, 6, self.items)
        self.assertAlmostEqual(result["apple"]["q95"], 18.05)
        with self.assertRaises(ValueError):
            fm.reference_scores(r, self.ckpt, self.digest, 6, self.items[::-1])
        with self.assertRaises(ValueError):
            fm.reference_scores(r, self.ckpt, "changed", 6, self.items)

    def test_bad_training_split_rejected(self):
        self.items[1]["case"] = "held"
        self.write_train(self.items)
        with self.assertRaisesRegex(ValueError, "held-out"):
            fm.reference_meta(self.bundle, self.stats)

    def test_fm_outlier_stays_in_pool_but_never_bypasses_p0_or_split(self):
        paths = []
        for case in ("good", "outlier", "held", "test", "failed", "mismatch"):
            path = self.root / case
            path.mkdir()
            md = {
                "case": case,
                "split": "test" if case == "test" else "train",
                "takeover_t": 5,
                "handback_t": 80,
                "p0_passed": case != "failed",
                "stats_sha256": self.digest if case != "mismatch" else "incorrect",
            }
            (path / "metadata.json").write_text(json.dumps(md))
            (path / "trajectory.npz").write_bytes(b"test")
            paths.append(path)
        out = self.root / "out"
        argv = [
            "score",
            "--production",
            "--model",
            self.ckpt,
            "--out",
            out,
            "--data-root",
            self.root,
            *paths,
        ]
        with (
            patch.object(sys, "argv", list(map(str, argv))),
            patch.object(fm, "FrozenFlow") as cls,
            patch.object(fm, "training_reference", return_value=("ref", [])) as ref,
            patch.object(
                fm,
                "recovery_data",
                side_effect=lambda p, _: (
                    {"name": p.name, "rgb": np.zeros(1)},
                    [],
                    "apple",
                ),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cls.return_value.score.side_effect = lambda label, *_: {
                "fm_loss_score": 1
                if isinstance(label, dict) and label["name"] == "outlier"
                else 0.1
            }
            fm.main()
            self.assertEqual(ref.call_count, 20)
            report = fm.read_json(out / "fm_report.json")
            self.assertEqual(report["calibration"]["apple"]["q95"], 0.1)
            self.assertEqual(
                [r["case"] for r in fm.read_json(out / "D_corr.json")["datalist"]],
                ["good", "outlier"],
            )
            self.assertTrue(report["candidates"][1]["fm_above_q95"])
            self.assertEqual(cls.return_value.score.call_count, 24)
            self.train_config.write_text(json.dumps({"freeze_vlm": False}))
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                fm.main()


if __name__ == "__main__":
    unittest.main()
