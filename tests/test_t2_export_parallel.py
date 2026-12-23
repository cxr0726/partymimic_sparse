"""Incremental T2 export can resume and publishes only a complete ordered set."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from partymimic.evokeypoint.t2 import export
from partymimic.evokeypoint.t2.replay import ACTION_CONTRACT


def render(run, report, root, index, task_id, onnx):
    video = f"videos/{index}.mp4"
    parquet = f"data/{index}.parquet"
    for path in (root / video, root / parquet):
        path.parent.mkdir()
        path.write_text(run.name)
    return {
        "episode_index": index,
        "tasks": [report["instruction"]],
        "video": video,
        "parquet": parquet,
        "case": run.name,
    }


def metadata(root, name, episodes, tasks, **kwargs):
    (root / "meta").mkdir()
    for e in episodes:
        if (root / e["parquet"]).read_text() != e["case"]:
            raise AssertionError("Metadata did not see the correct episode")
    (root / "meta/summary.json").write_text(json.dumps([root.name, episodes]))
    return {"episodes": episodes}


class IncrementalExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.out, self.onnx = root / "dataset", root / "weights"
        self.onnx.write_bytes(b"model")
        self.runs = [root / "run_a", root / "run_b"]
        for run in self.runs:
            run.mkdir()
            (run / "reference_1d.npz").write_text(run.name)
            (run / "report.json").write_text(
                json.dumps(
                    {
                        "instruction": "move",
                        "accepted": True,
                        "deterministic": True,
                        "replay": {"accepted": True},
                        "reference_certificate": {"passed": True},
                        "vla_replay": {
                            "passed": True,
                            "evaluated": True,
                            "contract": ACTION_CONTRACT,
                            "variants": {
                                k: {"passed": True} for k in ("50_15", "50_20")
                            },
                        },
                    }
                )
            )
        render_patch = patch.object(export, "_episode", side_effect=render)
        meta_patch = patch.object(
            export, "write_sparse5_metadata", side_effect=metadata
        )
        self.render, self.metadata = render_patch.start(), meta_patch.start()
        self.addCleanup(render_patch.stop)
        self.addCleanup(meta_patch.stop)

    def one(self, index):
        return export.export_one(self.runs[index], self.out, index, onnx=self.onnx)

    def finish(self):
        return export.finalize(self.runs, self.out, onnx=self.onnx)

    def test_out_of_order_and_restart(self):
        b = self.one(1)
        self.assertEqual(b, self.one(1))
        self.assertEqual(self.render.call_count, 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.finish()
        self.assertFalse((self.out / "meta").exists())
        a = self.one(0)
        with self.assertRaisesRegex(ValueError, "Different T2 source"):
            export.finalize(self.runs[::-1], self.out, onnx=self.onnx)
        self.metadata.side_effect = RuntimeError("stopped after rendering")
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            self.finish()
        self.assertFalse((self.out / "meta").exists())
        self.metadata.side_effect = metadata
        self.assertEqual(self.finish()["episodes"], [a, b])
        self.assertEqual(self.finish()["episodes"], [a, b])
        info = json.loads((self.out / "meta/summary.json").read_text())
        self.assertEqual(info, [self.out.name, [a, b]])

    def test_incomplete_write_retry_and_damaged_output(self):
        self.render.side_effect = RuntimeError("stopped before completing")
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            self.one(0)
        self.assertFalse((self.out / ".t2/0.json").exists())
        self.render.side_effect = render
        episode = self.one(0)
        self.one(1)
        (self.out / episode["video"]).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Changed T2 export"):
            self.finish()
        self.assertFalse((self.out / "meta").exists())

    def test_resume_rejects_changed_source_or_weights(self):
        self.one(0)
        self.onnx.write_bytes(b"new model")
        with self.assertRaisesRegex(ValueError, "Different T2 source"):
            self.one(0)
        self.onnx.write_bytes(b"model")
        (self.runs[0] / "reference_1d.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Different T2 source"):
            self.one(0)
        self.assertEqual(self.render.call_count, 1)
