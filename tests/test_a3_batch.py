import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from partymimic.evokeypoint.batch import run_batch


@unittest.skipUnless(
    find_spec("onnxruntime") and find_spec("osqp"), "requires the humano-a3 extra"
)
class A3BatchTest(unittest.TestCase):
    def test_report_only_and_explicit_trajectory_index(self):
        def fake_collect(
            skill, onnx, assets, directory, *, seed, save_trajectory, **options
        ):
            directory.mkdir()
            accepted = seed == 1
            result = {
                "accepted": accepted,
                "replay": {"checks": {"carry_to_release": accepted}},
                "deterministic": True,
            }
            (directory / "report.json").write_text(json.dumps(result))
            if save_trajectory:
                (directory / ("clean.npz" if accepted else "rejected.npz")).touch()
            return result

        with TemporaryDirectory() as folder:
            root = Path(folder)
            skill = root / "skill.json"
            skill.write_text("{}")
            onnx = root / "test.onnx"
            onnx.write_bytes(b"test")
            for save in (False, True):
                with (
                    self.subTest(save=save),
                    patch(
                        "partymimic.evokeypoint.collector.collect",
                        side_effect=fake_collect,
                    ),
                ):
                    run = root / ("export" if save else "debug")
                    opts = {"save_trajectory": True} if save else {}
                    manifest = run_batch([skill], onnx, root, run, 1, 2, 0, 0, **opts)
                    self.assertEqual(
                        (manifest["accepted"], manifest["rejected"]), (1, 1)
                    )
                    self.assertEqual(manifest["status"], "target_reached")
                    for attempt in manifest["attempts"]:
                        self.assertTrue((run / attempt["report"]).is_file())
                    expected = ["attempt_000001/clean.npz"] if save else []
                    self.assertEqual(manifest["trajectories"], expected)
                    self.assertEqual(len(list(run.rglob("*.npz"))), 2 if save else 0)
