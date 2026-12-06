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
    def test_layouts_are_forwarded_and_each_attempt_is_indexed(self):
        from partymimic.evokeypoint.layout import sample_layout

        setback, height = (0.25, 1.1), (0.60, 0.70)
        depth, lateral = (-0.005, 0.04), (-0.10, 0.10)

        def collect(
            skill,
            onnx,
            assets,
            directory,
            *,
            seed,
            start_setback,
            table_height,
            video,
            **opts,
        ):
            expected = sample_layout(seed, setback, height, depth, lateral)
            self.assertEqual(opts["milk_offset_xy"], expected["milk_offset_xy"])
            self.assertEqual(
                (start_setback, table_height),
                (expected["start_setback"], expected["table_height"]),
            )
            self.assertTrue(video)
            self.assertFalse(opts["save_trajectory"])
            self.assertEqual(opts["spawn_stance"], assets / "skill.json")
            self.assertEqual(opts["bin_xy"], (-0.7, 1.0))
            directory.mkdir()
            (directory / "replay.mp4").touch()
            result = {"accepted": True, "layout": {"table_top_height_m": table_height}}
            (directory / "report.json").write_text(json.dumps(result))
            return result

        with (
            TemporaryDirectory() as tmp,
            patch("partymimic.evokeypoint.collector.collect", side_effect=collect),
        ):
            root = Path(tmp)
            skill = root / "skill.json"
            skill.write_text(
                json.dumps({"initial": {"scene": {"table_size": [1.0, 1.0, 0.10]}}})
            )
            onnx = root / "policy.onnx"
            onnx.touch()
            out = root / "batch"
            result = run_batch(
                [skill],
                onnx,
                root,
                out,
                2,
                2,
                201,
                1,
                start_setback_range=setback,
                table_height_range=height,
                milk_depth_range=depth,
                milk_lateral_range=lateral,
                video=True,
                spawn_stance=skill,
                bin_xy=(-0.7, 1.0),
            )
            self.assertEqual(
                result["spawn_stance"]["sha256"], result["skills"][0]["sha256"]
            )
            for attempt in result["attempts"]:
                self.assertEqual(attempt["seed"], attempt["layout_seed"])
                self.assertEqual(attempt["augmentation_seed"], attempt["layout_seed"])
                self.assertEqual(
                    attempt["requested_layout"]["table_height"],
                    attempt["layout"]["table_top_height_m"],
                )
                self.assertTrue((out / attempt["video"]).is_file())
            self.assertEqual(result["trajectories"], [])

    def test_layout_only_samples_positions_without_an_augmentation_seed(self):
        from partymimic.evokeypoint.layout import sample_layout

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill = root / "skill.json"
            skill.write_text("{}")
            onnx = root / "policy.onnx"
            onnx.touch()
            lateral = (-0.08, 0.10)
            with patch(
                "partymimic.evokeypoint.collector.collect",
                return_value={"accepted": True},
            ) as collect:
                manifest = run_batch(
                    [skill],
                    onnx,
                    root,
                    root / "batch",
                    2,
                    2,
                    35,
                    0,
                    milk_lateral_range=lateral,
                    bin_xy=(-1.8, 1.2),
                    layout_only=True,
                )
            self.assertTrue(manifest["layout_only"])
            for layout_seed, (attempt, call) in enumerate(
                zip(manifest["attempts"], collect.call_args_list, strict=True), start=35
            ):
                self.assertEqual(attempt["layout_seed"], layout_seed)
                self.assertIsNone(attempt["augmentation_seed"])
                self.assertIsNone(call.kwargs["seed"])
                self.assertEqual(call.kwargs["bin_xy"], (-1.8, 1.2))
                layout = sample_layout(layout_seed, milk_lateral_range=lateral)
                self.assertEqual(attempt["requested_layout"], layout)
                self.assertEqual(
                    call.kwargs["milk_offset_xy"], layout["milk_offset_xy"]
                )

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
