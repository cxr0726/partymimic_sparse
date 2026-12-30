"""Portable bundle integrity and optional live Three.js camera test."""

import hashlib
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.eval.package_pick_hold_assets import FILES, HUSCALE, ROOT, package
from tools.eval.package_t2_assets import FILES as T2_FILES
from tools.pick_hold_render.online import OnlineRenderer


class TestPickHoldRuntime(unittest.TestCase):
    def test_incremental_assets_extend_existing_t2(self):
        required = set(FILES)
        prior = set(T2_FILES)
        names = [
            Path(line.split("  ", 1)[1])
            for line in (ROOT / "manifests/pick_hold_assets.sha256")
            .read_text()
            .splitlines()
        ]
        self.assertCountEqual(names, FILES)
        self.assertEqual(len(required & prior), 24)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in required:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text("asset")
            out = root / "delta.zip"
            package(out, source_root=root, from_t2=True)
            with zipfile.ZipFile(out) as archive:
                delta = set(map(Path, archive.namelist()))
                self.assertEqual(len(delta - prior), 15)
                self.assertEqual(
                    delta & prior, {p for p in required if p.suffix == ".md"}
                )
                self.assertTrue(required <= delta | prior)
                self.assertFalse(
                    any(
                        p.suffix in (".onnx", ".bundle", ".mp4", ".parquet")
                        for p in delta
                    )
                )

    def test_closed_asset_list_and_failed_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in FILES:
                self.assertFalse(name.is_absolute() or ".." in name.parts)
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text("runtime")
            (root / "data/private.log").write_text("excluded")
            out = root / "runtime.zip"
            digest = package(out, source_root=root)
            self.assertEqual(digest, hashlib.sha256(out.read_bytes()).hexdigest())
            with zipfile.ZipFile(out) as bundle:
                self.assertCountEqual(bundle.namelist(), [p.as_posix() for p in FILES])
                self.assertEqual(len(bundle.namelist()), len(set(FILES)))
            with self.assertRaises(FileExistsError):
                package(out, source_root=root)
            out.unlink()
            (root / FILES[-1]).unlink()
            with self.assertRaises(FileNotFoundError):
                package(out, source_root=root)
            self.assertFalse(out.exists())

    @unittest.skipUnless(
        os.environ.get("PICK_HOLD_BROWSER_TEST"),
        "Specify a backend in PICK_HOLD_BROWSER_TEST to test a real asset ZIP.",
    )
    def test_extracted_camera_and_sparse5(self):
        from partymimic.evokeypoint.controller import Sparse5Controller
        from partymimic.evokeypoint.pick_hold import scene

        backend = os.environ["PICK_HOLD_BROWSER_TEST"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "assets.zip"
            package(archive, source_root=ROOT)
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(root)
            with (
                patch.multiple(
                    scene,
                    DATA=root / "data",
                    ASSET_DIR=root / "data/humano_l9",
                    HUSCALE_DIR=root / HUSCALE,
                ),
                OnlineRenderer(backend) as cam,
            ):
                for asset in scene.ASSETS:
                    sc = scene.SingleScene(asset, 0.55, [-0.51, -0.15])
                    sc.reset([-0.85, 0, 0.76, 1, 0, 0, 0], sc.default_q, [0.0, 0.0])
                    if asset == "apple":
                        ctrl = Sparse5Controller(
                            root / "results/humano_a3/sparse5.onnx", sc
                        )
                        self.assertEqual(
                            ctrl.session.get_providers(), ["CPUExecutionProvider"]
                        )
                    original = sc.snapshot()
                    with self.assertRaises(ValueError):
                        cam.reset(sc, seed=-1)
                    info = cam.reset(sc, seed=0)
                    json.dumps(info)
                    if backend != "auto":
                        self.assertEqual(info["backend"], backend)
                    with self.assertRaises(ValueError):
                        cam.render(np.full(sc.model.nq, np.nan))
                    first = cam.render(sc.data.qpos)
                    self.assertEqual(first.shape, (360, 640, 3))
                    self.assertEqual(first.dtype, np.uint8)
                    changed = sc.data.qpos.copy()
                    changed[sc.object_qadr + 1] += 0.15
                    self.assertFalse(np.array_equal(first, cam.render(changed)))
                    np.testing.assert_array_equal(first, cam.render(sc.data.qpos))
                    cam.reset(sc, seed=271)
                    self.assertFalse(np.array_equal(first, cam.render(sc.data.qpos)))
                    np.testing.assert_array_equal(original, sc.snapshot())


if __name__ == "__main__":
    unittest.main()
