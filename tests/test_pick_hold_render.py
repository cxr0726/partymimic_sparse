"""Check the offline renderer's state indexing and its optional browser backend."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from partymimic.evokeypoint.pick_hold.plan import Layout, reset_station
from partymimic.evokeypoint.pick_hold.scene import SingleScene
from tools.pick_hold_render.render import HERE, export, indices, scene_from_archive
from tools.pick_hold_render.video import encode_episode


class TestFrameSelection(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools needed"
    )
    def test_video_ticks_and_missing_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            n = 34
            for i in range(n):
                Image.new("RGB", (64, 32), (4 * i, 0, 0)).save(folder / f"{i:04d}.png")
            for pix in ("yuv420p", "yuv444p"):
                path = folder / (pix + ".mp4")
                result = encode_episode(folder, path, n, (64, 32), pix_fmt=pix)
                self.assertEqual(result["frames"], n)
                self.assertEqual(result["pix_fmt"], pix)
                self.assertEqual(
                    result["sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
                )
                decoded = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-",
                    ]
                )
                rgb = np.frombuffer(decoded, np.uint8).reshape(n, 32, 64, 3)
                np.testing.assert_allclose(rgb[:, 0, 0, 0], 4 * np.arange(n), atol=5)
            if (
                "libaom-av1"
                in subprocess.check_output(
                    ["ffmpeg", "-hide_banner", "-encoders"], text=True
                ).split()
            ):
                result = encode_episode(
                    folder, folder / "av1.mp4", n, (64, 32), codec="av1"
                )
                self.assertEqual(
                    (result["codec_name"], result["crf"], result["frames"]),
                    ("av1", 28, n),
                )
            with self.assertRaisesRegex(ValueError, "AV1"):
                encode_episode(
                    folder, folder / "invalid.mp4", n, (64, 32), codec="av1", bframes=3
                )
            (folder / "0015.png").unlink()
            with self.assertRaisesRegex(ValueError, "per control tick"):
                encode_episode(folder, folder / "missing.mp4", n, (64, 32))
            self.assertFalse((folder / "missing.mp4").exists())
            (folder / "frames.rgb").write_bytes(b"\0" * (n * 64 * 32 * 3 - 1))
            with self.assertRaisesRegex(ValueError, "RGB24 size"):
                encode_episode(folder, folder / "partial.mp4", n, (64, 32), raw=True)
            self.assertFalse((folder / "partial.mp4").exists())

    def test_absolute_frame_ids(self):
        self.assertEqual(indices(4, "3,0,1", None), [3, 0, 1])
        self.assertEqual(indices(5, None, 3), [0, 2, 4])
        self.assertEqual(indices(2, None, 4), [0, 1])
        for frames in ("-1", "2,2", "4"):
            with self.assertRaises(ValueError):
                indices(4, frames, None)


@unittest.skipUnless(Path("data/humano_l9/resources").exists(), "local assets needed")
class TestPickRender(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.layout = Layout("apple")
        self.scene = SingleScene("apple", self.layout.height, self.layout.object_xy())
        reset_station(self.scene, self.layout)
        self.archive = self.folder / "pick_hold.npz"
        (self.folder / "report.json").write_text(
            json.dumps({"layout": asdict(self.layout)})
        )
        self.pre = np.repeat(self.scene.data.qpos[None], 3, axis=0)
        self.pre[1, self.scene.object_qadr + 1] += 0.06
        np.savez(self.archive, pre=self.pre)

    def test_export_uses_measured_state_without_mutating_scene(self):
        _, _, pre = scene_from_archive(self.archive)
        before = self.scene.snapshot().copy()
        export(self.scene, pre, [1, 0], self.folder)
        meta = json.loads((self.folder / "scene.json").read_text())
        self.assertEqual(meta["ticks"], [1, 0])
        (i,) = [i for i, item in enumerate(meta["meshes"]) if item["role"] == "target"]
        data = np.fromfile(self.folder / "frames.bin", dtype="<f8").reshape(2, -1, 12)
        self.assertAlmostEqual(data[0, i, 1] - data[1, i, 1], 0.06)
        np.testing.assert_array_equal(self.scene.snapshot(), before)
        self.pre[0, self.scene.object_qadr] += 0.01
        np.savez(self.archive, pre=self.pre)
        with self.assertRaisesRegex(ValueError, "First object pose"):
            scene_from_archive(self.archive)

    @unittest.skipUnless(
        shutil.which("node")
        and Path(os.getenv("CHROME_BIN", "/usr/bin/google-chrome")).is_file()
        and (HERE / "node_modules/playwright-core").is_dir(),
        "install offline browser dependencies to run",
    )
    def test_seed_and_order_independence(self):
        dest = self.folder / "views"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "render.py"),
                str(self.archive),
                "--out",
                str(dest),
                "--seeds",
                "0",
                "5",
                "--masks",
                "--audit",
            ],
            check=True,
            timeout=150,
        )
        record = json.loads((dest / "manifest.json").read_text())
        self.assertEqual(len(record["runs"]), 3)
        for r in record["runs"].values():
            self.assertEqual(r["samples"], 0)
            self.assertEqual(r["different"], [])
        frames = record["sha256"]
        self.assertEqual(frames["0/rgb/0000.png"], frames["0/rgb/0002.png"])
        self.assertNotEqual(frames["0/rgb/0000.png"], frames["5/rgb/0000.png"])
        self.assertEqual(frames["0/mask/0000.png"], frames["5/mask/0000.png"])
        self.assertNotEqual(frames["0/mask/0000.png"], frames["0/mask/0001.png"])
        with Image.open(dest / "0/mask/0000.png") as mask:
            self.assertIsNotNone(mask.convert("L").getbbox())
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            compact = self.folder / "compressed"
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "render.py"),
                    str(self.archive),
                    "--out",
                    str(compact),
                    "--format",
                    "h264",
                    "--seeds",
                    "0",
                    "5",
                    "--masks",
                ],
                check=True,
                timeout=150,
            )
            meta = json.loads((compact / "manifest.json").read_text())
            self.assertEqual(len(meta["videos"]), 2)
            for path, info in meta["videos"].items():
                self.assertEqual(info["frames"], len(self.pre))
                self.assertEqual(
                    info["sha256"],
                    hashlib.sha256((compact / path).read_bytes()).hexdigest(),
                )
            self.assertEqual({**meta["raw_rgb_sha256"], **meta["sha256"]}, frames)
            self.assertFalse(list(compact.glob("*/rgb/*.png")))
            self.assertEqual(len(list(compact.glob("*/mask/*.png"))), 6)
            raw = self.folder / "raw"
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "render.py"),
                    str(self.archive),
                    "--out",
                    str(raw),
                    "--format",
                    "h264",
                    "--seeds",
                    "0",
                    "5",
                    "--raw-batches",
                    "--audit",
                ],
                check=True,
                timeout=150,
            )
            batch = json.loads((raw / "manifest.json").read_text())
            self.assertTrue(batch["raw_batches"])
            self.assertEqual(batch["raw_rgb_sha256"], meta["raw_rgb_sha256"])
            self.assertFalse(list(raw.rglob("*.rgb")))
            self.assertTrue(all(not run["different"] for run in batch["runs"].values()))
