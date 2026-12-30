"""Exercise publication and recovery without requiring GPU or browser access."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.pick_hold_render import batch


class TestBatchRender(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "episodes" / "apple_near_00"
        self.source.mkdir(parents=True)
        self.out = self.root / "videos" / self.source.name
        self.pre = np.arange(100 * 3, dtype=float).reshape(100, 3)
        archive = self.source / "pick_hold.npz"
        np.savez(
            archive,
            pre=self.pre,
            post=np.roll(self.pre, -1, axis=0),
            control_hz=50,
            cmd=self.pre,
            hand=self.pre,
        )
        self.report = {
            "layout": {"asset": "apple"},
            "accepted": True,
            "source_npz_sha256": batch.sha(archive),
            "proposal": {"appearance_a": 0, "appearance_b": 3, "appearance_c": 7},
            "logs": [
                {
                    "ticks": len(self.pre),
                    "ok": True,
                    "nominal_ok": True,
                    "passed_2cm": 4,
                    "hold": 100,
                    "probes_2cm": {k: {"retained": True} for k in "xyzw"},
                    "certificates": {
                        "accepted": True,
                        "deterministic": True,
                        "max_qpos_error": 0,
                        "vla_replay": {
                            "variants": {
                                k: {"passed": True} for k in ("50_15", "50_20")
                            }
                        },
                    },
                }
            ],
        }
        self.metadata = self.source / "report.json"
        self.metadata.write_text(json.dumps(self.report))

    def fake_render(self, command, env):
        self.assertFalse(self.out.exists())
        self.assertTrue(Path(env["TMPDIR"]).is_dir())
        if command[1].endswith("/verify_video.py"):
            self.assertTrue((Path(command[2]) / "manifest.json").is_file())
            return
        dest = Path(command[command.index("--out") + 1])
        ticks = list(range(len(self.pre)))
        seeds = [0, 3, 7]
        self.assertEqual(
            command[command.index("--seeds") + 1 :][:3], list(map(str, seeds))
        )
        record = {
            "layout": self.report["layout"],
            "states_sha256": hashlib.sha256(self.pre.tobytes()).hexdigest(),
            "physics": "pre",
            "format": "h264",
            "backend": "nvidia",
            "raw_batches": True,
            "ticks": ticks,
            "runs": {
                "requested": {
                    "order": ticks,
                    "different": [],
                    "appearances": {str(seed): {} for seed in seeds},
                }
            },
            "raw_rgb_sha256": {
                f"{seed}/rgb/{t:04d}.png": str(seed) for seed in seeds for t in ticks
            },
            "videos": {},
        }
        for seed in seeds:
            key = f"{seed}/ego.mp4"
            path = dest / key
            path.parent.mkdir(parents=True)
            path.write_bytes(bytes([seed]))
            record["videos"][key] = {
                "frames": len(ticks),
                "width": 640,
                "height": 360,
                "avg_frame_rate": "50/1",
                "codec_name": "h264",
                "encoder": "libx264",
                "preset": "medium",
                "pix_fmt": "yuv420p",
                "crf": 18,
                "max_gop": 15,
                "max_b_frames": 3,
                "bytes": 1,
                "sha256": batch.sha(path),
            }
        (dest / "manifest.json").write_text(json.dumps(record))

    def run_one(self):
        with patch.object(batch.shutil, "disk_usage") as space:
            space.return_value.free = 10 * batch.GIB
            return batch.render_one(self.source, self.out, scratch=self.root)

    def test_rejected_or_damaged_source(self):
        for field, value in (("accepted", False), ("source_npz_sha256", "bad")):
            self.metadata.write_text(json.dumps({**self.report, field: value}))
            with self.assertRaises(ValueError):
                batch.episode(self.source)
        self.report["logs"][-1]["probes_2cm"]["x"]["retained"] = False
        self.metadata.write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "strict physical"):
            batch.episode(self.source)

    def test_atomic_publish_recheck_and_detect_corruption(self):
        with patch.object(batch, "_run", side_effect=self.fake_render) as runner:
            self.assertFalse(self.run_one()["resumed"])
            self.assertTrue(self.run_one()["resumed"])
            self.assertEqual(runner.call_count, 2)
            (self.out / "3/ego.mp4").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "Changed video"):
                self.run_one()
            self.assertEqual(runner.call_count, 2)
        self.assertEqual(len(list(self.out.rglob("*.mp4"))), 3)
        self.assertFalse(list(self.root.glob("pick-rgb-*")))
        self.assertFalse(list(self.out.parent.glob(".render-*")))

    def test_failed_decode_does_not_publish(self):
        def fail_verify(command, env):
            self.fake_render(command, env)
            if command[1].endswith("/verify_video.py"):
                raise subprocess.CalledProcessError(1, command)

        with (
            patch.object(batch, "_run", side_effect=fail_verify),
            self.assertRaises(subprocess.CalledProcessError),
        ):
            self.run_one()
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob("pick-rgb-*")))
        self.assertFalse(list(self.out.parent.glob(".render-*")))
