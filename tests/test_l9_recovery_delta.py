"""Recovery updates must reproduce all files while leaving old payloads in place."""

import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.data.pack_l9_recovery_delta import pack_delta


def make_bundle(root, count):
    def write(path, obj):
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(obj))

    split = {"train": list(range(count)), "validation": []}
    write("manifest.json", {"datasets": {"l9_recovery": split}})
    write("meta/info.json", {"total_episodes": count})
    meta = {
        "root_path": root.name,
        "episode_count": count,
        "chunks_size": 2,
        "video_key": "ego",
        "data_path": "data/{episode_chunk}/{episode_index}.parquet",
        "video_path": "videos/{episode_chunk}/{video_key}/{episode_index}.mp4",
        "datalist": [],
    }
    for i in range(count):
        meta["datalist"].append(
            {
                "episode_index": i,
                "case": f"layout_{i}",
                "length": 3,
                "layout": {"offset": i},
                "source_trajectory_sha256": hashlib.sha256(str(i).encode()).hexdigest(),
                "valid_sample_indices": list(range(min(count, 3))),
            }
        )
        write(f"data/{i // 2}/{i}.parquet", ["commands", i])
        write(f"videos/{i // 2}/ego/{i}.mp4", ["video", i])
    write("train/l9_recovery.json", meta)


class TestRecoveryDelta(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "base"
        self.bundle = self.root / "extended"
        self.out = self.root / "transfer.zip"
        make_bundle(self.base, 2)
        make_bundle(self.bundle, 3)

    def test_roundtrip_across_chunk_boundary(self):
        report = pack_delta(self.base, self.bundle, self.out)
        self.assertEqual(report["base_episodes"], 2)
        self.assertEqual(report["added_episodes"], 1)
        self.assertEqual(
            report["sha256"], hashlib.sha256(self.out.read_bytes()).hexdigest()
        )
        server = shutil.copytree(self.base, self.root / "server" / self.bundle.name)
        with zipfile.ZipFile(self.out) as z:
            self.assertCountEqual(
                z.namelist(),
                [
                    "manifest.json",
                    "meta/info.json",
                    "train/l9_recovery.json",
                    "data/1/2.parquet",
                    "videos/1/ego/2.mp4",
                    "SHA256SUMS",
                ],
            )
            z.extractall(server)
        sums = (server / "SHA256SUMS").read_text().splitlines()
        files = [f for f in self.bundle.rglob("*") if f.is_file()]
        self.assertEqual(len(sums), len(files))
        for line in sums:
            digest, rel = line.split("  ", 1)
            payload = (server / rel).read_bytes()
            self.assertEqual(payload, (self.bundle / rel).read_bytes())
            self.assertEqual(hashlib.sha256(payload).hexdigest(), digest)
        with self.assertRaises(FileExistsError):
            pack_delta(self.base, self.bundle, self.out)

    def test_reject_unindexed_payload_or_non_extension(self):
        with self.assertRaisesRegex(ValueError, "append-only"):
            pack_delta(self.base, self.base, self.out)
        (self.bundle / "videos/extra.mp4").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "Unindexed"):
            pack_delta(self.base, self.bundle, self.out)
        self.assertFalse(self.out.exists())

    def test_changed_payload_rejected(self):
        for rel in ("videos/0/ego/1.mp4", "data/0/0.parquet"):
            with self.subTest(path=rel):
                path = self.bundle / rel
                path.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "Old payload changed"):
                    pack_delta(self.base, self.bundle, self.out)
                self.assertFalse(self.out.exists())
                shutil.copyfile(self.base / rel, path)

    def test_old_identity_changes_and_inconsistent_counts_rejected(self):
        path = self.bundle / "train/l9_recovery.json"
        meta = json.loads(path.read_text())
        meta["datalist"][0]["case"] = "different"
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "identities"):
            pack_delta(self.base, self.bundle, self.out)
        meta["episode_count"] += 1
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "counts"):
            pack_delta(self.base, self.bundle, self.out)
        self.assertFalse(self.out.exists())
