import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.data import build_g1_flat


class FlatLibraryTest(unittest.TestCase):
    def test_scope_evidence_links_and_repeat_build(self):
        # Use real BONES manifest names but generate all motion data locally.
        manifest = build_g1_flat.ROOT / "manifests/bones_seed_div10k.txt"
        flat, raised, invalid = [Path(line).stem for line in manifest.read_text().splitlines()[:3]]
        kungfu = "kf_test_fixture"
        support = {"ok": True, "boxes": [[0, 0, 0.1, 0.5, 0.5, 0.1, 0]], "kinds": ["step/seat"]}
        failed = {"ok": False, "boxes": [], "kinds": ["unsupported"]}
        evidence = {flat: None, raised: support, invalid: failed, kungfu: support}

        def classify(checker, files, chunksize):
            return [(Path(p).stem, evidence[Path(p).stem]) for p in files]

        with TemporaryDirectory() as tmp, patch.object(build_g1_flat, "ProcessPoolExecutor") as pool:
            root = Path(tmp)
            source = root / "motions"
            source.mkdir()
            for name in evidence:
                np.savez(source / (name + ".npz"), fps=[50], joint_pos=np.zeros((3, 29)),
                         body_pos_w=np.zeros((3, 1, 3)), body_quat_w=np.tile([1, 0, 0, 0], (3, 1, 1)))
            original = {p.name: p.read_bytes() for p in source.iterdir()}
            pool.return_value.__enter__.return_value.map.side_effect = classify

            for scope in ("bones", "all"):
                with self.subTest(scope=scope):
                    output = root / scope
                    first = build_g1_flat.build(source, output, scope, workers=1)
                    receipts = output / "flat_manifest.json"
                    self.assertEqual(first, json.loads(receipts.read_text()))
                    checked_all = scope == "all"
                    retained = {flat} if checked_all else {flat, kungfu}
                    self.assertEqual(first["summary"], {
                        "input": 4, "checked": 4 if checked_all else 3, "kept": len(retained),
                        "support_required": 2 if checked_all else 1, "check_failed": 1,
                    })
                    records = first["clips"]
                    self.assertEqual(records[raised + ".npz"]["terrain_check"], support)
                    self.assertEqual(records[invalid + ".npz"]["terrain_check"], failed)
                    self.assertEqual(records[invalid + ".npz"]["decision"], "check_failed")
                    self.assertEqual(records[kungfu + ".npz"]["source"], "kungfu")
                    self.assertEqual(records[kungfu + ".npz"]["checked"], checked_all)
                    links = list(output.glob("*.npz"))
                    self.assertEqual({p.stem for p in links}, retained)
                    for link in links:
                        self.assertFalse(link.readlink().is_absolute())
                        self.assertEqual(link.resolve(), source / link.name)
                    pool.reset_mock()
                    self.assertEqual(build_g1_flat.build(source, output, scope, workers=1), first)
                    pool.assert_not_called()
            self.assertEqual({p.name: p.read_bytes() for p in source.iterdir()}, original)
            with self.assertRaisesRegex(ValueError, "different inputs, scope or checker"):
                build_g1_flat.build(source, root / "bones", "all", workers=1)


if __name__ == "__main__":
    unittest.main()
