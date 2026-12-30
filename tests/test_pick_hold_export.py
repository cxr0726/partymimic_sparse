"""OpenLambda split, timebase, masks and normalization without a live renderer."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from tools.data import export_pick_hold as exporter


class PickHoldExportTest(unittest.TestCase):
    def test_split_balances_physical_sources(self):
        proposals = [
            {"asset": asset, "group": group, "proposal_id": f"{asset}_{group}_{i}"}
            for asset in exporter.ASSETS
            for group in ("near", "far")
            for i in range(60)
        ]
        for i, p in enumerate(proposals):
            p["source_index"] = i
            p["right"] = (0.07, 0.15, 0.22)[i % 3]
            p["gap"] = (0.29, 0.44, 0.56)[(i // 3) % 3]
        held = exporter.split_cases(proposals, 480, 3, 297)
        self.assertEqual(held, exporter.split_cases(proposals[::-1], 480, 3, 297))
        counts = Counter(
            (p["asset"], p["group"]) for p in proposals if p["proposal_id"] in held
        )
        self.assertEqual(len(counts), 8)
        self.assertEqual(set(counts.values()), {3})
        for asset, group in counts:
            selected = [
                p
                for p in proposals
                if p["proposal_id"] in held
                and (p["asset"], p["group"]) == (asset, group)
            ]
            self.assertEqual(len({p["right"] for p in selected}), 3)
            if group == "far":
                self.assertEqual(len({p["gap"] for p in selected}), 3)
        for bad in (proposals[1:], proposals[1:] + [proposals[1]]):
            with self.assertRaises(ValueError):
                exporter.split_cases(bad, 480, 3, 297)
        proposals[-1]["group"] = "near"
        with self.assertRaises(ValueError):
            exporter.split_cases(proposals, 480, 3, 297)

    def test_full_clock_and_local_loss(self):
        for walk in (0, 100, 164, 248):
            n = walk + 331
            end, starts, mask, stage = exporter.supervision(
                n, walk, walk + 48, walk + 137, walk + 230
            )
            self.assertEqual(end, walk + 280)
            self.assertEqual(starts, list(range(walk + 20, walk + 276)))
            self.assertFalse(mask[: walk + 20].any())
            self.assertFalse(mask[end - 4 :].any())
            self.assertTrue(mask[walk + 20 : walk + 231].all())
            np.testing.assert_array_equal(mask[end - 5], np.arange(50) < 5)
            np.testing.assert_array_equal(stage[:walk], 0)
            np.testing.assert_array_equal(
                stage[[walk, walk + 48, walk + 137, walk + 230]], [1, 2, 3, 4]
            )
        with self.assertRaises(ValueError):
            exporter.supervision(329, 100, 148, 187, 280)

    def test_proprio_uses_pre_and_canonical_hand_order(self):
        q = np.zeros((2, 57))
        q[:, 3] = 1
        q[0, 7:50] = np.arange(43)
        fingers = np.arange(36, 50).reshape(2, 7)
        addresses = (57, 0, np.arange(7, 36), fingers, np.ones((2, 7)))
        with patch.object(exporter, "_joint_map", return_value=addresses):
            raw, hands, pelvis, proprio = exporter.observation("can", q)
        np.testing.assert_array_equal(pelvis, q[:, :7])
        np.testing.assert_array_equal(hands[0], np.arange(29, 43))
        np.testing.assert_array_equal(raw[0, -3:], [0.0, 0.0, -1.0])
        np.testing.assert_array_equal(proprio[0, 22:29], [32, 33, 34, 35, 29, 30, 31])
        np.testing.assert_array_equal(proprio[0, 36:43], [39, 40, 41, 42, 36, 37, 38])
        np.testing.assert_array_equal(proprio[1, :43], 0)

    def test_statistics_exclude_walking_hold_padding_and_replica_weight(self):
        n = 320
        end, starts, mask, _ = exporter.supervision(n, 100, 148, 189, 230)
        cmd = np.zeros((n, 6, 7), dtype=np.float32)
        cmd[..., 3] = 1
        cmd[:120, :, 2] = 100
        cmd[end:, :, 2] = 100
        state = np.zeros((n, 46), dtype=np.float32)
        state[:120, :] = 100
        state[end - 4 :, :] = 100
        data = state, cmd, np.zeros((n, 2)), cmd[:, 0]
        fields = {
            "case": "test",
            "valid_sample_indices": starts,
            "training_length": end,
        }
        sample = fields, data
        rows = [
            {
                **fields,
                "episode_index": i,
                "length": n,
                "split": "train" if i < 3 else "validation",
            }
            for i in range(6)
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = exporter._metadata(root, rows, [], [sample], 297)
            bundle = root / "bundle"
            path = bundle / "stats" / f"{exporter.DATASET}.json"
            stats = json.loads(path.read_text())
            manifest = json.loads((bundle / "manifest.json").read_text())
            audit = json.loads((root / "meta/normalization_audit.json").read_text())
        self.assertEqual(audit["action"]["channels"][41]["name"], "left_ankle.R[2,1]")
        self.assertEqual(audit["proprio"]["channels"][25]["name"], "left_hand_middle_1")
        self.assertEqual(audit["action"]["rows"], int(mask.sum()))
        self.assertEqual(info["training_starts"], len(starts))
        self.assertEqual(stats["valid_action_rows"], int(mask.sum()))
        self.assertEqual(stats["proprio"]["q99"], [0.0] * 46)
        self.assertEqual(stats["action"]["q99"][2], 0)
        self.assertEqual(stats["training_episodes"][exporter.DATASET], [0, 1, 2])
        self.assertEqual(
            manifest["datasets"][exporter.DATASET]["validation"], [3, 4, 5]
        )
        self.assertEqual(manifest["sampling"]["strategy"], "hierarchical_iid")


if __name__ == "__main__":
    unittest.main()
