"""Small fixtures for the offline Sparse5 comparison, with no simulator or GPU."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tools.data import audit_pick_hold_normalization as audit


def pick_splits():
    result = {"train": [], "validation": []}
    for i in range(480):
        split = "train" if i % 60 < 57 else "validation"
        for seed in range(3):
            result[split].append(
                {
                    "episode_index": 3 * i + seed,
                    "source_episode_index": i,
                    "seed": seed,
                    "asset": ("apple", "bottle", "can", "milk")[i // 120],
                    "group": "near" if i % 120 < 60 else "far",
                    "split": split,
                    "source_npz_sha256": str(i),
                    "states_sha256": str(i),
                    "case": str(i),
                    "walk_ticks": 0,
                    "training_start": 20,
                    "reach": 48,
                    "close": 130,
                    "ready": 230,
                    "length": 300,
                    "training_length": 280,
                    "valid_sample_indices": list(range(20, 276)),
                    "repair_spans": [[20, 280]],
                    "terminal": True,
                }
            )
    return result


def reference(samples):
    result = {}
    for key in audit.WIDTH:
        rows = np.concatenate([r[key] for r in samples]).astype(np.float64)
        lo, hi = np.quantile(rows, [0.01, 0.99], axis=0)
        scale = (hi - lo + 1e-6) / 2
        result[key] = {
            "q01": lo.tolist(),
            "q99": hi.tolist(),
            "location": (lo + scale).tolist(),
            "scale": scale.tolist(),
        }
        result[f"valid_{key}_rows"] = len(rows)
    return result


class JointNormalizationTest(unittest.TestCase):
    def test_split_excludes_all_appearances_and_duplicate_physics(self):
        splits = pick_splits()
        reps = audit.pick_sources(splits)
        self.assertEqual([len(reps[k]) for k in splits], [456, 24])
        moved = splits["train"].pop()
        moved["split"] = "validation"
        splits["validation"].append(moved)
        with self.assertRaisesRegex(ValueError, "appearances differ in split"):
            audit.pick_sources(splits)
        splits = pick_splits()
        for row in splits["validation"][:3]:
            row["states_sha256"] = splits["train"][0]["states_sha256"]
        with self.assertRaisesRegex(ValueError, "Repeated Pick physical"):
            audit.pick_sources(splits)

    def test_local_window_uses_each_anchor_without_padding_or_prefix(self):
        n = 10
        pose = np.zeros((n, 6, 7), dtype="f4")
        pose[:, :, 3] = 1
        pose[:, 0, 0] = np.arange(n)
        fingers = np.arange(n * 14, dtype="f4").reshape(n, 14)

        def column(values):
            return pa.FixedSizeListArray.from_arrays(
                pa.array(values.ravel()), values.shape[1]
            )

        with TemporaryDirectory() as tmp:
            mask = np.zeros((n, 50), dtype=bool)
            mask[2, :6] = mask[3, :5] = True
            table = pa.table(
                {
                    "episode_index": np.full(n, 1),
                    "obs.proprio": column(np.zeros((n, 34), dtype="f4")),
                    "obs.hand_q": column(fingers),
                    "obs.meas_pelvis_pose_w": column(pose[:, 0]),
                    "cmd.ref_kp_pose_w": column(pose.reshape(n, 42)),
                    "cmd.hand_action": column(np.zeros((n, 2), dtype="f4")),
                    "meta.valid_mask": column(mask),
                }
            )
            pq.write_table(table, Path(tmp) / "1.parquet")
            meta = {
                "dataset_name": audit.PICK,
                "root_path": ".",
                "data_path": "{episode_index}.parquet",
                "chunks_size": 1000,
            }
            row = {
                "episode_index": 1,
                "length": n,
                "training_length": 8,
                "walk_ticks": 1,
                "training_start": 2,
                "valid_sample_indices": [2, 3],
            }
            data = audit.episode(Path(tmp), meta, row)
            entry = audit.episode(Path(tmp), meta, row, audit.entry_starts(row))
            self.assertEqual(entry["action"].shape, (7, 53))
            self.assertEqual(entry["proprio"].shape, (1, 46))
            row["valid_sample_indices"] = [1, 2, 3]
            with self.assertRaisesRegex(ValueError, "Published Pick mask mismatch"):
                audit.episode(Path(tmp), meta, row, audit.entry_starts(row))
        self.assertEqual(data["proprio"].shape, (2, 46))
        np.testing.assert_array_equal(data["proprio"][:, 22], fingers[[2, 3], 3])
        self.assertEqual(data["action"].shape, (11, 53))
        np.testing.assert_array_equal(
            data["action"][:, 0], [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4]
        )

    def test_exact_pooled_fit_holdout_pressure_and_atomic_report(self):
        def sample(n, v, suffix=4):
            return {
                "proprio": np.full((n, 46), v, dtype="f4"),
                "action": np.full(
                    (sum(range(suffix + 1, suffix + n + 1)), 53), v, dtype="f4"
                ),
            }

        samples = [
            sample(n, v) for n, v in ((21, 1), (10, 2), (7, 3), (3, 0), (2, 1e5))
        ]
        entries = {3: sample(20, 7, 7), 4: sample(20, 2, 6)}
        entries[4]["proprio"][3, 23] = 2e6
        entries[4]["action"][26 + 7, 41] = 3e6  # second start, offset 7
        refs = {
            "t2": reference(samples[:1]),
            "l9": reference(samples[1:3]),
            "legacy": reference(samples[:3]),
            "pick_only": reference(samples[3:4]),
        }

        def source(i):
            n = len(samples[i]["proprio"])
            return (
                None,
                None,
                [
                    {
                        "case": str(i),
                        "walk_ticks": 110,
                        "training_start": 130,
                        "training_length": 134 + n,
                        "valid_sample_indices": list(range(130, 130 + n)),
                    }
                ],
            )

        def fake_episode(root, meta, row, starts):
            i = int(row["case"])
            if starts is None or starts[0] == 130:
                return samples[i]
            if starts[-1] < 130:
                return entries[i]
            return {
                k: np.concatenate([entries[i][k], samples[i][k]]) for k in audit.WIDTH
            }

        training = {
            k: source(i)
            for i, k in enumerate((audit.T2, audit.P0, audit.P1A, audit.PICK))
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                audit, "load_sources", return_value=(training, source(4), refs)
            ),
            patch.object(
                audit,
                "episode",
                side_effect=fake_episode,
            ),
        ):
            root = Path(tmp) / "data_vla"
            output = Path(tmp) / "report.json"
            with self.assertRaises(ValueError):
                audit.audit(root, root / "stats.json")
            audit.audit(root, output)
            with self.assertRaises(FileExistsError):
                audit.audit(root, output)
            self.assertEqual(list(Path(tmp).iterdir()), [output])
            report = json.loads(output.read_text())
            transforms = report["transforms"]
            for key in audit.WIDTH:
                self.assertEqual(transforms["pooled"][key], reference(samples[:4])[key])
                self.assertEqual(
                    report["published_max_abs_difference"]["legacy"][key], 0.0
                )
            left = transforms["pooled_left_state"]
            self.assertEqual(left["action"], transforms["pick_only"]["action"])
            for i in range(46):
                expected = transforms["pooled" if i in audit.LEFT else "pick_only"]
                self.assertEqual(
                    left["proprio"]["scale"][i], expected["proprio"]["scale"][i]
                )
            probe = report["diagnostics"]["pick_only"]["pick_validation"][
                "left_fingers"
            ]
            self.assertEqual(probe["rows_gt3"], 2)
            self.assertEqual(probe["sources_gt3"], 1)
            second = Path(tmp) / "entry.json"
            audit.audit(root, second, include_entry=True)
            extra = json.loads(second.read_text())
            self.assertEqual(extra["training_counts"][audit.PICK]["episodes"], 1)
            self.assertEqual(extra["additional_pick_training_rows"]["proprio"], 20)
            self.assertEqual(
                extra["published_max_abs_difference"]["published_pick_plus20"][
                    "action"
                ],
                0.0,
            )
            for key in audit.WIDTH:
                self.assertEqual(
                    extra["transforms"]["pooled"][key],
                    reference([*samples[:4], entries[3]])[key],
                )
                self.assertEqual(
                    extra["transforms"]["pick_only"][key],
                    reference([samples[3], entries[3]])[key],
                )
            diag = extra["diagnostics"]["pooled"]["pick_validation"]
            self.assertEqual(diag["left_fingers"]["peak_dim"], 23)
            self.assertEqual(diag["left_fingers"]["source_tick"], 113)
            self.assertEqual(diag["ankle_R2"]["peak_dim"], 41)
            self.assertEqual(diag["ankle_R2"]["window_start"], 111)
            self.assertEqual(diag["ankle_R2"]["offset"], 7)
            self.assertEqual(diag["ankle_R2"]["tick_after_walk"], 8)
            self.assertNotIn(41, diag["other_action"]["dims_gt10"])
            self.assertIn(41, diag["action"]["dims_gt10"])
            self.assertEqual(json.loads(output.read_text()), report)
            refs["legacy"]["action"]["q01"][9] += 0.01
            with self.assertRaisesRegex(ValueError, "Cannot reproduce archived legacy"):
                audit.audit(root, Path(tmp) / "bad.json")
            self.assertEqual(set(Path(tmp).iterdir()), {output, second})


if __name__ == "__main__":
    unittest.main()
