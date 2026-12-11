"""Unit tests for L-9 VLA Parquet+MP4 export and OpenLambda Sparse5 adapter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.openlambda_adapter import (
    ACTION_DIM,
    CHUNK_FRAMES,
    PROPRIO_DIM,
    encode_chunk_numpy,
    load_sparse5_parquet,
)
from partymimic.evokeypoint.vla_chunk import ReplayChunkSource, encode_chunk


class OpenLambdaSparse5AdapterTest(unittest.TestCase):
    def test_encode_chunk_numpy_matches_vla_chunk_exact(self):
        rng = np.random.default_rng(7)
        for length in (1, 15, 50):
            cmd = np.zeros((length, 6, 7), dtype=np.float64)
            cmd[..., :3] = rng.uniform(-2.0, 2.0, size=(length, 6, 3))
            quats = Rotation.random(length * 6, random_state=rng).as_quat(
                scalar_first=True
            )
            cmd[..., 3:] = quats.reshape(length, 6, 4)
            hand = rng.uniform(0.0, 1.0, size=(length, 2))
            measured = np.zeros(7, dtype=np.float64)
            measured[:3] = rng.uniform(-2.0, 2.0, size=3)
            measured[3:] = Rotation.random(random_state=rng).as_quat(scalar_first=True)

            ref = encode_chunk(cmd, hand, measured)
            got = encode_chunk_numpy(cmd, hand, measured)
            self.assertEqual(got.shape, (length, ACTION_DIM))
            np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
            # Chunk-start commanded pelvis XY must be identically zero
            np.testing.assert_allclose(got[0, :2], [0.0, 0.0], atol=1e-14)
            # World Z must be preserved identically
            np.testing.assert_allclose(got[:, 2], cmd[:, 0, 2], atol=1e-12)

    def test_encode_chunk_numpy_vertical_heading_fallback_matches(self):
        cmd = np.zeros((5, 6, 7), dtype=np.float64)
        cmd[..., 3] = 1.0
        cmd[:, 0, :3] = np.c_[np.linspace(0.5, 0.7, 5), np.linspace(-0.2, 0.1, 5), np.full(5, 0.78)]
        hand = np.zeros((5, 2), dtype=np.float64)
        # Pitch +90 deg so forward x-axis is vertical -> hits fallback yaw branch
        measured = np.r_[0.0, 0.0, 0.78, Rotation.from_euler("y", np.pi / 2).as_quat(scalar_first=True)]
        np.testing.assert_allclose(
            encode_chunk_numpy(cmd, hand, measured),
            encode_chunk(cmd, hand, measured),
            atol=1e-12,
        )

    def test_compose_humano46_proprio_matches_id5_kinematic_order(self):
        from partymimic.evokeypoint.openlambda_adapter import compose_humano46_proprio

        p34 = np.concatenate(
            [np.arange(29, dtype=np.float32), [0.3, 0.7, -0.02, 0.04, -0.99]]
        )
        hq14 = np.concatenate(
            [100.0 + np.arange(7, dtype=np.float32), 200.0 + np.arange(7, dtype=np.float32)]
        )
        p46 = compose_humano46_proprio(p34, hq14)
        self.assertEqual(p46.shape, (46,))
        np.testing.assert_allclose(p46[0:22], np.arange(22, dtype=np.float32))
        np.testing.assert_allclose(p46[22:29], [103, 104, 105, 106, 100, 101, 102])
        np.testing.assert_allclose(p46[29:36], np.arange(22, 29, dtype=np.float32))
        np.testing.assert_allclose(p46[36:43], [203, 204, 205, 206, 200, 201, 202])
        np.testing.assert_allclose(p46[43:46], [-0.02, 0.04, -0.99], atol=1e-6)


class L9VlaExportValidationTest(unittest.TestCase):
    def test_validate_rejects_missing_50_20_pass(self):
        from partymimic.evokeypoint.l9.vla_export import _validate_run_for_vla_export

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            report = {
                "accepted": True,
                "deterministic": True,
                "reference_certificate": {"passed": True},
                "interfoot_peak_200hz_N": 0.0,
                "vla_replay": {
                    "evaluated": True,
                    "passed": False,
                    "variants": {"50_15": {"passed": True}, "50_20": {"passed": False}},
                },
            }
            (d / "report.json").write_text(json.dumps(report))
            (d / "reference_1d.npz").write_bytes(b"placeholder")
            with self.assertRaisesRegex(ValueError, "50/15 and 50/20"):
                _validate_run_for_vla_export(d)

    def test_validate_rejects_gpu_rollout_without_cpu_certification(self):
        from partymimic.evokeypoint.l9.vla_export import _validate_run_for_vla_export

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            report = {
                "accepted": True,
                "deterministic": True,
                "reference_certificate": {"passed": True},
                "interfoot_peak_200hz_N": 0.0,
                "search_backend": "torch_cuda_fp32",
                "vla_replay": {
                    "evaluated": True,
                    "passed": True,
                    "variants": {"50_15": {"passed": True}, "50_20": {"passed": True}},
                },
                "cpu_certification": {"evaluated": True, "passed": False},
            }
            (d / "report.json").write_text(json.dumps(report))
            (d / "reference_1d.npz").write_bytes(b"placeholder")
            with self.assertRaisesRegex(ValueError, "CPU ONNX certification"):
                _validate_run_for_vla_export(d)

    def test_compute_stage_ids_monotonic_and_bounded(self):
        from partymimic.evokeypoint.l9.vla_export import compute_stage_ids

        report = {
            "spawn": {"manip_start_frame": 100},
            "stages": {
                "carry_start_frame": 250,
                "carry_arrival_frame": 400,
                "basket_release_frame": 460,
                "apple_release_frame": 650,
            },
        }
        stages = compute_stage_ids(700, report)
        self.assertEqual(stages.shape, (700,))
        self.assertEqual(int(stages[0]), 0)
        self.assertEqual(int(stages[150]), 1)
        self.assertEqual(int(stages[300]), 2)
        self.assertEqual(int(stages[450]), 3)
        self.assertEqual(int(stages[600]), 4)
        self.assertEqual(int(stages[699]), 5)
        self.assertTrue(np.all(np.diff(stages) >= 0))

    @unittest.skipUnless(
        Path("results/humano_l9/vla_dataset_smoke3/meta/openlambda_dataset.json").is_file()
        and Path(
            "results/humano_l9/plan_a_swing_stability_full31_20261209/run/plan_a/ep2_full_s301/reference_1d.npz"
        ).is_file(),
        "requires exported smoke3 dataset and reference archive",
    )
    def test_exported_parquet_matches_replay_chunk_source_frame_by_frame(self):
        ds_root = Path("results/humano_l9/vla_dataset_smoke3")
        meta = json.loads((ds_root / "meta/openlambda_dataset.json").read_text())
        run_base = Path("results/humano_l9/plan_a_swing_stability_full31_20261209/run/plan_a")
        for item in meta["datalist"]:
            ep_idx = int(item["episode_index"])
            case = item["case"]
            src = ReplayChunkSource(run_base / case / "reference_1d.npz")
            pq_data = load_sparse5_parquet(
                ds_root / f"data/chunk-000/episode_{ep_idx:06d}.parquet"
            )
            T = len(src.command)
            self.assertEqual(len(pq_data["proprio"]), T)
            self.assertEqual(pq_data["proprio"].shape, (T, PROPRIO_DIM))
            for t in (0, 1, T // 2, T - 50, T - 20, T - 1):
                ref_act, ref_valid = src.action_chunk(t)
                raw_idx = np.minimum(np.arange(t, t + CHUNK_FRAMES), T - 1)
                got_act = encode_chunk_numpy(
                    pq_data["cmd_ref_kp"][raw_idx],
                    pq_data["cmd_hand"][raw_idx],
                    pq_data["meas_pelvis"][t],
                ).astype(np.float32)
                np.testing.assert_allclose(got_act, ref_act, atol=1e-5, rtol=1e-5)
                np.testing.assert_array_equal(
                    np.arange(t, t + CHUNK_FRAMES) < T, ref_valid
                )


if __name__ == "__main__":
    unittest.main()
