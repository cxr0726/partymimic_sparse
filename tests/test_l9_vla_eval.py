"""Unit tests for synchronous non-RTC Lambda0 Sparse5 MuJoCo closed-loop evaluation."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from partymimic.evokeypoint.l9.vla_eval import (
    Lambda0Sparse5Client,
    apply_chunk_handoff,
    build_l9_scene_from_case,
    extract_live_proprio46,
)
from partymimic.evokeypoint.vla_chunk import encode_chunk


class L9VlaEvalUnitTest(unittest.TestCase):
    def test_apply_chunk_handoff_rebases_blends_and_clamps_ankle_z(self):
        # Construct two smooth world trajectories with an intentional 5 cm XY residual & low ankle
        t = np.linspace(0.0, 1.0, 50)
        old_q = np.zeros((50, 6, 7), dtype=np.float64)
        old_q[..., 3] = 1.0
        old_q[:, 0, 0] = 0.2 + 0.3 * t
        old_q[:, 0, 2] = 0.78
        old_q[:, 2:4, 2] = 0.75
        old_q[:, 4:6, 2] = 0.05
        old_h = np.zeros((50, 2), dtype=np.float64)

        # New prediction at execute=15 with perturbed frame-0 XY residual (+0.04, -0.03) and underground ankle z=0.01
        meas = old_q[15, 0].copy()
        meas[:2] -= np.array([0.06, -0.02])  # simulate tracking lag behind command
        labels = encode_chunk(old_q[15:] if len(old_q[15:]) == 50 else np.vstack([old_q[15:], np.repeat(old_q[-1:], 15, axis=0)]), np.ones((50, 2)) * 0.8, meas)
        labels[:, :2] += np.array([0.04, -0.03])  # non-zero predicted frame-0 XY residual
        labels[:, 35] = 0.01  # left ankle below 0.032 m floor
        labels[:, 44] = 0.02  # right ankle below 0.032 m floor

        new_q, new_h, info = apply_chunk_handoff(
            labels, meas, old_q, old_h, execute=15, blend=6, ankle_z_min=0.032
        )
        # 1. Queue rebasing must match old_q[15] pelvis XY identically at tick 0
        np.testing.assert_allclose(new_q[0, 0, :2], old_q[15, 0, :2], atol=1e-6)
        # 2. Raw XY0 residual and unrebased seam must be audited accurately
        self.assertAlmostEqual(info["raw_xy0_residual_m"], 0.05, places=4)
        self.assertAlmostEqual(info["unrebased_seam_m"], float(np.hypot(0.06, 0.02)), places=4)
        # 3. Hand cosine blend: tick 0 matches old_h (0.0), tick 5 reaches new_h (0.8)
        self.assertAlmostEqual(float(new_h[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(new_h[5, 0]), 0.8, places=6)
        self.assertTrue(0.2 < float(new_h[2, 0]) < 0.6)
        # 4. Ankle Z safety floor must clamp every underground tick
        self.assertGreaterEqual(float(new_q[:, 4:6, 2].min()), 0.032 - 1e-7)
        self.assertGreater(info["ankle_z_clamped_count"], 0)

    @unittest.skipUnless(
        Path("data_vla/l9/data/chunk-000/episode_000000.parquet").is_file()
        and Path("data/humano_l9/skills/episode_000002.json").is_file(),
        "requires exported data_vla/l9 episode 0 and L-9 skill",
    )
    def test_extract_live_proprio46_matches_exported_parquet_frame0(self):
        import json
        from partymimic.evokeypoint.openlambda_adapter import load_sparse5_parquet

        manifest = json.loads(Path("data_vla/l9/meta/collection_manifest.json").read_text())
        skill = json.loads(Path("data/humano_l9/skills/episode_000002.json").read_text())
        scene, _ = build_l9_scene_from_case(skill, manifest[0], Path("data/humano_l9"))
        live_p46 = extract_live_proprio46(scene)
        pq_p46 = load_sparse5_parquet(Path("data_vla/l9/data/chunk-000/episode_000000.parquet"))["proprio"][0]
        self.assertEqual(live_p46.shape, (46,))
        np.testing.assert_allclose(live_p46, pq_p46, atol=1e-5)

    @unittest.skipUnless(
        Path("/home/cxr0726/workspace/openlambda/.venv/bin/python").is_file(),
        "requires openlambda venv",
    )
    def test_mock_worker_subprocess_protocol(self):
        with Lambda0Sparse5Client(mock_policy=True) as client:
            self.assertTrue(client.info["mock"])
            self.assertEqual(client.info["proprio_dim"], 46)
            self.assertEqual(client.info["action_dim"], 53)
            self.assertFalse(client.info["rtc"])
            rgb = np.zeros((360, 640, 3), dtype=np.uint8)
            p46 = np.zeros(46, dtype=np.float32)
            act, ms, _ = client.predict(rgb, p46, "test task", ode_steps=4, seed=1)
            self.assertEqual(act.shape, (50, 53))
            self.assertTrue(np.isfinite(act).all())
            self.assertGreaterEqual(ms, 0.0)


if __name__ == "__main__":
    unittest.main()
