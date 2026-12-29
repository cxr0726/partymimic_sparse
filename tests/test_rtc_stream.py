"""CPU checks of RTC query, installation, and Sparse5 observation clocks."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from partymimic.evokeypoint.l9.strict_eval import rtc_stream as rtc
from partymimic.evokeypoint.vla_chunk import encode_chunk


class Rig:
    """One simulated root, a fake renderer and a prefix-preserving policy."""

    root_qadr = 0
    body_ids = (0,)
    q_indices = np.arange(7, 36)
    hand_q = np.arange(36, 50).reshape(2, 7)

    def __init__(self):
        q = np.zeros(50)
        q[:7] = [2, 3, 0.8, 1, 0, 0, 0]
        self.data = SimpleNamespace(qpos=q, xquat=q[None, 3:7], xmat=np.eye(3)[None])
        self.calls = []
        self.seeds = []
        self.audit = []
        self.corrupt = False

    def update_scene(self, data, *, camera):
        assert camera == "ego"
        self.tick = int(data.qpos[7])

    def render(self):
        return np.full((2, 2, 3), self.tick, dtype=np.uint8)

    def predict(
        self, rgb, proprio, instruction, *, seed, ode_steps, action_prefix_phys
    ):
        assert rgb[0, 0, 0] == proprio[0] == self.tick
        assert instruction == "pick" and ode_steps == 10
        idx = len(self.calls)
        self.calls.append((self.tick, seed, action_prefix_phys))
        pose = np.zeros((50, 6, 7))
        pose[:, :, 3] = 1
        pose[:, :, 0] = np.arange(50)[:, None] * 0.01
        pose[:, 0, 2] = 0.8
        pose[:, 3, 2] = 0.5 + idx * 0.1
        labels = encode_chunk(pose, np.full((50, 2), idx / 10), pose[0, 0])
        if action_prefix_phys is not None:
            labels[: len(action_prefix_phys)] = action_prefix_phys
            if self.corrupt:
                labels[0, -1] += 0.001
        return labels, 1.5, 2.0

    def project(self, scene, pose, *, start_qpos):
        self.seeds.append((len(pose), start_qpos[7]))
        result = pose.copy()
        result[:, 3, 2] += 0.005
        q = np.zeros((len(pose), 36))
        q[:, 7] = 100 * len(self.seeds) + np.arange(len(pose))
        return result, q, {"ok": True}

    def steps(self, cfg, n):
        return rtc.rtc_policy_steps(
            self,
            self,
            self,
            instruction="pick",
            seed0=1000,
            max_steps=n,
            cfg=cfg,
            audit_log=self.audit,
        )

    def run(self, cfg, n, turn=False):
        windows, hands = [], []
        with patch.object(rtc, "project_reference", self.project):
            for i, (w, h) in enumerate(self.steps(cfg, n)):
                windows.append(w)
                hands.append(h)
                self.data.qpos[7] += 1
                if turn:
                    # A different measured XY at every tick, and a quarter turn
                    # exactly at the second query but not when its result arrives.
                    self.data.qpos[0] += 0.1
                    yaw = np.pi / 2 if i + 1 == cfg.replan_period else 0
                    self.data.xquat[0] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        json.dumps(self.audit, allow_nan=False)
        return np.asarray(windows), np.asarray(hands)


class RtcTests(unittest.TestCase):
    def test_conditioning_does_not_change_lock_anchor_or_projection(self):
        for p, b in ((0, 4), (0, 0), (5, 4), (10, 4), (10, 0)):
            with self.subTest(prefix=p, blend=b):
                cfg = rtc.RtcConfig(
                    condition_prefix=p, seam_blend=b, blend_endpoints=True
                )
                rig = Rig()
                w, h = rig.run(cfg, 40, turn=True)
                self.assertEqual(rig.seeds, [(50, 0), (40, 134)])
                self.assertIsNone(rig.calls[0][2])
                prefix = rig.calls[1][2]
                if p:
                    self.assertEqual(prefix.shape, (p, 53))
                    # First P of the ten committed frames in the new yaw frame.
                    np.testing.assert_allclose(prefix[:, 1], -0.01 * np.arange(p))
                    np.testing.assert_allclose(prefix[:, 26], 0.505)
                else:
                    self.assertIsNone(prefix)
                self.assertEqual(rig.audit[1]["prefix_len"], p)
                self.assertEqual(rig.audit[1]["protected_len"], 10)
                self.assertEqual(rig.audit[1]["splice_tick"], 35)
                np.testing.assert_array_equal(w[1:, :-1], w[:-1, 1:])
                np.testing.assert_allclose(w[25, 0, 0, :2], [2.25, 3])
                np.testing.assert_array_equal(h[:35], 0)
                weights = np.array([0, 17 / 81, 64 / 81, 1]) if b else np.ones(4)
                np.testing.assert_allclose(h[35:39, 0], 0.1 * weights)
                np.testing.assert_allclose(h[39], 0.1)
                # The old tail is already projected. Project the blended poses
                # once more with the last locked configuration as the seed.
                np.testing.assert_allclose(
                    w[35:39, 0, 3, 2], 0.505 * (1 - weights) + 0.6 * weights + 0.005
                )

    def test_strict_windows_and_projection_seed(self):
        for period, delay in [(25, 0), (25, 7), (15, 0), (15, 8), (32, 8)]:
            with self.subTest(period=period, delay=delay):
                rig = Rig()
                cfg = rtc.RtcConfig(replan_period=period, sim_delay=delay)
                p = cfg.prefix_len
                w, h = rig.run(cfg, 2 * period + delay + 1)
                np.testing.assert_array_equal(w[1:, :-1], w[:-1, 1:])
                np.testing.assert_array_equal(h[: period + p], 0)
                np.testing.assert_allclose(h[period + p :], 0.1)
                self.assertEqual(
                    rig.seeds,
                    [
                        (50, 0),
                        (50 - p, 100 + period + p - 1),
                        (50 - p, 200 + period - 1),
                    ],
                )
                self.assertIsNone(rig.calls[0][2])
                for i, (query, seed, prefix) in enumerate(rig.calls[1:], 1):
                    self.assertEqual((query, seed), (i * period, 1000 + i))
                    self.assertEqual(prefix.shape, (p, 53))
                    self.assertEqual(prefix.dtype, np.float32)
                    self.assertEqual(rig.audit[i]["arrive_tick"], query + delay)
                    self.assertEqual(rig.audit[i]["strict_1d_violations"], 0)
                    self.assertLess(rig.audit[i]["prefix_recon_err_m"], 1e-6)

    def test_partial_lock_latches_yaw_and_reencodes_projected_queue(self):
        rig = Rig()
        w, h = rig.run(rtc.RtcConfig(sim_delay=7, lock_buffer=5), 39, turn=True)
        # At query 25 the old queue moves along world X and measured yaw is 90 deg.
        prefix = rig.calls[1][2]
        np.testing.assert_allclose(prefix[:, 0], 0, atol=1e-7)
        np.testing.assert_allclose(prefix[:, 1], -0.01 * np.arange(12), atol=1e-7)
        np.testing.assert_allclose(prefix[:, 26], 0.505)
        # Arrival at 32. Old 32..36 survive; new 37..42 use the query-time yaw.
        np.testing.assert_array_equal(w[32, :5], w[31, 1:6])
        np.testing.assert_allclose(w[32, 5, 0, :2], [2.25, 3.12])
        np.testing.assert_allclose(w[32, 5, 3, 2], 0.605)
        np.testing.assert_allclose(h[36:38, 0], [0, 0.1])
        self.assertEqual(rig.audit[1]["changed_overlap_frames"], 5)
        self.assertEqual(rig.audit[1]["strict_1d_violations"], 1)
        self.assertGreater(rig.audit[1]["overlap_max_delta_m"], 0)

    def test_zero_lock_keeps_xy_anchor_and_blends_use_interior_samples(self):
        for n in (0, 2, 4):
            with self.subTest(n=n):
                rig = Rig()
                w, h = rig.run(
                    rtc.RtcConfig(lock_buffer=0, seam_blend=n), 31, turn=True
                )
                self.assertIsNone(rig.calls[1][2])
                np.testing.assert_allclose(w[25, 0, 0, :2], [2.25, 3])
                self.assertTrue(np.all(np.diff(h[24 : 26 + n, 1]) > 0))
                self.assertAlmostEqual(h[25 + n, 1], 0.1)
                self.assertEqual(rig.audit[1]["changed_overlap_frames"], 10)

    def test_measured_arrival_does_not_advance_splice_and_overrun_fails(self):
        cfg = rtc.RtcConfig(sim_delay=7, lock_buffer=5, delay_mode="measured")
        rig = Rig()
        with patch.object(rtc, "perf_counter", side_effect=[0, 1, 2, 2.095]):
            w, _ = rig.run(cfg, 33)
        audit = rig.audit[1]
        self.assertAlmostEqual(audit["end_to_end_ms"], 95)
        self.assertEqual((audit["arrive_tick"], audit["splice_tick"]), (30, 37))
        self.assertEqual(audit["changed_overlap_frames"], 3)
        np.testing.assert_array_equal(w[30, :7], w[29, 1:8])
        # A single late tick already fails the minimum lock, even though d < P.
        with (
            patch.object(rtc, "perf_counter", side_effect=[0, 1, 2, 2.141]),
            self.assertRaisesRegex(RuntimeError, "overrun"),
        ):
            Rig().run(cfg, 35)

    def test_abort_before_install_and_worker_mismatch(self):
        rig = Rig()
        with patch.object(rtc, "project_reference", rig.project):
            stream = rig.steps(rtc.RtcConfig(sim_delay=7), 500)
            for _ in range(28):
                next(stream)
            stream.close()
        self.assertEqual(len(rig.calls), 2)
        self.assertEqual(len(rig.audit), 1)
        rig = Rig()
        rig.corrupt = True
        with self.assertRaisesRegex(ValueError, "conditioned prefix"):
            rig.run(rtc.RtcConfig(), 26)

    def test_reject_invalid_config(self):
        for values in [
            {"condition_prefix": -1},
            {"condition_prefix": 11},
            {"condition_prefix": True},
            {"condition_prefix": 5, "lock_buffer": 4},
            {"condition_prefix": 0, "replan_period": 39, "seam_blend": 4},
            {"replan_period": 30, "sim_delay": 11},
            {"replan_period": 25, "sim_delay": 13, "seam_blend": 4},
            {"replan_period": 5, "sim_delay": 5},
            {"lock_buffer": 11},
            {"seam_blend": 1},
            {"ode_steps": 0},
            {"ankle_z_min": float("nan")},
            {"delay_mode": "unknown"},
        ]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                rtc.RtcConfig(**values).validate()
        with self.assertRaisesRegex(ValueError, "training maximum"):
            rtc.RtcConfig(sim_delay=7).validate(training_max_delay=16)
