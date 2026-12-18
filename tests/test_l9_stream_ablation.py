"""Ablation parity with the two deployed endpoints and the shared-clock contract."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from partymimic.evokeypoint.l9.recovery_utils.stream import Queue, predict
from partymimic.evokeypoint.l9.vla_eval import apply_chunk_handoff
from partymimic.evokeypoint.vla_chunk import encode_chunk
from tools.eval import ablate_l9_stream as ab


class PairedReportTest(unittest.TestCase):
    def test_equal_totals_keep_both_gains_and_regressions(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            names, modes = ["one", "two"], ["native", "lock"]
            for arm in modes:
                for i, name in enumerate(names):
                    folder = out / arm / name
                    folder.mkdir(parents=True)
                    row = dict.fromkeys(ab.OUTCOMES, False)
                    row.update(
                        case=name,
                        mode=arm,
                        success=(arm == "lock") == (i == 0),
                        steps=11,
                        seed_base=10000 * (i + 1),
                        max_change_m=0,
                        max_project_m=0,
                        seconds=1,
                    )
                    ab.write_json(folder / "metadata.json", row)
            with patch("builtins.print"):
                ab.summarize(out, names, modes)
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual(report["modes"]["lock"]["success"], 1)
            self.assertEqual(
                report["comparisons"]["native_to_lock"],
                {"losses": ["two"], "gains": ["one"]},
            )


class ReferenceModesTest(unittest.TestCase):
    def test_flat_preserves_tail_after_an_interrupted_packet(self):
        packets = np.arange(150).reshape(3, 50)
        for t in (31, 40, 45):
            np.testing.assert_array_equal(
                ab.flatten(packets, t),
                np.r_[0:15, 50:65, 100 : 100 + (t - 30) + 10],
            )
        for t in (30, 46):
            with self.assertRaises(ValueError):
                ab.flatten(packets, t)

    def test_previously_consumed_frame_is_rewritten_only_without_lock(self):
        for arm in ("native", "lock"):
            q = ab.decode(self.y, self.imu, self.prev, ab.MODES[arm])
            flat = ab.flatten(np.stack([self.prev.pose, q.pose]), 28)
            previous_last_window = self.prev.pose[14:25]
            self.assertEqual(
                np.array_equal(previous_last_window, flat[14:25]), arm == "lock"
            )
            np.testing.assert_array_equal(flat[15:], q.pose[:23])

    def setUp(self):
        p = np.tile([0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0], (50, 6, 1))
        p[:, :, 0] = np.arange(50)[:, None] / 100
        p[:, 4:, 2] = 0.039
        self.prev = Queue(p, np.zeros((50, 2)))
        self.imu = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        incoming = p.copy()
        incoming[:, 2, 1] += 0.08
        incoming[:, 4:, 2] -= 0.01
        self.y = encode_chunk(incoming, np.ones((50, 2)), self.imu)

    def test_unlocked_decode_is_the_evaluator(self):
        p, h, _ = apply_chunk_handoff(
            self.y,
            self.imu,
            self.prev.pose,
            self.prev.hands,
            execute=15,
            blend=4,
            ankle_z_min=0.032,
        )
        for arm in ("native", "fk"):
            q = ab.decode(self.y, self.imu, self.prev, ab.MODES[arm])
            np.testing.assert_array_equal(q.pose, p)
            np.testing.assert_array_equal(q.hands, h)
            np.testing.assert_allclose(h[:4, 0], [0, 0.25, 0.75, 1])

    def test_locked_cosine_preserves_horizon_and_prediction_time(self):
        for arm in ("lock", "both_cos"):
            q = ab.decode(self.y, self.imu, self.prev, ab.MODES[arm])
            np.testing.assert_array_equal(q.pose[:10], self.prev.pose[15:25])
            np.testing.assert_array_equal(q.hands[:10], self.prev.hands[15:25])
            np.testing.assert_allclose(q.hands[10:14, 0], [0, 0.25, 0.75, 1])
            np.testing.assert_allclose(
                q.pose[10:14, 2, 1], [0, 0.02, 0.06, 0.08], atol=1e-10
            )
            np.testing.assert_allclose(q.pose[:, 0, 0], 0.15 + np.arange(50) / 100)
            self.assertGreaterEqual(q.pose[:, 4:, 2].min(), 0.032)

    def test_production_strict_queue_before_ik(self):
        scene = SimpleNamespace(
            data=SimpleNamespace(xquat=self.imu[None, 3:]), body_ids=[0]
        )
        client = Mock()
        client.predict.return_value = self.y, 0.0, 0.0
        with patch(
            "partymimic.evokeypoint.l9.recovery_utils.stream.extract_live_proprio46",
            return_value=np.zeros(46),
        ):
            expected, _ = predict(scene, Mock(), client, 5, self.prev.tail(15))
        q = ab.decode(self.y, self.imu, self.prev, ab.MODES["strict"])
        np.testing.assert_array_equal(q.pose, expected.pose)
        np.testing.assert_array_equal(q.hands, expected.hands)

    def test_interior_blend_only_changes_student_switches(self):
        scene = SimpleNamespace(
            data=SimpleNamespace(xquat=self.imu[None, 3:]), body_ids=[0]
        )
        client = Mock()
        client.predict.return_value = self.y, 0.0, 0.0
        with patch(
            "partymimic.evokeypoint.l9.recovery_utils.stream.extract_live_proprio46",
            return_value=np.zeros(46),
        ):
            tail = self.prev.tail(25)
            student, _ = predict(scene, Mock(), client, 1, tail, interior_blend=True)
            np.testing.assert_allclose(
                student.hands[10:14, 0], [0.05792, 0.31744, 0.68256, 0.94208]
            )
            original, _ = predict(
                scene, Mock(), client, 1, tail, handback=True, pose_blend=12
            )
            option, _ = predict(
                scene,
                Mock(),
                client,
                1,
                tail,
                handback=True,
                pose_blend=12,
                interior_blend=True,
            )
            np.testing.assert_array_equal(option.pose, original.pose)
            np.testing.assert_array_equal(option.hands, original.hands)

    def test_projection_only_starts_from_last_executed_row(self):
        scene = SimpleNamespace(
            data=SimpleNamespace(qpos=np.zeros(36)),
            root_qadr=0,
            q_indices=np.arange(7, 36),
        )
        w = np.arange(25 * 36, dtype=float).reshape(25, 36)

        def fake(scene, p, *, start_qpos):
            np.testing.assert_array_equal(start_qpos, w[14])
            self.assertEqual(len(p), 25)
            return p, w, {"ok": True}

        with patch.object(ab, "project_reference", side_effect=fake) as fn:
            ab.project(scene, self.prev, w, 15, ab.MODES["fk"])
            fn.assert_called_once()
            q, new = ab.project(scene, self.prev, w, 15, ab.MODES["lock"])
            self.assertIs(q, self.prev)
            self.assertIsNone(new)
