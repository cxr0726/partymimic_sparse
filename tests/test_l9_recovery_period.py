"""Causal 50/15 and 50/25 recovery, including off-grid VLA handbacks."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from partymimic.evokeypoint.l9.recovery_utils.monitor import Event
from partymimic.evokeypoint.l9.recovery_utils.rollout import (
    Engine,
    Trace,
    project_queue,
)
from partymimic.evokeypoint.l9.recovery_utils.stream import HANDOVER, LOOKAHEAD, Queue
from partymimic.evokeypoint.l9.vla_eval import build_l9_scene_from_case
from partymimic.evokeypoint.vla_chunk import encode_chunk
from tools.eval.recover_l9_vla import baseline, stream_hash

ROOT = Path("data/humano_l9")
ONNX = Path("results/humano_a3/sparse5.onnx")
SKILL = ROOT / "skills/episode_000002.json"


class CachePeriodTest(unittest.TestCase):
    def test_delivery_timeout_rewinds_to_opening_unless_a_more_specific_fault_exists(
        self,
    ):
        monitor = SimpleNamespace(
            stage="delivery",
            success=False,
            events=[],
            timeout=lambda t: Event(t, "delivery", "timeout"),
        )
        trace = Trace(monitor, release_t=900)
        self.assertEqual(trace.event(), Event(900, "delivery", "release_not_settled"))
        monitor.success = True
        self.assertEqual(trace.event().reason, "timeout")
        monitor.success = False
        monitor.events.append(Event(910, "delivery", "missed_basket"))
        self.assertEqual(trace.event(), monitor.events[0])

    def test_old_cache_only_allows_15(self):
        meta = dict.fromkeys(
            (
                "case",
                "layout",
                "seed_base",
                "model",
                "stats_sha256",
                "onnx_sha256",
                "mode",
                "instruction",
                "max_steps",
            )
        )
        meta["case"] = "test"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test"
            path.mkdir()
            (path / "metadata.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "blending differ"):
                baseline(
                    SimpleNamespace(period=15, interior_blend=True),
                    None,
                    None,
                    SimpleNamespace(cache=Path(tmp), native_archive=None),
                    None,
                    meta,
                )
            with self.assertRaisesRegex(ValueError, "periods differ"):
                baseline(
                    SimpleNamespace(period=25),
                    None,
                    None,
                    SimpleNamespace(cache=Path(tmp), native_archive=None),
                    None,
                    meta,
                )


@unittest.skipUnless(SKILL.exists() and ONNX.exists(), "Needs L-9 assets")
class PeriodTest(unittest.TestCase):
    def setUp(self):
        self.scene, _ = build_l9_scene_from_case(
            json.loads(SKILL.read_text()), {"episode": 2, "seed": 301}, ROOT
        )
        self.pose = np.tile(self.scene.keypoints(), (50, 1, 1))
        self.renderer = Mock()
        self.renderer.render.return_value = np.zeros((360, 640, 3), np.uint8)
        self.labels = encode_chunk(
            self.pose, np.zeros((50, 2)), self.pose[0, 0]
        ).astype(np.float32)

    def test_invalid_period(self):
        with self.assertRaisesRegex(ValueError, "15 or 25"):
            Engine(self.scene, ONNX, seed=1, period=45)

    def test_interior_blend_replays_all_four_mixed_rows_and_preview(self):
        engine = Engine(self.scene, ONNX, seed=91, period=25, interior_blend=True)
        client = Mock()
        incoming = self.labels.copy()
        incoming[:, -1] = 1.0
        incoming[:, 24] += 0.01  # right wrist X
        client.predict.side_effect = [(self.labels, None, None), (incoming, None, None)]
        labels = []
        trace = engine.student(engine.start(), client, self.renderer, 50, record=labels)
        np.testing.assert_allclose(
            trace.arrays().hands[35:39, 1], [0.05792, 0.31744, 0.68256, 0.94208]
        )
        replay = engine.archived(
            labels, native=False, steps=50, expected=[x.actual for x in trace.rows]
        )
        self.assertEqual(stream_hash(trace), stream_hash(replay))
        np.testing.assert_array_equal(trace.locked_q, replay.locked_q)

    def test_archive_matches_every_emitted_frame_and_terminal_lookahead(self):
        for period in (15, 25):
            with self.subTest(period=period):
                e = Engine(self.scene, ONNX, seed=91, period=period)
                client = Mock()
                client.predict.return_value = (self.labels, None, None)
                labels = []
                steps = period * 2 + 4
                trace = e.student(
                    e.start(), client, self.renderer, steps, record=labels
                )
                self.assertEqual(
                    [c.kwargs["seed"] for c in client.predict.call_args_list],
                    [91, 92, 93],
                )
                replay = e.archived(
                    labels,
                    native=False,
                    steps=steps,
                    expected=[x.actual for x in trace.rows],
                )
                self.assertEqual(stream_hash(trace), stream_hash(replay))
                np.testing.assert_array_equal(trace.locked_q, replay.locked_q)

    def test_handback_takes_a_fresh_observation_and_cannot_revise_committed_rows(self):
        e = Engine(self.scene, ONNX, seed=123, period=25)
        t = e.start()
        # This node, like a repair endpoint, is deliberately not on the
        # original 25-tick query grid. Only the right hand is released.
        old = Queue(self.pose.copy(), np.tile([0.0, 1.0], (50, 1)))
        old, w = project_queue(self.scene, old, None, 27)
        e.execute(t, old, 27, w)
        node = e.fork(t)
        client = Mock()
        client.predict.return_value = (self.labels, None, None)
        proof = {}
        t = e.student(
            t, client, self.renderer, 27 + 26, handback=True, handback_audit=proof
        )
        self.assertEqual(proof["seed"], 124)
        self.assertEqual(len(proof["prediction_sha256"]), 64)
        self.assertEqual(client.predict.call_count, 2)
        self.assertEqual(self.renderer.render.call_count, 2)
        np.testing.assert_array_equal(
            t.arrays().pose[27:37], node.tail.pose[:LOOKAHEAD]
        )
        np.testing.assert_array_equal(
            t.arrays().hands[27:37], node.tail.hands[:LOOKAHEAD]
        )
        self.assertEqual(t.rows[27 + LOOKAHEAD + HANDOVER].hands[1], 0.0)
        fork = e.restore(t, node)
        wrong = Queue(node.tail.pose.copy(), node.tail.hands.copy())
        wrong.hands[9, 1] = 0.0
        with self.assertRaisesRegex(ValueError, "committed"):
            e.execute(fork, wrong, 1, np.vstack((w[27:], w[-1])))
        self.assertEqual(len(fork.rows), 27)
