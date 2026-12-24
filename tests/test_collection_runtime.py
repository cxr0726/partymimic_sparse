"""Reuse compiled layouts without carrying a controller state into the next trial."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from partymimic.evokeypoint import collection_runtime
from partymimic.evokeypoint.l9.collector import L9CollectionRuntime
from partymimic.evokeypoint.t2 import DEFAULT_ONNX
from partymimic.evokeypoint.t2.collector import T2CollectionRuntime
from partymimic.evokeypoint.t2.scene import ASSET_DIR, HUSCALE_DIR, default_anchors


class CollectionRuntimeTest(unittest.TestCase):
    def test_separate_search_and_certification_and_invalidate_geometry(self):
        gpu = Mock()
        rt = L9CollectionRuntime(gpu)
        onnx = Path("example.onnx")
        with self.assertRaises(ValueError):
            rt.cpu_controller(onnx, None)
        with (
            patch(
                "partymimic.evokeypoint.l9.collector.L9Scene",
                side_effect=lambda *a, **kw: Mock(),
            ),
            patch.object(
                collection_runtime,
                "Sparse5Controller",
                side_effect=lambda *a, **kw: Mock(),
            ) as ctor,
        ):
            scene, search = rt.prepare(".", {"a": 1}, (1, 2), onnx)
            ctor.assert_called_once_with(onnx, scene, predictor=gpu)
            cpu = rt.cpu_controller(onnx, scene)
            self.assertIsNot(cpu, search)
            ctor.assert_called_with(onnx, scene)
            replay, fallback = rt.prepare(".", {"a": 2}, (1, 2), onnx, use_cpu=True)
            self.assertIs(replay, scene)
            scene.set_layout.assert_called_once_with({"a": 2})
            self.assertIs(fallback, cpu)
            cpu.reset.assert_called_once()
            self.assertIs(rt.prepare(".", {}, (1, 2), onnx)[1], search)
            self.assertEqual(search.reset.call_count, 2)
            self.assertEqual(ctor.call_count, 2)
            other, _ = rt.prepare(".", {}, (2, 2), onnx)
            self.assertIsNot(other, scene)
            self.assertIsNot(rt.cpu_controller(onnx, other), cpu)
            with self.assertRaises(ValueError):
                rt.cpu_controller(onnx, scene)
            with self.assertRaises(ValueError):
                rt.cpu_controller("another.onnx", other)

    @unittest.skipUnless(
        DEFAULT_ONNX.is_file()
        and (ASSET_DIR / "resources/robots/g1_sonic/g1_29dof_with_hand.xml").is_file()
        and (HUSCALE_DIR / "tasks/task2/scene_room.xml").is_file(),
        "requires local T2, G1 and Sparse5 assets",
    )
    def test_t2_a_b_a_no_history_leak(self):
        rt = T2CollectionRuntime()
        anchors = default_anchors()
        spawn = [-2.8, -3.0, 0.78, 1, 0, 0, 0]

        def start(layout):
            scene, policy = rt.prepare(layout, spawn, DEFAULT_ONNX)
            self.assertTrue(policy.fresh)
            initial = scene.snapshot()
            command = np.repeat(scene.keypoints()[None], policy.future + 1, axis=0)
            scene.step(policy.act(command), [0, 0.8])
            return scene, policy, initial, scene.snapshot()

        first = start(anchors)
        moved = default_anchors()
        moved["bottle"][1] -= 0.25
        second = start(moved)
        again = start(anchors)
        self.assertIs(first[0], second[0])
        self.assertIs(first[1], again[1])
        self.assertFalse(np.array_equal(first[2], second[2]))
        for a, b in zip(first[2:], again[2:], strict=True):
            np.testing.assert_array_equal(a, b)
