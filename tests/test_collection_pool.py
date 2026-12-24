"""Exercise shared Sparse5 scheduling without a CUDA device or simulator."""

import argparse
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from partymimic.evokeypoint.collection_pool import (
    accepted_layouts,
    add_gpu_options,
    sparse5_service,
)


class CollectionPoolTest(unittest.TestCase):
    def test_priority_same_pool_fallback_and_exhaustion(self):
        order = []
        retry = threading.Event()

        def draw(index, cpu_fallback):
            order.append((index, cpu_fallback))
            if index == 3:
                # The other search is still running when this retry is submitted.
                self.assertTrue(retry.wait(timeout=5))
            if index == 4 and cpu_fallback:
                retry.set()
            return index not in (4, 2)

        with ThreadPoolExecutor(2) as pool:
            accepted = list(
                accepted_layouts(
                    pool,
                    draw,
                    [1, 3, 2, 4],
                    workers=2,
                    effort=lambda i: i,
                    redraw={4: 104, 2: None}.__getitem__,
                    cpu_fallback=True,
                )
            )
        self.assertCountEqual(accepted, [1, 3, 104])
        self.assertLess(order.index((4, True)), order.index((2, False)))
        self.assertEqual([i for i, cpu in order if cpu], [4, 2])
        self.assertIn((104, False), order)

    def test_service_error_is_not_a_failed_layout(self):
        calls = []

        def draw(index, retry):
            calls.append((index, retry))
            raise TimeoutError("service failed")

        with (
            ThreadPoolExecutor(1) as pool,
            self.assertRaisesRegex(TimeoutError, "service failed"),
        ):
            list(
                accepted_layouts(
                    pool,
                    draw,
                    [1, 2],
                    workers=1,
                    effort=int,
                    redraw=int,
                    cpu_fallback=True,
                )
            )
        self.assertEqual(calls, [(2, False)])

    def test_service_matches_controller_and_cpu_does_not_start_cuda(self):
        parser = argparse.ArgumentParser()
        add_gpu_options(parser)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("partymimic.evokeypoint.sparse5_gpu.Sparse5GpuService") as gpu,
        ):
            root = Path(directory)
            onnx = root / "test.onnx"
            with sparse5_service(None, 3, onnx, parser.parse_args([])) as service:
                self.assertIsNone(service)
                gpu.assert_not_called()
            onnx.with_suffix(".yaml").write_text(
                "observation: {proprio: {proprio: {history_steps: 10}}}\n"
                "motion: {future_steps: [-1,0,1,2,3,4,5,6,7,8,9]}\n"
            )
            weights = root / "test.pt"
            args = parser.parse_args(
                [
                    "--sparse5-pt",
                    str(weights),
                    "--gpu-device",
                    "cuda:1",
                    "--gpu-eager-geometry",
                ]
            )
            self.assertIs(sparse5_service(None, 3, onnx, args), gpu.return_value)
            gpu.assert_called_once_with(
                None, 3, weights, onnx, "cuda:1", (930, 80, 462), 100 * 1e-6, False
            )
