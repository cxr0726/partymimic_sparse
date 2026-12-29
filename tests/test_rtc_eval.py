"""RTC protocol, audit, and process-boundary regression tests without a GPU."""

import argparse
import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from partymimic.evokeypoint.l9 import vla_eval as ipc
from partymimic.evokeypoint.l9.strict_eval.rtc_eval import (
    ActionAudit,
    add_rtc_options,
    check_worker,
    resolve_rtc,
    rtc_manifest,
    summarize_rtc,
)


def parse(task, protocol, *args):
    parser = argparse.ArgumentParser()
    add_rtc_options(parser, task)
    return resolve_rtc(parser.parse_args(args, argparse.Namespace(protocol=protocol)))


class RTCBridgeTest(unittest.TestCase):
    def test_condition_prefix_and_endpoint_flags(self):
        with patch.dict(os.environ, {}, clear=True):
            args = ["--condition-prefix", "5", "--seam-blend", "4", "--blend-endpoints"]
            cfg = parse("L9", "rtc_sync", *args)
            meta = rtc_manifest(cfg, {"rtc_max_delay": 18})["rtc"]
            self.assertEqual(meta["prefix_len"], 5)
            self.assertEqual(meta["protected_len"], 10)
            self.assertTrue(meta["blend_endpoints"])
            self.assertFalse(parse("L9", "rtc_sync").blend_endpoints)
            with self.assertRaisesRegex(ValueError, "RTC options"):
                parse("L9", "strict25", "--condition-prefix", "0")
            with self.assertRaisesRegex(ValueError, "RTC options"):
                parse("L9", "strict25", "--blend-endpoints")

    def test_protocol_and_checkpoint_limits(self):
        with patch.dict(os.environ, {}, clear=True):
            for task in ("L9", "T2"):
                self.assertIsNone(parse(task, "strict25"))
                self.assertEqual(parse(task, "rtc_sync").prefix_len, 10)
                async_cfg = parse(task, "rtc_async")
                self.assertEqual(async_cfg.prefix_len, 17)
                self.assertEqual(async_cfg.seam_blend, 0)
                with self.assertRaisesRegex(ValueError, "training maximum"):
                    rtc_manifest(async_cfg, {"rtc_max_delay": 16})
                with self.assertRaisesRegex(ValueError, "trained"):
                    rtc_manifest(async_cfg, {"rtc_max_delay": 0})
                pinned = rtc_manifest(async_cfg, {"rtc_max_delay": 18})
                with self.assertRaisesRegex(ValueError, "disagree"):
                    check_worker({"rtc_training_max_delay": 17}, pinned)
                check_worker({"rtc_training_max_delay": 18}, pinned)
            for name, args in (
                ("strict25", ["--lock-buffer", "4"]),
                ("rtc_sync", ["--sim-delay", "2"]),
                ("rtc_async", ["--sim-delay", "0"]),
                ("rtc_sync", ["--delay-mode", "measured"]),
            ):
                with self.assertRaises(ValueError):
                    parse("L9", name, *args)
        with patch.dict(
            os.environ, {"T2_RTC_SIM_DELAY": "8", "T2_RTC_LOCK_BUFFER": "5"}, clear=True
        ):
            self.assertEqual(parse("T2", "rtc_async").prefix_len, 13)
            self.assertEqual(parse("L9", "rtc_async").prefix_len, 17)
            self.assertEqual(
                parse("T2", "rtc_async", "--lock-buffer", "10").prefix_len, 18
            )

    def test_worker_packet_does_not_change_without_prefix(self):
        client = ipc.Lambda0Sparse5Client.__new__(ipc.Lambda0Sparse5Client)
        client.info = {"rtc_training_max_delay": 18}
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        prefix = np.arange(12 * 53, dtype=float).reshape(12, 53)
        for rows in (None, prefix):
            request, response = io.BytesIO(), io.BytesIO()
            client._proc = SimpleNamespace(stdin=request, stdout=response)
            ipc._write_packet(
                response,
                {"status": "ok", "infer_ms": 1, "action_backend": "combined"},
                payload=np.zeros((50, 53), dtype=np.float32).tobytes(),
            )
            response.seek(0)
            client.predict(rgb, np.zeros(46), "go", action_prefix_phys=rows)
            request.seek(0)
            header, raw = ipc._read_packet(request)
            self.assertEqual(client.last_backend, "combined")
            if rows is None:
                self.assertNotIn("prefix_len", header)
                self.assertEqual(raw, rgb.tobytes())
            else:
                self.assertEqual(header["prefix_len"], 12)
                self.assertEqual(raw, rgb.tobytes() + prefix.astype("<f4").tobytes())
        for bad in (np.zeros((19, 53)), np.zeros((15, 54)), np.full((10, 53), np.nan)):
            with self.assertRaises(ValueError):
                client.predict(rgb, np.zeros(46), "go", action_prefix_phys=bad)

    def test_in_flight_queries_do_not_receive_old_execution_stats(self):
        audit = ActionAudit(None, {"q01": [-1] * 53, "scale": [1] * 53})
        audit.queries = [{"action_backend": "combined"} for _ in range(2)]
        audit.record_scale(np.zeros((50, 53)), np.full((5, 53), 2))
        events = [{"query_tick": 0}]
        pose = np.zeros((11, 6, 7))
        pose[:, :, 3] = 1
        pose[0, 5, 3:5] = 0.5**0.5
        list(audit.track_executed([(pose, None)], events))
        self.assertNotIn("start_frame", audit.queries[1])
        np.testing.assert_allclose(events[0]["executed_max_abs_z49_z50"], [0, 1])
        report = summarize_rtc([{"rtc_audit": events, "queries": audit.queries}])
        self.assertEqual(report["installations"], 0)
        self.assertEqual(report["strict_1d_violations"], 0)
        self.assertEqual(report["prefix_max_abs_z"], 2)
        self.assertEqual(report["backend_queries"], {"combined": 2})
