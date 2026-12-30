"""Protect the Pick-and-Hold collection contract and stratified redraws."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from partymimic.evokeypoint.pick_hold import batch


class BatchTest(unittest.TestCase):
    def test_redraw_keeps_grid_slot(self):
        for slot in range(480):
            a, b = [batch._proposal(2026123001, 120, slot, i) for i in (0, 1)]
            self.assertEqual(a["proposal_id"], b["proposal_id"])
            self.assertNotEqual(a["yaw"], b["yaw"])
            self.assertEqual(
                int((a["right"] - 0.05) * 15), int((b["right"] - 0.05) * 15)
            )
            if a["group"] == "far":
                self.assertEqual(
                    int((a["gap"] - 0.25) * 20), int((b["gap"] - 0.25) * 20)
                )
            else:
                self.assertEqual(b["goal_gap"], b["gap"])
            for row in (a, b):
                self.assertTrue(0.9 <= row["approach_scale"] <= 1.15)
                self.assertEqual(row["appearance_a"], 0)
                self.assertNotEqual(row["appearance_b"], row["appearance_c"])

    @patch("partymimic.evokeypoint.t2.replay.require_accepted")
    def test_reject_wrong_certificate_or_group(self, cert):
        row = batch._proposal(37, 120, 60, 0)
        win = {
            "certificates": {"max_qpos_error": 0},
            "selected": True,
            "nominal_ok": True,
            "ok": True,
            "hold": 120,
            "passed_2cm": 4,
            "cpu_recheck": True,
            "probes_2cm": {k: {"retained": True} for k in "abcd"},
            "station": {"walk_ticks": 100},
        }
        doc = {
            "accepted": True,
            "proposal": row,
            "settings": {},
            "search_backend": "gpu",
            "certification_backend": "cpu_onnx",
            "logs": [win],
        }
        batch._validate(doc, row, {})
        cert.assert_called_once_with(win["certificates"])
        for bad in (
            {"passed_2cm": 3},
            {"cpu_recheck": None},
            {"station": {"walk_ticks": 0}},
            {"hold": 99},
            {"certificates": {"max_qpos_error": 1e-10}},
        ):
            changed = deepcopy(doc)
            changed["logs"][-1].update(bad)
            with self.assertRaises(ValueError):
                batch._validate(changed, row, {})
        with self.assertRaises(ValueError):
            batch._validate(doc, batch._proposal(37, 120, 60, 1), {})
