"""T2 delivery must survive a full second without requiring zero drift."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from partymimic.evokeypoint.t2 import collector, metrics, replay
from partymimic.evokeypoint.t2.plan import Segment


class RetentionTest(unittest.TestCase):
    def setUp(self):
        box = SimpleNamespace(xpos=np.zeros(3), xmat=np.eye(3))
        self.scene = SimpleNamespace(
            data=SimpleNamespace(body=lambda _: box),
            box_bounds=np.array([[-0.2, -0.2, 0.0], [0.2, 0.2, 0.1]]),
        )
        self.roots = np.tile([0, 0, 0.8, 1, 0, 0, 0], (60, 1))
        self.bottle = np.tile([0, 0, 0.125], (60, 1))
        self.bottle[:10, 2] += 0.3
        self.bottle[:10, 0] = np.linspace(-0.5, 0.0, 10)
        self.bottle[10:, 0] = np.linspace(0, 0.1, 50)
        self.peaks = np.zeros((60, 8))
        self.peaks[:10, metrics.RIGHT] = 2.0
        self.peaks[10:, metrics.BOTTOM] = 3.0

    def assess(self, gate="retained", *, full=True):
        with patch.object(metrics, "containment", return_value={"passed": full}):
            return metrics._assess(
                self.scene,
                self.roots,
                self.bottle,
                self.peaks,
                0.125,
                delivery_gate=gate,
            )

    def test_retained_while_rolling_strict_still_checks_speed(self):
        report = self.assess()
        self.assertTrue(report["accepted"])
        self.assertEqual(report["retained_ticks"], 50)
        self.assertGreater(report["terminal_peak_speed_mps"], 0.03)
        self.assertEqual(self.assess("strict")["failures"], ["settled"])
        self.assertEqual(
            self.assess(full=False)["failures"], ["full_object_containment"]
        )
        self.peaks[10, metrics.BOTTOM] = 0
        self.assertEqual(self.assess()["failures"], ["retained"])

    def test_bounce_reentry_or_hand_contact_restart_the_window(self):
        self.peaks[21:23, metrics.BOTTOM] = 0
        self.assertTrue(self.assess()["accepted"])
        self.peaks[23, metrics.BOTTOM] = 0
        self.assertEqual(self.assess()["failures"], ["retained"])
        self.peaks[23, metrics.BOTTOM] = 3
        self.bottle[24, 1] = 0.25
        self.assertEqual(self.assess()["failures"], ["retained"])
        self.bottle[24, 1] = 0
        self.peaks[24, metrics.OTHER] = 1
        self.assertEqual(self.assess()["failures"], ["retained"])
        self.peaks[24, metrics.OTHER] = 0
        self.peaks[-1, metrics.BOTTOM] = 0
        self.assertIn("released_on_bottom", self.assess()["failures"])

    def test_only_strict_retries_speed_failures(self):
        ref = Segment(np.zeros((60, 6, 7)), np.zeros((60, 36)), np.zeros((60, 2)))
        failed = {"accepted": False, "trial": {"failures": ["settled"]}}
        for gate, expected in (("retained", 0), ("strict", 50)):
            with patch.object(
                collector,
                "_rollout",
                side_effect=[(failed, None), ({"accepted": True}, None)],
            ) as run:
                segment, _, _, extra = collector._validate_candidate(
                    None, None, None, ref, 100, delivery_gate=gate
                )
                self.assertEqual(extra, expected)
                self.assertEqual(len(segment.cmd), 60 + expected)
                self.assertEqual(run.call_count, 1 + expected // 50)

    def test_all_certificates_use_the_same_gate(self):
        report = {
            "accepted": True,
            "deterministic": True,
            "trial": {"accepted": True},
            "replay": {"accepted": True},
            "reference_certificate": {"passed": True},
            "vla_replay": {
                "evaluated": True,
                "passed": True,
                "contract": replay.ACTION_CONTRACT,
                "variants": {
                    k: {"passed": True, "task": {"accepted": True}}
                    for k in ("50_15", "50_20")
                },
            },
        }
        replay.require_accepted(report)  # Old archives have no delivery gate.
        report["delivery_gate"] = "retained"
        with self.assertRaisesRegex(ValueError, "delivery gates"):
            replay.require_accepted(report)
        for row in [report["trial"], report["replay"]]:
            row["delivery_gate"] = "retained"
        for variant in report["vla_replay"]["variants"].values():
            variant["task"]["delivery_gate"] = "retained"
        replay.require_accepted(report)
        report["vla_replay"]["variants"]["50_20"]["task"]["delivery_gate"] = "strict"
        with self.assertRaisesRegex(ValueError, "delivery gates"):
            replay.require_accepted(report)
