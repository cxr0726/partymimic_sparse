"""Keep retries, redraws and first-layout rates distinct in the live monitor."""

import unittest

from tools.data.monitor_pick_hold import classify


def attempt(key, backend, ok, draw=0):
    return {
        "id": key,
        "backend": backend,
        "draw": draw,
        "success": ok,
        "seed": 42 + draw,
    }


class TestMonitor(unittest.TestCase):
    def test_pending_and_rescued_first_layout(self):
        pending = attempt("apple_near_01", "gpu", False)
        gpu = attempt("apple_far_12", "gpu", False)
        cpu = attempt("apple_far_12", "cpu", True)
        first, lost, waiting, paired = classify([pending, cpu, gpu])
        self.assertEqual(first, [cpu])
        self.assertEqual(lost, [])
        self.assertEqual(waiting, [pending])
        self.assertEqual(paired, [(gpu, cpu)])

    def test_two_rejected_draws_then_success(self):
        rejected = [
            attempt("apple_far_00", backend, False, draw)
            for draw in range(2)
            for backend in ("gpu", "cpu")
        ]
        final = attempt("apple_far_00", "gpu", True, draw=2)
        first, lost, waiting, paired = classify([*rejected, final])
        self.assertEqual(first, [rejected[1]])
        self.assertEqual(lost, [rejected[1], rejected[3]])
        self.assertEqual(waiting, [])
        self.assertEqual(len(paired), 2)

    def test_mismatched_seed_and_duplicate_are_errors(self):
        gpu = attempt("can_near_05", "gpu", False)
        cpu = attempt("can_near_05", "cpu", True)
        with self.assertRaises(ValueError):
            classify([gpu, {**cpu, "seed": cpu["seed"] + 1}])
        with self.assertRaises(ValueError):
            classify([gpu, gpu])
