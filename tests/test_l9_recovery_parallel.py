"""A shared inference process must never mix seeds or advance another simulator."""

import unittest
from types import SimpleNamespace

from partymimic.evokeypoint.l9.recovery_utils.parallel import (
    predict_group,
    shared_rollouts,
)


class _Policy:
    def predict(self, rgb, state, text, *, seed, ode_steps):
        return (rgb, state, text, seed, ode_steps), 2.0, 1.0

    def predict_batch(self, images, states, text, *, seeds, ode_steps):
        return (
            [
                (x, y, text, s, ode_steps)
                for x, y, s in zip(images, states, seeds, strict=True)
            ],
            3.0,
            1.0,
        )


def _run(args, policy, case, seed):
    for t in range(3):
        y, _, _ = policy.predict(case["case"], t, "test", seed=seed + t, ode_steps=10)
        if y != (case["case"], t, "test", seed + t, 10):
            raise AssertionError("Response delivered to another environment")
    return {"case": case["case"], "p0_passed": seed % 2 == 0}


class ParallelTests(unittest.TestCase):
    def test_requests(self):
        requests = [(9, 1, "test", 47, 10), (8, 2, "test", 33, 10)]
        answers = predict_group(_Policy(), requests)
        self.assertEqual([a[0] for a in answers], requests)
        with self.assertRaises(ValueError):
            predict_group(_Policy(), requests + [(1, 3, "test", 33, 9)])

    def test_stop_at_exact_success_count(self):
        args = SimpleNamespace(workers=3, batch_inference=True, target_passed=4)
        jobs = [({"case": str(i)}, i) for i in range(1, 15)]
        rows = list(shared_rollouts(_Policy(), _run, args, jobs))
        self.assertEqual(sorted(x["case"] for x in rows), list("12345678"))
        self.assertEqual(sum(row["p0_passed"] for row in rows), 4)
