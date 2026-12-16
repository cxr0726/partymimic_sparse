"""The checkpoint callback must preserve the evaluation groups and noise seeds."""

import unittest
from collections import Counter

import numpy as np

from tools.eval.eval_l9_checkpoint import AuditPolicy, fixed_panel


class Round1EvalTests(unittest.TestCase):
    def test_fixed_seeds_and_clips(self):
        rows = fixed_panel()["episodes"]
        self.assertEqual(
            Counter(r["group"] for r in rows),
            {"train50": 50, "val15": 15, "unseen20": 20, "p1a25": 25},
        )
        for group, base in (
            ("train50", 0),
            ("p1a25", 50),
            ("val15", 0),
            ("unseen20", 0),
        ):
            selected = [r for r in rows if r["group"] == group]
            for i, row in enumerate(selected, 1):
                self.assertEqual(row["seed_base"], (base + i) * 10000)
                self.assertEqual(row["max_steps"], 450 if group == "p1a25" else 1600)
        self.assertEqual(len({r["case"]["case"] for r in rows}), 110)
        clips = [r["case"]["p1a"] for r in rows if r["group"] == "p1a25"]
        self.assertEqual(len({p["parent_case"] for p in clips}), 25)
        self.assertNotIn("ep2_vla_0072", {p["parent_case"] for p in clips})

    def test_fingerprints_do_not_modify_the_command(self):
        result = (np.zeros((50, 53)), 0.0, 0.0)

        class Client:
            @staticmethod
            def predict(rgb, state, prompt, *, seed, ode_steps):
                return result

        client = AuditPolicy(Client())
        rgb = np.zeros((4, 4, 3), np.uint8)
        for value in (0, 1):
            rgb[0, 0, 0] = value
            self.assertIs(
                client.predict(rgb, np.zeros(46), "task", seed=10000, ode_steps=10),
                result,
            )
        a, b = client.queries
        self.assertEqual([k for k in a if a[k] != b[k]], ["rgb"])
