"""Tests of policy control from reset, scene independence and physical criteria."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from partymimic.evokeypoint.l9.strict_eval.stream import Queue
from partymimic.evokeypoint.pick_hold import checkpoint_eval as evaluate
from partymimic.evokeypoint.pick_hold import entries
from partymimic.evokeypoint.pick_hold.checkpoint_eval import (
    Ego,
    HoldMonitor,
    Policy,
    summarize,
)


class TestPickEval(unittest.TestCase):
    def test_disjoint_panel_and_spawn_consistency(self):
        panel = entries.read(entries.PANEL)
        instructions = {(c["asset"], c["instruction"]) for c in panel["cases"]}
        cases = entries.check_panel(panel, set(), instructions)
        self.assertEqual(len(cases), 50)
        self.assertTrue(all(case["training_start"] == 0 for case in cases))
        seen = {entries.layout_key(cases[0]["layout"])}
        with self.assertRaisesRegex(ValueError, "dataset layout"):
            entries.check_panel(panel, seen, instructions)
        panel["cases"][0]["spawn"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "Invalid reset"):
            entries.check_panel(panel, set(), instructions)

    def test_split_has_three_views_and_includes_program_walk(self):
        row = entries.read(entries.PANEL)["cases"][1]
        rows = [
            {
                **row,
                "source_episode_index": 0,
                "seed": seed,
                "split": "train",
                "ready": 250,
                "training_length": 300,
                "valid_sample_indices": list(range(296)),
            }
            for seed in (0, 1, 2)
        ]
        self.assertEqual(len(entries.check_split(rows, "train", 1)), 1)
        rows[2]["seed"] = 1
        with self.assertRaisesRegex(ValueError, "Invalid reset"):
            entries.check_split(rows, "train", 1)
        rows[2].update(seed=2, training_start=20)
        with self.assertRaisesRegex(ValueError, "Invalid reset"):
            entries.check_split(rows, "train", 1)

    def test_first_window_is_model_generated_then_preview_is_locked(self):
        panel = entries.read(entries.PANEL)
        case = {**panel["cases"][1], "ready_joints": panel["ready_joints"]}
        self.assertEqual(case["group"], "far")
        scene, ctrl, renderer, client, monitor = (Mock() for _ in range(5))
        scene.body_ids = [0]
        scene.data.xpos = np.array([case["spawn"][:3]])
        scene.data.time = 0.0
        scene.model.opt.timestep = 0.005
        ctrl.future = 10
        monitor.tick.return_value = False
        monitor.lift = False
        monitor.report.return_value = {}
        client.predict.return_value = (np.zeros((50, 53)), 0.0, 0.0)
        stats = {
            k: {"q01": [-1.0] * n, "scale": [1.0] * n}
            for k, n in (("action", 53), ("proprio", 46))
        }

        def step(*args, **kwargs):
            scene.data.xpos[0, 0] += 0.003 if scene.step.call_count <= 25 else -0.01

        scene.step.side_effect = step

        def query(scene, camera, policy, seed, tail, *, instruction):
            self.assertEqual(instruction, case["instruction"])
            offset = scene.step.call_count
            if offset == 0:
                ctrl.reset.assert_called_once()
                ctrl.act.assert_not_called()
                self.assertIsNone(tail)
            else:
                self.assertEqual(offset, 25)
                self.assertEqual(tail.pose[0, 0, 0], 25)
            policy.predict(
                np.ones((2, 2, 3)), np.ones(46), instruction, ode_steps=10, seed=seed
            )
            pose = np.zeros((50, 6, 7))
            pose[:, :, 3] = 1
            pose[:, 0, 0] = np.arange(50) + offset
            return Queue(pose, np.zeros((50, 2)))

        def project(scene, history, queue, count):
            if not scene.step.called:
                self.assertIsNone(history.locked_q)
            else:
                self.assertEqual(history.locked_q.shape, (10, 36))
            return queue, np.ones((count + 10, 36))

        with (
            patch.object(evaluate, "SingleScene", return_value=scene),
            patch.object(evaluate, "Sparse5Controller", return_value=ctrl),
            patch.object(evaluate, "HoldMonitor", return_value=monitor),
            patch.object(evaluate, "predict", side_effect=query),
            patch.object(evaluate, "project_queue", side_effect=project),
        ):
            result = evaluate.rollout(None, None, case, renderer, client, stats, 26)
        np.testing.assert_array_equal(scene.reset.call_args.args[0], case["spawn"])
        np.testing.assert_array_equal(
            ctrl.act.call_args_list[0].args[0][:, 0, 0], np.arange(11)
        )
        self.assertEqual(scene.step.call_count, 26)
        self.assertEqual(result["policy_start_tick"], 0)
        self.assertEqual([q["start_frame"] for q in result["queries"]], [0, 25])
        self.assertEqual(
            [q["seed"] for q in result["queries"]],
            [case["seed_base"], case["seed_base"] + 1],
        )
        self.assertEqual(result["split"], "eval")
        self.assertAlmostEqual(result["max_forward_m"], 0.075)
        self.assertAlmostEqual(result["initial_gap_m"] - result["final_gap_m"], 0.065)

    def test_observation_is_live_and_diagnostics_do_not_clip(self):
        renderer = Mock()
        renderer.render.side_effect = lambda q: q
        camera = Ego(renderer)
        data = SimpleNamespace(qpos=np.ones(5))
        camera.update_scene(data, camera="ego")
        data.qpos.fill(3)
        np.testing.assert_array_equal(camera.render(), np.ones(5))
        camera.update_scene(data, camera="ego")
        np.testing.assert_array_equal(camera.render(), np.full(5, 3))
        stats = {
            k: {"q01": [-1.0] * n, "scale": [1.0] * n}
            for k, n in (("action", 53), ("proprio", 46))
        }
        client = Mock()
        client.predict.return_value = (np.zeros((50, 53)), 0.0, 0.0)
        p = Policy(client, stats)
        state = np.zeros(46)
        state[28] = 8.5
        state[29] = 10.0
        p.predict(np.zeros((2, 2, 3)), state, "pick", ode_steps=10, seed=2)
        self.assertEqual(p.queries[-1]["max_abs_left_fingers"], 8.5)
        self.assertEqual(client.predict.call_args.args[1][28], 8.5)

    def test_only_opposed_free_stable_lift_counts(self):
        m = HoldMonitor.__new__(HoldMonitor)
        m.steps = m.longest = m.table_N = 0
        m.success = m.fall = m.lift = False
        m.slip = m.drift = None
        m.base, m.target = 0, 1
        m.loads = np.zeros((4, 6))
        m.world, m.local = [], []
        m.bottom = lambda s: 0.055
        scene = SimpleNamespace(
            asset="apple",
            body_ids=[0, 0, 0, 2],
            data=SimpleNamespace(
                qpos=np.ones(4),
                xmat=np.tile(np.eye(3).reshape(1, 9), (3, 1)),
                xpos=np.ones((3, 3)),
            ),
        )
        m.loads[0, 0] = m.loads[1, 1] = 1.0
        self.assertFalse(m.tick(scene))
        self.assertFalse(m.lift)
        m.loads[0, 1] = 1.0
        m.loads[3, 4] = 0.1
        self.assertFalse(m.tick(scene))
        self.assertFalse(m.lift)
        m.loads[3, 4] = 0.0
        for _ in range(99):
            self.assertFalse(m.tick(scene))
        scene.data.xpos[1, 0] += 0.012
        self.assertFalse(m.tick(scene))
        scene.data.xpos[1, 0] -= 0.012
        for _ in range(49):
            self.assertFalse(m.tick(scene))
        self.assertTrue(m.tick(scene))
        row = {**m.report(), "asset": "apple", "group": "far"}
        self.assertTrue(row["success"])
        groups = summarize(
            [
                row,
                {
                    **row,
                    "success": False,
                    "reason": "fall",
                    "fall": True,
                    "group": "near",
                },
            ]
        )
        self.assertEqual(groups["val"]["success_rate"], 0.5)
        self.assertEqual(groups["apple_far"]["success"], 1)
        self.assertEqual(groups["near"]["falls"], 1)
