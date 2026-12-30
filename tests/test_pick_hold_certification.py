"""Keep GPU proposals, CPU evidence and failed searches separate."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from partymimic.evokeypoint.pick_hold import replay
from partymimic.evokeypoint.pick_hold.plan import Layout


class TestAppleSearchBranches(unittest.TestCase):
    def test_each_offset_has_a_private_cache_and_terminal_replay_starts_fresh(self):
        scene = object()
        ctrl = SimpleNamespace(future=10)
        sim = SimpleNamespace(
            cache=SimpleNamespace(
                scene=scene, controller=ctrl, initial_state=np.zeros(2)
            ),
            measure_loads=None,
            observe=None,
        )
        plan = SimpleNamespace(cmd=object(), hand=object(), reach=148)
        offsets = [[-0.02, 0], [0.02, 0], [0, -0.02], [0, 0.02]]
        states = [(xy, np.array(xy)) for xy in offsets]
        branches = {}
        made = []

        def make(sc, controller, initial, *_):
            cached = SimpleNamespace()
            cached.cache = SimpleNamespace(
                compatible=lambda s, c, v: (
                    s is sc and c is controller and np.array_equal(v, initial)
                )
            )
            cached.run = Mock(return_value=SimpleNamespace(resumed_at=0))
            made.append(cached)
            return cached

        with (
            patch.object(replay, "apple_probe_states", return_value=states),
            patch.object(replay, "FrozenTrials", side_effect=make),
            patch.object(replay, "metrics", return_value={}),
            patch.object(replay, "_probe_report", side_effect=dict),
        ):
            replay.apple_probes(sim, plan, branches)
            replay.apple_probes(sim, plan, branches)
            self.assertEqual(len(made), 4)
            for i, branch in enumerate(made):
                self.assertIs(branches[tuple(offsets[i])], branch)
                self.assertEqual(branch.run.call_count, 2)
                branch.run.assert_called_with(plan.cmd, plan.hand, checkpoints=(138,))
            states[2] = (offsets[2], np.ones(2))
            replay.apple_probes(sim, plan, branches)
            self.assertEqual(len(made), 5)
            self.assertIs(branches[tuple(offsets[2])], made[-1])
            replay.apple_probes(sim, plan)
            self.assertEqual(len(made), 9)
            for branch in made[-4:]:
                branch.run.assert_called_once_with(plan.cmd, plan.hand, checkpoints=())


class TestCertification(unittest.TestCase):
    def setUp(self):
        self.layout = Layout("apple")
        self.scene = Mock(
            asset="apple",
            table_top_z=self.layout.height,
            initial_anchors={"apple": np.r_[self.layout.object_xy(), 0, 1, 0, 0, 0]},
        )
        self.gpu = SimpleNamespace(scene=self.scene, future=10)
        self.cpu = SimpleNamespace(scene=self.scene, future=10, session=Mock())
        self.cpu.session.get_providers.return_value = ["CPUExecutionProvider"]
        self.plan = SimpleNamespace(cmd=object(), hand=object(), q=object(), close=85)
        self.gpu_trial = SimpleNamespace(rows=[{"state": [11.0]}], resumed_at=25)
        self.cpu_trial = SimpleNamespace(rows=[{"state": [22.0]}], resumed_at=0)
        self.winner = {
            "name": "oblique",
            "selected": True,
            "trial_index": 1,
            "resumed_at": 25,
            "ok": True,
            "nominal_ok": True,
            "passed_2cm": 4,
            "probe_minimum": 4,
        }
        self.logs = [{"nominal_ok": False, "resumed_at": 0}, self.winner]
        self.sim = Mock()
        self.sim.cache.scene = self.scene
        self.sim.cache.controller = self.cpu
        self.sim.run.return_value = self.cpu_trial
        self.probes = {
            i: {"retained": True, "preclose_shift_m": 0.004} for i in range(4)
        }
        self.certificate = {"accepted": True}

    def collect(self):
        base = SimpleNamespace(close=88)
        station = {"walk_ticks": 100}
        with (
            patch.object(replay, "reset_station"),
            patch.object(replay, "monitor", return_value=(None, None)),
            patch.object(replay, "walk_to_pick", return_value=(base, station)),
            patch.object(
                replay, "FrozenTrials", side_effect=[Mock(), self.sim]
            ) as make,
            patch.object(
                replay, "_select", return_value=(self.plan, self.gpu_trial, self.logs)
            ) as select,
            patch.object(replay, "clear_apple_view") as detour,
            patch.object(
                replay,
                "metrics",
                return_value={
                    "ok": True,
                    "preclose_shift_m": 0.003,
                    "palm_p90_m": 0.01,
                    "slip_p90_m": 0.005,
                },
            ) as measure,
            patch.object(replay, "apple_probes", return_value=self.probes),
            patch.object(
                replay, "certify_replay", return_value=self.certificate
            ) as cert,
        ):
            plan, trial, logs = replay.search(
                self.scene,
                self.gpu,
                self.layout,
                station=self.layout,
                certifier=self.cpu,
                balanced=True,
                require_all=True,
            )
        self.assertIs(plan, self.plan)
        select.assert_called_once()
        detour.assert_not_called()
        winner = logs[-1]
        self.assertEqual(winner["name"], "oblique")
        self.assertEqual(winner["station"], station)
        if self.winner["ok"]:
            self.assertEqual(make.call_count, 2)
            self.assertIs(make.call_args.args[1], self.cpu)
            self.assertIs(make.call_args.args[2], make.call_args_list[0].args[2])
            self.sim.run.assert_called_once_with(plan.cmd, plan.hand, checkpoints=(50,))
            self.assertIs(trial, self.cpu_trial)
            self.assertEqual(measure.call_args.kwargs["nominal_close"], base.close)
            self.assertIs(winner["search_result"], self.winner)
        else:
            self.assertEqual(make.call_count, 1)
            self.assertIs(trial, self.gpu_trial)
            self.sim.run.assert_not_called()
        return winner, cert

    def test_cpu_trajectory_used_for_determinism_and_export(self):
        result, cert = self.collect()
        self.assertTrue(result["cpu_recheck"])
        self.assertEqual(
            result["search_summary"],
            {
                "candidates": 2,
                "nominal_ok": 1,
                "resumed_candidates": 1,
                "reused_ticks": 25,
                "accepted": True,
            },
        )
        self.assertIs(cert.call_args.args[1], self.cpu)
        self.assertIs(cert.call_args.args[3], self.plan.cmd)
        self.assertIs(cert.call_args.args[4], self.plan.hand)
        self.assertIs(cert.call_args.args[5], self.plan.q)
        np.testing.assert_array_equal(cert.call_args.kwargs["expected_qpos"], [[22.0]])

    def test_gpu_rejection_skips_certificate(self):
        self.winner.update(ok=False, passed_2cm=3)
        result, cert = self.collect()
        self.assertFalse(result["ok"])
        self.assertIsNone(result["cpu_recheck"])
        cert.assert_not_called()

    def test_cpu_probe_failure_overrides_search(self):
        self.probes[0]["retained"] = False
        result, cert = self.collect()
        self.assertEqual(result["passed_2cm"], 3)
        self.assertFalse(result["ok"])
        self.assertIs(result["cpu_recheck"], False)
        cert.assert_not_called()

    def test_failed_certificate_cannot_be_exported(self):
        self.certificate["accepted"] = False
        result, cert = self.collect()
        cert.assert_called_once()
        self.assertFalse(result["ok"])
        self.assertIs(result["cpu_recheck"], False)

    def test_invalid_certifiers_fail_before_search(self):
        for kwargs in (
            {},
            {"certifier": self.cpu, "certify": False},
            {"certifier": SimpleNamespace(scene=Mock(), future=10)},
            {
                "certifier": SimpleNamespace(
                    scene=self.scene, future=5, session=self.cpu.session
                )
            },
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replay.search(self.scene, self.gpu, self.layout, **kwargs)
