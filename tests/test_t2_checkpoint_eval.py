"""CPU-only T2 stream and acceptance tests without task assets or a policy server."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.l9.strict_eval import rollout as strict_rollout
from partymimic.evokeypoint.l9.strict_eval import rtc_stream
from partymimic.evokeypoint.t2 import checkpoint_eval as ev
from partymimic.evokeypoint.t2 import metrics
from partymimic.evokeypoint.vla_chunk import encode_chunk
from tools.eval import eval_t2_vla as cli

CASE = {
    "case": "val_0007",
    "split": "val",
    "episode_index": None,
    "anchors": {"bottle": [0.5, 0, 0]},
    "spawn": [0, 0, 0.78, 1, 0, 0, 0],
    "randomization": {"index": 7},
    "instruction": "Pick up the bottle and place it in the box.",
}


class Scene:
    root_qadr, bottle_qadr = 0, 50
    q_indices = np.arange(7, 36)
    hand_q = np.arange(36, 50).reshape(2, 7)
    body_ids = (0,)
    box_bounds = np.array([[-0.2, -0.2, 0], [0.2, 0.2, 0.2]])

    def __init__(self, outcome="success"):
        self.outcome = outcome
        self.set_layout = Mock()
        box = SimpleNamespace(xpos=np.zeros(3), xmat=np.eye(3))
        self.model = SimpleNamespace(
            opt=SimpleNamespace(timestep=0.005, cone=mj.mjtCone.mjCONE_ELLIPTIC),
            body=lambda name: SimpleNamespace(id=1),
            geom_bodyid=np.array([1]),
            geom_type=[mj.mjtGeom.mjGEOM_CYLINDER],
            geom_size=np.array([[0.045, 0.1, 0]]),
        )
        q = np.zeros(57)
        q[:7] = CASE["spawn"]
        q[50:53] = CASE["anchors"]["bottle"]
        self.data = SimpleNamespace(
            body=lambda name: box,
            qpos=q,
            xmat=np.eye(3)[None],
            xquat=q[None, 3:7],
            geom_xmat=np.eye(3)[None],
            geom_xpos=q[None, 50:53],
        )

    def step(self, action, hands, *, substep_observer):
        # Lift on frame 0, enter the box on frame 1, release on frame 2.
        q = self.data.qpos
        q[7] += 1
        tick = int(q[7])
        q[52] = 0.1
        if tick >= 2:
            q[50] = 0.155  # The cylinder just touches the inner wall.
        if tick == 3 and self.outcome == "fall":
            q[2] = 0.2
        self.loads = np.zeros(8)
        self.loads[metrics.RIGHT if tick <= 2 else metrics.BOTTOM] = 1
        for i in range(4):
            hit = self.outcome == "hit" and tick == 2 and i == 1
            self.loads[metrics.BOX] = 2 if hit else 0
            substep_observer(self, i)


class Renderer:
    def update_scene(self, data, *, camera):
        self.tick = int(data.qpos[7]) if camera == "ego" else 255

    def render(self):
        return np.full((2, 2, 3), self.tick, dtype=np.uint8)


class Policy:
    def __init__(self):
        self.calls = []

    def predict(self, rgb, proprio, instruction, *, ode_steps, seed):
        chunk = len(self.calls)
        self.calls.append((rgb, proprio, instruction, ode_steps, seed))
        pose = np.zeros((50, 6, 7))
        pose[:, :, 3] = 1
        pose[:, :, 0] = np.arange(50)[:, None] * 0.01
        pose[:, 0, 2] = 0.8
        pose[:, 3, 2] = 0.5 + 0.1 * chunk
        hands = np.zeros((50, 2))
        hands[:, 1] = 0.3 * chunk + np.arange(50) * 0.001
        return encode_chunk(pose, hands, pose[0, 0]), 1.5, 2.0


class T2CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.projections = []
        self.enter_patch(
            patch.object(strict_rollout, "project_reference", self.project)
        )

    def enter_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_async_rtc_uses_t2_instruction_and_installed_query(self):
        class RTCPolicy(Policy):
            def predict(self, *args, action_prefix_phys=None, **kwargs):
                result, ms, vram = super().predict(*args, **kwargs)
                if action_prefix_phys is not None:
                    result[:len(action_prefix_phys)] = action_prefix_phys
                return result, ms, vram

        self.enter_patch(patch.object(rtc_stream, "project_reference", self.project))
        cfg = rtc_stream.RtcConfig(replan_period=20, sim_delay=7, lock_buffer=5)
        scene, policy = Scene(), RTCPolicy()
        audits = []
        audit = ev.AuditPolicy(policy, {"q01": [-1.0] * 53, "scale": [1.0] * 53})
        steps = ev.policy_steps(scene, Renderer(), audit, CASE, 49, "rtc_async",
                                rtc=cfg, audit_log=audits)
        for _ in audit.track_executed(steps, audits):
            scene.data.qpos[7] += 1
        self.assertEqual([a["start_frame"] for a in audit.queries], [0, 27, 47])
        self.assertEqual([a["prefix_len"] for a in audit.queries], [0, 12, 12])
        self.assertEqual([a["splice_tick"] for a in audits], [0, 32, 52])
        self.assertTrue(all(c[2] == CASE["instruction"] for c in policy.calls))
        self.assertEqual([c[4] for c in policy.calls], [10_070_000, 10_070_001, 10_070_002])

    def project(self, scene, pose, *, start_qpos):
        # Distinguish projected rows from raw predictions and FK seeds from live state.
        self.projections.append((len(pose), start_qpos[7]))
        corrected = pose.copy()
        corrected[:, 3, 2] += 0.125
        q = np.zeros((len(pose), 36))
        q[:, 7] = 1000 * len(self.projections) + np.arange(len(pose))
        return corrected, q, {"ok": True}

    def stream(self, protocol, period):
        scene, client = Scene(), Policy()
        audited = ev.AuditPolicy(client)
        limit = period * 2 + 3
        stream = ev.policy_steps(scene, Renderer(), audited, CASE, limit, protocol)
        windows, hands = [], []
        for window, hand in stream:
            windows.append(window.copy())
            hands.append(hand.copy())
            scene.data.qpos[7] += 1
        self.assertEqual(np.shape(windows), (limit, 11, 6, 7))
        self.assertEqual(np.shape(hands), (limit, 2))
        self.assertEqual(len(client.calls), 3)
        for index, (args, log) in enumerate(
            zip(client.calls, audited.queries, strict=True)
        ):
            rgb, proprio, instruction, steps, seed = args
            np.testing.assert_array_equal(rgb, index * period)
            self.assertEqual(proprio.shape, (46,))
            self.assertEqual(proprio[0], index * period)
            np.testing.assert_array_equal(proprio[-3:], [0, 0, -1])
            self.assertEqual(
                (instruction, steps, seed),
                (CASE["instruction"], 10, 10_070_000 + index),
            )
            self.assertEqual(log["seed"], seed)
            self.assertEqual(log["rgb_sha256"], sha256(rgb.tobytes()).hexdigest())
            self.assertEqual(log["state_sha256"], sha256(proprio.tobytes()).hexdigest())
        return np.array(windows), np.array(hands)

    def test_strict_50_25_locks_projected_lookahead_and_hands(self):
        windows, hands = self.stream("strict25", 25)
        self.assertEqual(self.projections, [(35, 0), (25, 1034), (3, 2024)])
        np.testing.assert_array_equal(windows[1:, :-1], windows[:-1, 1:])
        np.testing.assert_allclose(windows[25:35, 0, 3, 2], 0.625)
        np.testing.assert_allclose(hands[25:35, 1], np.arange(25, 35) * 0.001)
        np.testing.assert_allclose(hands[50:53, 1], 0.3 + np.arange(25, 28) * 0.001)
        self.assertAlmostEqual(hands[38, 1], 0.313)

    def test_legacy_50_15_uses_four_frame_cosine_blend(self):
        windows, hands = self.stream("legacy15", 15)
        self.assertFalse(self.projections)
        np.testing.assert_allclose(windows[:, :, 4:6, 2], 0.032)
        w = np.array([0, 0.25, 0.75, 1])
        np.testing.assert_allclose(windows[15:19, 0, 3, 2], 0.5 + w * 0.1)
        np.testing.assert_allclose(
            hands[15:19, 1], 0.015 + np.arange(4) * 0.001 + 0.285 * w
        )

    def test_rollout_distinguishes_inside_from_success_and_stops_early(self):
        reset = self.enter_patch(patch.object(ev, "reset_robot"))
        self.enter_patch(
            patch.multiple(
                metrics,
                _channels=lambda scene: None,
                _loads=lambda scene, pairs: scene.loads,
                grip_geometry=lambda scene: (None, None, None),
                _grip_sample=lambda *args: (0.002, 4),
            )
        )
        rows = []
        for outcome, split in [("success", "val"), ("hit", "val"), ("fall", "unseen")]:
            scene, controller = Scene(outcome), Mock(future=10)
            case = dict(CASE, split=split, case=f"{split}_0007")
            row = ev.rollout(
                scene, controller, Renderer(), Policy(), case, 44, "strict25"
            )
            scene.set_layout.assert_called_once_with(case["anchors"])
            np.testing.assert_array_equal(reset.call_args.args[1], case["spawn"])
            controller.reset.assert_called_once()
            self.assertEqual(controller.act.call_count, row["metrics"]["frames"])
            self.assertEqual(row["instruction"], case["instruction"])
            rows.append(row)
        good, hit, fall = [row["metrics"] for row in rows]
        self.assertEqual([m["frames"] for m in (good, hit, fall)], [32, 44, 3])
        self.assertEqual([len(r["queries"]) for r in rows], [2, 2, 1])
        self.assertEqual(good["released_on_bottom_ticks"], 30)
        self.assertEqual(
            rows[0]["baseline"],
            {"success": True, "stage": "delivery", "hold": 30, "fell": False},
        )
        self.assertIsNone(good["fall_frame"])
        self.assertEqual(good["first_right_contact_frame"], 0)
        self.assertEqual(fall["first_low_frame"], 2)
        self.assertEqual(fall["fall_frame"], 2)
        self.assertIsNone(fall["first_tilt_frame"])
        self.assertIsNone(fall["first_table_hit_frame"])
        self.assertTrue(rows[2]["baseline"]["fell"])
        self.assertTrue(good["accepted"])
        self.assertEqual(hit["failures"], ["robot_box"])
        self.assertEqual(hit["robot_box_peak_200hz_N"], 2)
        self.assertIn("standing", fall["failures"])
        summary = ev.summarize(rows)
        self.assertEqual(
            summary["val"],
            {
                "count": 2,
                "success": 1,
                "success_rate": 0.5,
                "lift": 2,
                "over_box": 2,
                "inside": 2,
                "falls": 0,
            },
        )
        self.assertEqual(summary["unseen"]["falls"], 1)

    def test_ankle_diagnostics_observe_but_do_not_change_the_stream(self):
        scene = Scene()
        stats = {"q01": [-0.1] * 53, "scale": [0.1] * 53}
        policy = ev.AuditPolicy(Policy(), stats)
        steps = ev.policy_steps(scene, Renderer(), policy, CASE, 26, "strict25")
        packets = list(policy.track_executed(steps))
        self.assertEqual(len(packets), 26)
        self.assertEqual([r["start_frame"] for r in policy.queries], [0, 25])
        for r in policy.queries:
            np.testing.assert_allclose(r["forecast_max_abs_z49_z50"], 0)
            np.testing.assert_allclose(r["executed_max_abs_z49_z50"], 0)
        packet = packets[0][0].copy()
        packet[0, 5, 3:] = [0.5**0.5, 0.5**0.5, 0, 0]
        original = packet.copy()
        samples = list(policy.track_executed([(packet, packets[0][1])]))
        np.testing.assert_array_equal(samples[0][0], original)
        np.testing.assert_allclose(
            policy.queries[-1]["executed_max_abs_z49_z50"], [0, 10]
        )
        np.testing.assert_allclose(policy.queries[-1]["forecast_max_abs_z49_z50"], 0)

    def test_l9_style_lines_reflect_reached_milestones(self):
        m = {
            "accepted": False,
            "failures": ["standing"],
            "lift_frame": None,
            "over_box_frame": None,
            "released_on_bottom_ticks": 0,
            "right_hand_peak_N": 0.0,
        }
        row = dict(CASE, metrics=m)
        self.assertEqual(
            ev.progress("ckpt-10000", 8, 24, 12, row),
            "ckpt-10000 [8/24] val12 val_0007 success=0 stage=approach hold=0 fell=True",
        )
        m.update(right_hand_peak_N=1.1)
        self.assertEqual(ev.milestones(m)["stage"], "grasp")
        m.update(lift_frame=0)
        self.assertEqual(ev.milestones(m)["stage"], "carry")
        m.update(
            over_box_frame=2, failures=["robot_table"], released_on_bottom_ticks=18
        )
        self.assertEqual(
            ev.progress("ckpt-20", 1, 1, 1, row),
            "ckpt-20 [1/1] val1 val_0007 success=0 stage=delivery hold=18 fell=False",
        )
        invalid = ev.milestones({"accepted": False, "failures": ["nonfinite"]})
        self.assertEqual(invalid["stage"], "invalid")
        self.assertFalse(invalid["fell"])

    def test_report_only_reads_old_json_in_manifest_order_and_does_not_write(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "ckpt-10000"
            root.mkdir()
            names = ["val_0007", "val_0001", "case_0004"]
            cli.save(
                root / "inputs.json",
                {"task": cli.DATASET, "teacher": False, "cases": names},
            )
            for name in reversed(names):
                success = name.startswith("val")
                m = {
                    "accepted": success,
                    "failures": [] if success else ["standing"],
                    "lift_frame": 0 if success else None,
                    "over_box_frame": 1 if success else None,
                    "released_on_bottom_ticks": 30 if success else 0,
                    "right_hand_peak_N": 1.0,
                }
                split = "val" if success else "train"
                cli.save(
                    root / f"{name}.json", {"case": name, "split": split, "metrics": m}
                )
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            with redirect_stdout(io.StringIO()) as stdout:
                cli.report_only(root)
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})
            lines = stdout.getvalue().splitlines()
            self.assertEqual(
                lines[0],
                "ckpt-10000 [1/3] val2 val_0007 success=1 stage=delivery hold=30 fell=False",
            )
            self.assertEqual(
                lines[2],
                "ckpt-10000 [3/3] train1 case_0004 success=0 stage=grasp hold=0 fell=True",
            )
            self.assertEqual(
                lines[3:],
                [
                    "ckpt-10000 val2 autonomous 2/2 (100.00%)",
                    "ckpt-10000 train1 autonomous 0/1 (0.00%)",
                ],
            )

    def test_invalid_prediction_is_never_executed(self):
        for bad in (np.zeros((49, 53)), np.full((50, 53), np.nan)):
            client = Mock()
            client.predict.return_value = bad, 0, 0
            stream = ev.policy_steps(
                Scene(), Renderer(), ev.AuditPolicy(client), CASE, 1, "strict25"
            )
            with self.assertRaisesRegex(ValueError, "Invalid Sparse5 prediction"):
                next(stream)
        self.assertFalse(self.projections)

    def test_invalid_configuration_stops_before_inference(self):
        self.enter_patch(patch.object(ev, "reset_robot"))
        client = Policy()
        for future, dt in [(9, 0.005), (10, 0.01)]:
            scene = Scene()
            scene.model.opt.timestep = dt
            with self.assertRaisesRegex(ValueError, "200 Hz"):
                ev.rollout(
                    scene, Mock(future=future), Renderer(), client, CASE, 1, "strict25"
                )
        for protocol, limit in [("strict25", 0), ("unknown", 1)]:
            with self.assertRaisesRegex(ValueError, "protocol or horizon"):
                next(
                    ev.policy_steps(Scene(), Renderer(), client, CASE, limit, protocol)
                )
        self.assertFalse(client.calls)
