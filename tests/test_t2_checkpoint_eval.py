"""CPU-only T2 stream and acceptance tests without task assets or a policy server."""

import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.l9.strict_eval import rollout as strict_rollout
from partymimic.evokeypoint.t2 import checkpoint_eval as ev
from partymimic.evokeypoint.t2 import metrics
from partymimic.evokeypoint.vla_chunk import encode_chunk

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
