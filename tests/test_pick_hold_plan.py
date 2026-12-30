"""Check sampled stations and object-relative hand targets before long collection."""

import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.ik import rotation
from partymimic.evokeypoint.pick_hold.plan import (
    APPLE_SOURCE,
    APPLE_WINDOW,
    Layout,
    apple_reference,
    approach_multiplier,
    duration,
    grasp_transform,
    make_plan,
    reset_station,
)
from partymimic.evokeypoint.pick_hold.sampling import sample_layouts
from partymimic.evokeypoint.pick_hold.scene import ASSETS, TABLE_SIZE, SingleScene
from partymimic.evokeypoint.skill import compose

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "results/humano_a3/sparse5.onnx"
DATA = ROOT / "data"


class TestProposal(unittest.TestCase):
    def test_independent_approach_draw(self):
        self.assertEqual(approach_multiplier(44, 5), 1.0)
        draws = [approach_multiplier(44, i, 0.90, 1.15) for i in range(12)]
        self.assertEqual(len(set(draws)), len(draws))
        self.assertTrue(all(0.90 <= x <= 1.15 for x in draws))
        for i in reversed(range(len(draws))):
            self.assertEqual(draws[i], approach_multiplier(44, i, 0.90, 1.15))
        for bounds in [(1.15, 0.9), (0, 1), (1.0, np.inf), (np.nan, 1)]:
            with self.assertRaises(ValueError):
                approach_multiplier(1, 0, *bounds)

    def test_opposition_requires_same_physics_substep(self):
        from partymimic.evokeypoint.pick_hold.replay import contacts

        force = np.zeros((1, 4, 3))
        force[0, 0, 0] = 2.0
        force[0, 1, 1] = 2.0
        force[0, 2, :2] = 2.0
        force[0, 3] = 2.0
        opposed, three = contacts(force)
        np.testing.assert_array_equal(opposed, [[False, False, True, True]])
        np.testing.assert_array_equal(three, [[False, False, False, True]])

    def test_seeded_right_hand_reach(self):
        samples = list(sample_layouts(480))
        self.assertEqual(samples, list(sample_layouts(480)))
        self.assertNotEqual(samples[0], next(sample_layouts(1, 43)))
        self.assertEqual(Counter(x.asset for x in samples), {a: 120 for a in ASSETS})
        offsets = {asset: [] for asset in ASSETS}
        yaw_limits = {"apple": 180, "can": 180, "milk": 12, "bottle": 15}
        for lyt in samples:
            forward, left = lyt.relative()
            right = -left
            offsets[lyt.asset].append(right)
            self.assertTrue(0.305 <= forward <= 0.37 and 0.05 <= right <= 0.25)
            self.assertEqual(lyt.height, 0.55)
            self.assertLessEqual(abs(np.degrees(lyt.yaw)), yaw_limits[lyt.asset])
            self.assertTrue(0.21 <= lyt.gap <= 0.25 and 0.10 <= lyt.depth <= 0.14)
            self.assertTrue(
                abs(lyt.pelvis_y) <= 0.08 and abs(np.degrees(lyt.heading)) <= 3
            )
            self.assertLessEqual(abs(lyt.lateral) + 0.06, TABLE_SIZE[1] / 2)
        # The fixed seed should cover both outer centimetres for every object.
        for asset, right_offsets in offsets.items():
            with self.subTest(asset=asset):
                self.assertLess(min(right_offsets), 0.06)
                self.assertGreater(max(right_offsets), 0.24)
        with self.assertRaises(ValueError):
            list(sample_layouts(0))

    def test_duration_follows_distance_and_short_rotation(self):
        a = np.array([0.0, 0, 0, 1, 0, 0, 0])
        b = a.copy()
        b[0] = 0.12
        n = duration(a, b)
        b[0] = 0.4
        self.assertGreater(duration(a, b), n)
        self.assertLessEqual(0.4 * 50 * 1.875 / duration(a, b), 0.58)
        b[3:] *= -1
        self.assertEqual(duration(a, b), duration(b, a))
        b[3:] = Rotation.from_euler("z", np.pi / 2).as_quat(scalar_first=True)
        self.assertLessEqual(1.875 * 50 * np.pi / 2 / duration(a, b), 2.05)


@unittest.skipUnless(
    all(
        (DATA / p).exists()
        for p in [
            "humano_l9/skills/episode_000002.json",
            "huscale_t2/skills/task2.json",
            "huscale/release-08b3c35",
            "humano_a3/resources",
            "humano_l9/resources",
        ]
    ),
    "requires L9, T2 and A3 local assets",
)
class TestPickup(unittest.TestCase):
    def test_level_reset_preserves_layout_and_original_default(self):
        layout = Layout("apple", heading=-0.041, gap=0.224, pelvis_y=0.032)
        scene = SingleScene(layout.asset, layout.height, layout.object_xy())
        reset_station(scene, layout)
        original = scene.data.qpos.copy()
        target = scene.anchors()[layout.asset].copy()
        reset_station(scene, layout, level_reset=True)
        calibrated = scene.data.qpos.copy()
        poses = scene.keypoints()
        np.testing.assert_allclose(poses[0, :2], layout.pelvis_xy(), atol=1e-12)
        self.assertAlmostEqual(
            rotation(poses[0, 3:]).as_euler("ZYX")[0], layout.heading
        )
        np.testing.assert_allclose(poses[4:, 2], 0.035, atol=1e-4)
        tilt = rotation(poses[4:, 3:]).as_matrix()[:, 2, :2]
        self.assertLess(np.abs(tilt).max(), np.sin(np.deg2rad(0.1)))
        np.testing.assert_array_equal(scene.anchors()[layout.asset], target)
        reset_station(scene, layout, level_reset=True)
        np.testing.assert_array_equal(scene.data.qpos, calibrated)
        reset_station(scene, layout)
        np.testing.assert_array_equal(scene.data.qpos, original)

    def test_approach_scale_preserves_contact_timing(self):
        for asset in ("apple", "can"):
            with self.subTest(asset=asset):
                layout = Layout(asset)
                s = SingleScene(asset, layout.height, layout.object_xy())
                reset_station(s, layout)
                obj = s.anchors()[asset]
                base = make_plan(s, layout, obj)
                slow = make_plan(s, layout, obj, approach_scale=1.15)
                self.assertEqual(base.reach, slow.reach)
                self.assertGreater(slow.close, base.close)
                self.assertEqual(slow.ready - slow.close, base.ready - base.close)
                np.testing.assert_array_equal(
                    slow.hand[slow.close - 15 :], base.hand[base.close - 15 :]
                )
                self.assertEqual(np.flatnonzero(slow.hand[:, 1])[0], slow.close)
                with self.assertRaises(ValueError):
                    make_plan(s, layout, obj, approach_scale=np.nan)

    def test_l9_wrist_keyframes_preserve_position_rotation_and_closure(self):
        original = json.loads(APPLE_SOURCE.read_text())
        poses, hands = apple_reference()
        anchor = original["initial"]["anchors"]
        aligned = np.r_[anchor["apple"][:3], anchor["table"][3:]]
        frames = original["keyframes"]["stage2_apple"]["items"]
        for frame in [90, 116, 140, 141, 179, 203]:
            source = next(k for k in frames if k["t"] == frame)
            expected = compose(anchor["table"], source["pose"][3])
            i = frame - 141 - APPLE_WINDOW[0]
            actual = compose(aligned, poses[i])
            np.testing.assert_allclose(actual, expected, atol=1e-10)
            self.assertEqual(hands[i], source["hand"][1])

    def test_targets_follow_asset_height_and_carton_face(self):
        for name, band in zip(ASSETS, [None, 0.0, 0.004, 0.092], strict=True):
            with self.subTest(asset=name):
                s = SingleScene(name, 0.55, [-0.50, -0.16])
                pose = s.anchors()[name]
                grip, center = grasp_transform(s, pose, 0.0)
                wrist = compose(pose, grip)
                p = pose.copy()
                p[:3] += [0.03, -0.01, 0.07]
                other, _ = grasp_transform(s, p, 0.0)
                np.testing.assert_allclose(
                    compose(p, other)[:3] - wrist[:3], [0.03, -0.01, 0.07], atol=1e-9
                )
                if name == "apple":
                    np.testing.assert_allclose(
                        grip, apple_reference()[0][-APPLE_WINDOW[0]], atol=1e-9
                    )
                    p[3:] = Rotation.from_euler("z", 1.2).as_quat(scalar_first=True)
                    turned, _ = grasp_transform(s, p, 0.0)
                    np.testing.assert_allclose(
                        compose(p, turned),
                        compose(pose, grip)
                        + np.r_[0.03, -0.01, 0.07, 0.0, 0.0, 0.0, 0.0],
                        atol=1e-9,
                    )
                    continue
                np.testing.assert_allclose(
                    grip[:3] + rotation(grip[3:]).apply(center),
                    [0.0, 0.0, band],
                    atol=1e-9,
                )
                if name == "milk":
                    p[3:] = Rotation.from_euler("z", 0.12).as_quat(scalar_first=True)
                    turned, _ = grasp_transform(s, p, 0.0)
                    np.testing.assert_allclose(grip, turned, atol=1e-9)

    def test_planted_feet_and_hold(self):
        from partymimic.evokeypoint.pick_hold.candidates import (
            _blend_apple_descent,
            clear_apple_view,
        )

        lyt = Layout("apple")
        s = SingleScene(lyt.asset, lyt.height, lyt.object_xy())
        reset_station(s, lyt)
        plan = make_plan(s, lyt, s.anchors()[lyt.asset])
        blended = _blend_apple_descent(s, plan)
        anchors = plan.close + np.array([-51, -25, -1, 0, 38, 62])
        np.testing.assert_array_equal(blended.cmd[anchors], plan.cmd[anchors])
        np.testing.assert_array_equal(blended.q[anchors], plan.q[anchors])

        def jerk_norm(p):
            xyz = p.cmd[p.reach : p.close, 3, :3]
            return np.linalg.norm(np.diff(xyz, n=3, axis=0))

        self.assertLess(jerk_norm(blended), jerk_norm(plan))
        detour = clear_apple_view(s, plan)
        np.testing.assert_array_equal(detour.hand, plan.hand)
        np.testing.assert_array_equal(
            detour.cmd[plan.close - 3 :], plan.cmd[plan.close - 3 :]
        )
        np.testing.assert_array_equal(
            detour.q[: plan.reach + 1], plan.q[: plan.reach + 1]
        )
        self.assertLess(
            detour.cmd[plan.close - 50, 3, 1], plan.cmd[plan.close - 50, 3, 1] - 0.05
        )
        self.assertTrue(np.all(plan.hand[: plan.close] == 0))
        self.assertEqual(plan.hand[plan.close, 1], 1.0)
        self.assertGreater(plan.hand[-1, 1], 0.8)
        np.testing.assert_allclose(np.diff(plan.q[plan.ready :], axis=0), 0, atol=1e-10)
        self.assertLess(
            np.linalg.norm(
                plan.cmd[plan.reach :, 4:, :2] - plan.cmd[plan.reach, 4:, :2], axis=-1
            ).max(),
            0.01,
        )

    @unittest.skipUnless(WEIGHTS.is_file(), "requires Sparse5 model")
    def test_apple_candidates_and_frozen_probes(self):
        from partymimic.evokeypoint.pick_hold.replay import search, setup

        layout = Layout("apple")
        s, c = setup(layout, WEIGHTS)
        initial = s.initial_anchors["apple"].copy()
        _, _, logs = search(s, c, layout, certify=False)
        names = {row["name"] for row in logs}
        self.assertTrue(
            {
                "source",
                "lateral",
                "depth",
                "oblique",
                "oblique_refined",
                "oblique_high_clearance",
            }.issubset(names)
        )
        winner = logs[-1]
        self.assertTrue(winner["ok"])
        self.assertEqual(winner["probe_kind"], "apple_xy")
        self.assertEqual(len(winner["probes_2cm"]), 4)
        self.assertGreaterEqual(winner["passed_2cm"], 3)
        self.assertLess(winner["palm_m"], 0.026)
        self.assertLess(winner["palm_tilt_deg"], 40)
        self.assertLess(winner["apple_quality"]["closing_xy_m"], 0.01)
        self.assertGreaterEqual(winner["three_finger"], 0.8)
        np.testing.assert_array_equal(s.initial_anchors["apple"], initial)

    @unittest.skipUnless(WEIGHTS.is_file(), "requires Sparse5 model")
    def test_walk_preview_preserves_the_reset_and_shifts_pick_events(self):
        from dataclasses import replace

        from partymimic.evokeypoint.pick_hold.approach import walk_to_pick
        from partymimic.evokeypoint.pick_hold.replay import setup

        layout = Layout("can", gap=0.34)
        station = replace(layout, gap=0.23)
        scene, controller = setup(layout, WEIGHTS)
        original = scene.snapshot().copy()
        with self.assertRaisesRegex(ValueError, "pelvis XY"):
            walk_to_pick(scene, controller, layout, replace(station, depth=0.16))
        plan, stats = walk_to_pick(scene, controller, layout, station)
        n = stats["walk_ticks"]
        self.assertGreater(n, 0)
        self.assertEqual(plan.reach, n + 48)
        self.assertEqual(plan.close, np.flatnonzero(plan.hand[:, 1] > 0)[0])
        self.assertGreater(plan.ready, plan.close)
        self.assertGreaterEqual(len(plan.cmd) - plan.ready, 100)
        np.testing.assert_array_equal(scene.snapshot(), original)

    @unittest.skipUnless(WEIGHTS.is_file(), "requires Sparse5 model")
    def test_full_replay_and_chunk_clocks(self):
        from partymimic.evokeypoint.pick_hold.replay import search, setup

        lyt = Layout("bottle")
        s, c = setup(lyt, WEIGHTS)
        _, _, logs = search(s, c, lyt)
        result = logs[-1]
        self.assertTrue(result["ok"])
        self.assertGreaterEqual(result["hold"], 100)
        self.assertGreaterEqual(result["passed_2cm"], 3)
        self.assertLessEqual(result["palm_p90_m"], 0.014)
        self.assertLessEqual(result["slip_p90_m"], 0.015)
        self.assertGreaterEqual(result["three_finger"], 0.8)
        self.assertGreater(len(logs), 1)
        self.assertLess(result["arm_peak_ratio"], 1.0)
        checks = result["certificates"]
        self.assertEqual(checks["max_qpos_error"], 0.0)
        self.assertTrue(checks["reference_certificate"]["passed"])
        for k in ["50_15", "50_20"]:
            self.assertTrue(checks["vla_replay"]["variants"][k]["passed"])
