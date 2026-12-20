"""Physical T2 success, including misses that a bottle-center test accepts."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.t2 import metrics
from partymimic.evokeypoint.t2.demo import DEFAULT_ATTEMPT, _anchors
from partymimic.evokeypoint.t2.scene import ASSET_DIR, BOX_BOTTOM, HUSCALE_DIR, T2Scene

HAS_ASSETS = (HUSCALE_DIR / "tasks/task2/scene_room.xml").is_file() and (
    ASSET_DIR / "resources/robots/g1_sonic/g1_29dof_with_hand.xml"
).is_file()


class T2MetricsTest(unittest.TestCase):
    def setUp(self):
        # 90-degree box yaw and different X/Y clearances catch world-axis checks.
        m = mj.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <body name="box" pos="1 1 0.75" euler="0 0 90">
                <geom type="box" size=".21 .285 .006"/>
              </body>
              <body name="bottle" pos="1 1 0.881">
                <freejoint/>
                <geom type="cylinder" size=".045 .125"/>
              </body>
            </worldbody></mujoco>
        """)
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        self.scene = SimpleNamespace(
            model=m,
            data=d,
            box_bounds=np.array([[-0.195, -0.27, 0.005], [0.195, 0.27, 0.106]]),
        )
        self.roots = np.tile([0, 0, 0.77, 1, 0, 0, 0], (30, 1))
        self.bottles = np.tile([1.0, 1.0, 0.881], (30, 1))
        self.bottles[:20, 1] = np.linspace(0, 1, 20)
        self.bottles[2:20, 2] = 1.0
        self.peaks = np.zeros((30, 8))
        self.peaks[1:20, metrics.RIGHT] = 6.0
        self.peaks[20:, metrics.BOTTOM] = 3.43

    def result(self):
        return metrics._assess(self.scene, self.roots, self.bottles, self.peaks, 0.881)

    def test_open_box_checks_full_footprint_and_lowest_point(self):
        s = self.scene
        self.assertTrue(metrics.containment(s)["passed"])  # protrudes above rim
        for xyz, passed in (
            ([1.17, 1, 0.881], True),
            ([1, 1.159, 0.881], True),  # inside the 1 cm tolerance
            ([1, 1.161, 0.881], False),
            ([1, 1, 1.04], False),  # hovering
            ([1, 1, 0.84], False),  # below the floor
        ):
            s.data.qpos[:3] = xyz
            mj.mj_forward(s.model, s.data)
            self.assertEqual(metrics.containment(s)["passed"], passed)

    def test_huscale_and_physical_checks_are_independent(self):
        report = self.result()
        self.assertTrue(report["accepted"])
        self.assertEqual(report["released_on_bottom_ticks"], 10)
        json.dumps(report, allow_nan=False)
        for channel, frame, reason in (
            (metrics.FEET, 3, "interfoot"),
            (metrics.TABLE, 3, "robot_table"),
            (metrics.BOX, 3, "robot_box"),
            (metrics.OUTSIDE, 10, "no_drop"),
            (metrics.OTHER, 20, "released_on_bottom"),
        ):
            self.peaks[frame, channel] = 1.1
            report = self.result()
            self.assertEqual(report["failures"], [reason])
            self.assertTrue(report["huscale"]["passed"])
            self.peaks[frame, channel] = 0

    def test_rejects_toss_missing_grasp_and_unsettled_release(self):
        self.peaks[6:10, metrics.RIGHT] = 0
        self.assertIn("right_hand_carry", self.result()["failures"])
        self.peaks[:, metrics.RIGHT] = 0
        self.assertIn("right_hand_lift", self.result()["failures"])
        self.peaks[1:20, metrics.RIGHT] = 6
        self.peaks[20, metrics.BOTTOM] = 0
        self.assertIn("released_on_bottom", self.result()["failures"])
        self.bottles[-3, 0] += 0.01
        self.assertIn("settled", self.result()["failures"])

    @unittest.skipUnless(
        HAS_ASSETS and (DEFAULT_ATTEMPT / "actual_replay.npz").is_file(),
        "requires the original verified HuScale replay",
    )
    def test_containment_matches_original_measured_terminal_state(self):
        attempt = DEFAULT_ATTEMPT
        status = json.loads((attempt / "batch_attempt.json").read_text())
        official = status["evidence"]["physical_success"]["terminal_check"]
        source = mj.MjModel.from_xml_path(
            str(attempt / "runtime/scene_with_authored_assets.xml")
        )
        scene = T2Scene(anchors=_anchors(source, mj.MjData(source)))
        adr = source.joint("scene_pantene_bottle_freejoint").qposadr.item()
        with np.load(attempt / "actual_replay.npz") as replay:
            endpoint = replay["qpos"][-1, adr : adr + 7]
        scene.data.qpos[scene.bottle_qadr : scene.bottle_qadr + 7] = endpoint
        mj.mj_forward(scene.model, scene.data)
        observed = metrics.containment(scene)
        self.assertEqual(observed["passed"], official["passed"])
        bounds = official["observed_bounds_containment_frame"]
        np.testing.assert_allclose(
            observed["observed_bounds_m"],
            np.array([bounds["min"], bounds["max"]]) - source.geom(BOX_BOTTOM).pos,
            atol=1e-8,
        )

    @unittest.skipUnless(HAS_ASSETS, "requires HuScale and HUMANO G1")
    def test_replay_is_streamed_and_measures_each_substep(self):
        scene = T2Scene()
        scene.reset([-2.8, -3, 0.79, 1, 0, 0, 0], scene.default_q, [0, 0])
        controller = SimpleNamespace(act=lambda window: np.zeros(29))
        record = np.full((12, scene.model.nq), np.nan)

        def steps():
            for i in range(len(record)):
                self.assertAlmostEqual(scene.data.time, i / 50)
                yield None, [0, 0]
                np.testing.assert_array_equal(record[i], scene.data.qpos)

        loads = metrics._loads

        def check_force(s, pairs):
            expected = np.zeros(8)
            wrench = np.empty(6)
            for i, contact in enumerate(s.data.contact):
                channel = pairs[contact.geom1, contact.geom2]
                if channel:
                    mj.mj_contactForce(s.model, s.data, i, wrench)
                    expected[channel] += max(0, wrench[0])
            np.testing.assert_allclose(loads(s, pairs), expected)
            return expected

        with patch.object(metrics, "_loads", side_effect=check_force) as sensor:
            report = metrics.evaluate(scene, controller, steps(), record=record)
        self.assertEqual(sensor.call_count, 4 * len(record))
        self.assertFalse(report["accepted"])
        self.assertIn("right_hand_lift", report["failures"])
        json.dumps(report, allow_nan=False)
