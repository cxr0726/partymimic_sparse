"""Exercise the real MuJoCo depth/segmentation passes without task assets."""

import json
import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.pick_hold.visibility import measure_visibility


class PickHoldVisibilityTest(unittest.TestCase):
    def setUp(self):
        # At its front face the target projects at 180 pixels/m. A hidden
        # collision proxy is much larger than the two visible halves.
        model = mj.MjModel.from_xml_string("""
            <mujoco>
              <worldbody>
                <camera name="ego" pos="0 0 1.01" fovy="90"/>
                <body name="apple">
                  <freejoint/>
                  <geom type="box" size=".05 .1 .01" pos="-.05 0 0"/>
                  <geom type="box" size=".05 .1 .01" pos=".05 0 0"/>
                  <geom type="box" size="2 2 .01" group="3"/>
                </body>
                <body name="bottle" pos="3 0 .5">
                  <freejoint/>
                  <geom type="box" size=".12 .12 .01"/>
                </body>
              </worldbody>
            </mujoco>
        """)
        self.scene = SimpleNamespace(model=model, data=mj.MjData(model))
        self.states = np.tile(model.qpos0, (6, 1))

    def test_occlusion_and_state_isolation(self):
        self.states[1, 7] = 0.12  # Occluder covers the right half.
        self.states[2, 7] = 0.0  # Complete occlusion.
        model, data = self.scene.model, self.scene.data
        data.qpos[0] = 0.17
        mj.mj_forward(model, data)
        source = [
            data.qpos,
            data.geom_xpos,
            data.cam_xpos,
            model.geom_group,
            model.geom_rgba,
        ]
        before = [a.copy() for a in source]
        samples = model.vis.quality.offsamples
        rows = measure_visibility(self.scene, "apple", self.states, [2, 1, 0, 1])
        self.assertEqual(json.loads(json.dumps(rows)), rows)
        self.assertEqual(model.vis.quality.offsamples, samples)
        self.assertEqual([r["frame"] for r in rows], [2, 1, 0, 1])
        self.assertEqual(rows[1], rows[3])
        for row in rows:
            self.assertEqual(row["solo_pixels"], 36 * 36)
            self.assertFalse(row["clipped"])
        self.assertEqual([r["visible_fraction"] for r in rows], [0, 0.5, 1, 0.5])
        for old, current in zip(before, source):
            np.testing.assert_array_equal(current, old)

    def test_crop_with_and_without_occlusion(self):
        self.states[0, 0] = 320 / 180  # Partly beyond the right edge.
        self.states[1, 1] = -1.0  # Partly below the bottom edge.
        self.states[2, 1] = 1.0
        self.states[2, 8] = 0.5  # Hide the clipped target.
        self.states[2, 7] = 0.0
        self.states[3, 0] = -4.0  # Entirely outside.
        self.states[4, 1] = 0.9  # Last pixel row occupied but no crop.
        self.states[5, 0] = 320 / 180 - 0.1
        rows = measure_visibility(self.scene, "apple", self.states, list(range(6)))
        self.assertEqual([r["clipped"] for r in rows], [True] * 4 + [False] * 2)
        for row in rows[:2]:
            self.assertGreater(row["solo_pixels"], 0)
            self.assertLess(row["solo_pixels"], 36 * 36)
            self.assertEqual(row["visible_fraction"], 1.0)
        self.assertGreater(rows[2]["solo_pixels"], 0)
        self.assertEqual(rows[2]["visible_pixels"], 0)
        self.assertEqual(rows[3]["solo_pixels"], 0)
        self.assertEqual(rows[3]["visible_fraction"], 0.0)

    def test_frame_validation(self):
        self.assertEqual(measure_visibility(self.scene, "apple", self.states, []), [])
        with self.assertRaises(IndexError):
            measure_visibility(self.scene, "apple", self.states, [-1])
        with self.assertRaises(ValueError):
            measure_visibility(self.scene, "apple", self.states[0], [0])
