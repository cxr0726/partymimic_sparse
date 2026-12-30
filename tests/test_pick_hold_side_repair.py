"""Regression checks for optional transport and side-grasp recovery."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.pick_hold import side_repair as repair


class SideRepairTest(unittest.TestCase):
    def setUp(self):
        self.plan = SimpleNamespace(
            reach=65,
            close=182,
            cmd=np.zeros((300, 6, 7)),
            cavity=np.array([0.08, -0.02, 0.015]),
        )
        self.plan.cmd[:, :, 3] = 1.0

    def test_transport_contact_uses_all_substeps_and_ignores_late_seating(self):
        plan = self.plan
        loads = np.zeros((len(plan.cmd), 4, 39))
        loads[:, :, 4:] = 10.0
        loads[: plan.reach, :, :3] = 50.0
        loads[plan.close - 44 :, :, :3] = 1.0
        self.assertIsNone(repair.early_contact(plan, loads))
        loads[plan.reach + 26, 3, 2] = 0.2
        self.assertEqual(repair.early_contact(plan, loads), plan.reach + 26)

    def test_transport_clearance_preserves_prefix_and_seating(self):
        plan = self.plan
        first = plan.reach + 26
        offset = repair.clearance_offsets(plan, first, np.pi / 2)
        np.testing.assert_allclose(offset[first, 1], [0, -0.07, 0.03], atol=1e-12)
        np.testing.assert_array_equal(offset[:, 0], 0)
        np.testing.assert_array_equal(offset[: plan.reach + 1], 0)
        np.testing.assert_array_equal(offset[plan.close - 38 :], 0)
        self.assertIsNone(repair.clearance_offsets(plan, plan.reach + 1, 0))
        self.assertIsNone(repair.clearance_offsets(plan, plan.close - 45, 0))

    def test_tilt_pivots_about_cavity_and_does_not_shift_arrival(self):
        plan = self.plan
        original = plan.cmd.copy()
        with patch.object(repair, "_project") as project:
            repair.adjust_grip(None, plan, np.pi / 2, (0, -5, 0), (0, 6, 0))
        _, _, offsets, turns = project.call_args.args
        np.testing.assert_array_equal(plan.cmd, original)
        np.testing.assert_array_equal(offsets[: plan.close - 37], 0)
        np.testing.assert_array_equal(turns[: plan.close - 37], 0)
        np.testing.assert_array_equal(offsets[:, 0], 0)
        part = plan.close - 10
        rot = Rotation.from_rotvec(turns[part, 1])
        actual = offsets[part, 1] + rot.apply(plan.cavity)
        np.testing.assert_allclose(actual - plan.cavity, [0.005, 0, 0], atol=1e-12)
        np.testing.assert_allclose(offsets[-1], offsets[part])

    def test_probe_failure_direction_not_asset_id_drives_correction(self):
        for asset in ("bottle", "milk"):
            for left, right in (
                (True, False),
                (False, True),
                (True, True),
                (False, False),
            ):
                probes = {"left": {"retained": left}, "right": {"retained": right}}
                options = list(repair.corrections(asset, probes))
                if left == right:
                    self.assertFalse(options)
                else:
                    self.assertTrue(options)
                    for delta, _ in options:
                        self.assertEqual(np.sign(delta[1]), 1 if left else -1)
