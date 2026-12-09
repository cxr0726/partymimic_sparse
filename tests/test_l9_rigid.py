"""The experimental feedforward reference must preserve its FK witness and seam."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class RigidFeedforwardTest(unittest.TestCase):
    def test_lead_follows_leg_length_then_preserves_the_world_gauge(self):
        from partymimic.evokeypoint.l9.collector import _rigid_leg_translation

        pelvis = np.array(
            [[0.0, 0], [0.0, 0], [0.1, 0], [0.1, 0.3], [0.1, 0.3], [0.3, 0.5]]
        )
        terminal = np.array([0.20, -0.12])
        offset = _rigid_leg_translation(pelvis, 1, 4, terminal)
        np.testing.assert_allclose(
            offset, np.array([0.0, 0.0, 0.25, 1.0, 1.0, 1.0])[:, None] * terminal
        )
        np.testing.assert_array_equal(
            _rigid_leg_translation(pelvis, 0, 1, terminal), np.zeros_like(pelvis)
        )

    def test_each_keypoint_and_its_fk_witness_share_the_lead(self):
        from partymimic.evokeypoint.l9.collector import _translate_rigid_fk

        poses = np.arange(126.0).reshape(3, 6, 7)
        witness = np.arange(108.0).reshape(3, 36)
        original = poses.copy(), witness.copy()
        offset = np.array([[0.0, 0.0], [0.05, 0.01], [0.12, -0.05]])
        _translate_rigid_fk(poses, witness, offset)
        np.testing.assert_allclose(
            poses[:, :, :2] - original[0][:, :, :2],
            np.broadcast_to(offset[:, None], poses[:, :, :2].shape),
        )
        np.testing.assert_allclose(witness[:, :2] - original[1][:, :2], offset)
        np.testing.assert_array_equal(poses[:, :, 2:], original[0][:, :, 2:])
        np.testing.assert_array_equal(witness[:, 2:], original[1][:, 2:])
        # The old-state seed is returned to the original scene chart before
        # another IK solve, independently of how far the first leg was edited.
        np.testing.assert_allclose(witness[1, :2] - offset[1], original[1][1, :2])
