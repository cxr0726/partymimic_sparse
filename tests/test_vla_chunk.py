import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.vla_chunk import (
    decode_chunk,
    decode_queued_chunk,
    encode_chunk,
    rebase_chunk,
)
from partymimic.rotations import mat_to_6d


def example(length):
    rng = np.random.default_rng(42)
    poses = np.zeros((length, 6, 7))
    poses[..., :3] = [4.2, -2.1, 0.7] + rng.normal(0, 0.05, (length, 6, 3))
    poses[:, :, 0] += np.arange(length)[:, None] * 0.008
    world = Rotation.random(length * 6, random_state=rng).as_quat(scalar_first=True)
    poses[..., 3:] = world.reshape(length, 6, 4)
    hand = rng.random((length, 2))
    return poses, hand


def measured(x, y, yaw):
    q = Rotation.from_euler("xyz", [0.13, -0.45, yaw]).as_quat(scalar_first=True)
    return np.r_[x, y, 0.83, q]


def rotations(poses):
    return Rotation.from_quat(poses[..., 3:].reshape(-1, 4), scalar_first=True)


class ChunkActionTest(unittest.TestCase):
    def test_round_trip_preserves_common_xy_quotient_height_and_onnx_rotations(self):
        poses, hand = example(50)
        anchor = measured(-0.1, 0.32, 0.47)
        actions = encode_chunk(poses, hand, anchor)
        self.assertEqual(actions.shape, (50, 53))
        np.testing.assert_array_equal(actions[0, :2], 0)
        np.testing.assert_array_equal(actions[:, 2], poses[:, 0, 2])
        yaw = Rotation.from_euler("z", 0.47).as_matrix()
        orient = yaw.T @ rotations(poses).as_matrix().reshape(50, 6, 3, 3)
        expected = mat_to_6d(torch.from_numpy(orient)).numpy()
        np.testing.assert_allclose(actions[:, 3:9], expected[:, 0], atol=1e-15)
        np.testing.assert_allclose(actions[:, 9:15], expected[:, 1], atol=1e-15)
        np.testing.assert_allclose(
            actions[:, 15:51].reshape(50, 4, 9)[..., 3:], expected[:, 2:], atol=1e-15
        )
        decoded, restored_hand = decode_chunk(actions, anchor)
        keep = [0, 2, 3, 4, 5]
        offset = np.r_[anchor[:2] - poses[0, 0, :2], 0]
        np.testing.assert_allclose(decoded[:, keep, :3], poses[:, keep, :3] + offset)
        np.testing.assert_allclose(
            rotations(decoded).as_matrix(), rotations(poses).as_matrix(), atol=1e-15
        )
        np.testing.assert_array_equal(decoded[:, 1, :3], decoded[:, 0, :3])
        np.testing.assert_array_equal(restored_hand, hand)

    def test_camera_heading_changes_axes_but_not_measured_pelvis_origin(self):
        poses, hand = example(4)
        anchor = measured(0.83, 0.41, 0.47)
        camera = measured(0.15, -0.26, 0.77)
        actions = encode_chunk(poses, hand, anchor, yaw_anchor=camera)
        yaw = Rotation.from_euler("z", 0.77).as_matrix()
        point = poses[2, 4, :3] - np.r_[poses[0, 0, :2], 0]
        np.testing.assert_allclose(actions[2, 33:36], yaw.T @ point)
        decoded, _ = decode_chunk(actions, anchor, yaw_anchor=camera)
        np.testing.assert_array_equal(decoded[0, 0, :2], anchor[:2])
        np.testing.assert_allclose(
            rotations(decoded).as_matrix(), rotations(poses).as_matrix(), atol=1e-15
        )

    def test_rebasing_at_shared_time_removes_only_one_translation(self):
        poses, hand = example(65)
        ancestor = measured(0.1, 0.2, 0.22)
        anchor = measured(0.5, 0.6, -0.51)
        previous, _ = decode_chunk(
            encode_chunk(poses[:50], hand[:50], ancestor), ancestor
        )
        current, _ = decode_chunk(encode_chunk(poses[15:], hand[15:], anchor), anchor)
        aligned = rebase_chunk(current, previous[15])
        np.testing.assert_allclose(
            aligned[:35, :, :3], previous[15:, :, :3], atol=1e-15
        )
        np.testing.assert_array_equal(aligned[:, :, 2:], current[:, :, 2:])
        np.testing.assert_allclose(
            np.diff(aligned[..., :2], axis=0),
            np.diff(current[..., :2], axis=0),
            atol=1e-15,
        )
        with self.assertRaisesRegex(ValueError, "outside"):
            rebase_chunk(current, previous[15], frame=-1)

    def test_predicted_first_frame_xy_bias_never_enters_the_queue(self):
        poses, hand = example(50)
        anchor = measured(0.0, 0.0, -0.6)
        clean = encode_chunk(poses, hand, anchor)
        noisy = clean.copy()
        position_cols = np.r_[0:2, 15:17, 24:26, 33:35, 42:44]
        noisy[:, position_cols] += np.tile([0.014, -0.009], 5)

        for previous in (None, poses[5]):
            expected, _ = decode_queued_chunk(clean, anchor, previous_pose=previous)
            queued, resulting_hand = decode_queued_chunk(
                noisy, anchor, previous_pose=previous
            )
            np.testing.assert_allclose(queued, expected, atol=1e-15)
            np.testing.assert_array_equal(queued[0, 0, :2], expected[0, 0, :2])
            np.testing.assert_array_equal(resulting_hand, hand)

    def test_orthogonalize_predictions_and_reject_undefined_rotations(self):
        poses, hand = example(2)
        anchor = measured(0.6, 0.9, 0.4)
        labels = encode_chunk(poses, hand, anchor)
        columns = labels[:, 3:9].reshape(2, 3, 2)
        columns[..., 1] += 1.5 * columns[..., 0]
        columns[..., 0] *= 2
        labels[0, 51:] = [-0.1, 1.2]
        decoded, clipped = decode_chunk(labels, anchor)
        np.testing.assert_allclose(
            rotations(decoded).as_matrix(), rotations(poses).as_matrix(), atol=1e-15
        )
        np.testing.assert_array_equal(clipped[0], [0.0, 1.0])
        columns[:] = 0
        with self.assertRaisesRegex(ValueError, "Degenerate first axis"):
            decode_chunk(labels, anchor)
