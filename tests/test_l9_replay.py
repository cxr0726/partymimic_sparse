import tempfile
import unittest
from pathlib import Path

import numpy as np

from partymimic.evokeypoint.l9.replay import (
    chunked_navigation_windows,
    integrate_navigation,
    load_online_reference,
    save_online_reference,
    sliding_indices,
    sliding_windows,
)


class SlidingReferenceTest(unittest.TestCase):
    @staticmethod
    def sample(length):
        poses = np.zeros((length, 6, 7))
        poses[:, 0, 0] = np.arange(length) * 0.001
        poses[:, :, 3] = 1
        q = np.zeros((length, 36))
        q[:, :7] = poses[:, 0]
        nav = np.column_stack((np.linspace(-0.2, 0.2, length), np.full(length, 0.1)))
        hands = np.zeros((length, 2))
        return poses, q, nav, hands

    def test_adjacent_windows_share_the_same_timeline_and_repeat_terminal(self):
        cmd, _, _, _ = self.sample(4)
        idx = sliding_indices(len(cmd))
        windows = sliding_windows(cmd)
        self.assertEqual(windows.shape, (4, 11, 6, 7))
        np.testing.assert_array_equal(idx[0], [0, 1, 2] + [3] * 8)
        np.testing.assert_array_equal(windows[:, 0], cmd)
        np.testing.assert_array_equal(windows[:-1, 1:], windows[1:, :-1])
        np.testing.assert_array_equal(windows[-1], np.broadcast_to(cmd[-1], (11, 6, 7)))

    def test_integral_excludes_current_tick_and_keeps_body_geometry(self):
        cmd0, q0, nav, _ = self.sample(3)
        nav[:] = [[0.2, -0.1], [-0.1, 0.5], [10.0, 13.0]]
        cmd, q, shift = integrate_navigation(cmd0, q0, nav)
        np.testing.assert_allclose(shift, [[0, 0], [0.004, -0.002], [0.002, 0.008]])
        np.testing.assert_allclose(
            cmd[:, :, :2] - cmd0[:, :, :2], np.repeat(shift[:, None], 6, axis=1)
        )
        np.testing.assert_array_equal(cmd[:, :, 2:], cmd0[:, :, 2:])
        np.testing.assert_array_equal(q[:, 2:], q0[:, 2:])
        np.testing.assert_allclose(q[:, :2] - q0[:, :2], shift)
        one, _, _ = integrate_navigation(cmd0[:1], q0[:1], nav[:1])
        np.testing.assert_array_equal(one, cmd0[:1])

    def test_chunks_only_change_a_common_xy_translation_per_window(self):
        cmd0, q0, nav, _ = self.sample(38)
        cmd, q, _ = integrate_navigation(cmd0, q0, nav)
        global_windows = sliding_windows(cmd)
        global_witness = q[sliding_indices(len(q))]
        local, local_witness = chunked_navigation_windows(cmd0, q0, nav)
        np.testing.assert_array_equal(local[::15, 0], cmd0[::15])
        np.testing.assert_array_equal(local[:, :, :, 2:], global_windows[:, :, :, 2:])
        np.testing.assert_allclose(
            local[:, :, :, :2] - local[:, :1, :1, :2],
            global_windows[:, :, :, :2] - global_windows[:, :1, :1, :2],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            local_witness[:, :, :2] - local_witness[:, :1, :2],
            global_witness[:, :, :2] - global_witness[:, :1, :2],
            atol=1e-12,
        )
        with self.assertRaisesRegex(ValueError, "cover"):
            chunked_navigation_windows(cmd0, q0, nav, horizon=24)

    def test_replay_archive_round_trips_and_rejects_corrupt_arrays(self):
        cmd, q, nav, hand = self.sample(4)
        metadata = {"scene": {"xyz": [0.1, -0.2, 0.0]}, "case": "example"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "online.npz"
            save_online_reference(path, cmd, q, nav, hand, metadata)
            trace = load_online_reference(path)
            for original, archived in zip((cmd, q, nav, hand), trace[:4], strict=True):
                np.testing.assert_array_equal(original, archived)
            self.assertEqual(metadata, trace.metadata)
            self.assertIsNone(trace.teacher_windows)
            self.assertIsNone(trace.teacher_indices)

            with self.assertRaisesRegex(ValueError, "navigation velocity"):
                save_online_reference(path, cmd, q, nav[:-1], hand, metadata)
            np.testing.assert_array_equal(load_online_reference(path).nav_vel, nav)
            np.savez(path, version=99)
            with self.assertRaisesRegex(ValueError, "archive version"):
                load_online_reference(path)

    def test_teacher_archive_keeps_actual_clamped_preview_indices(self):
        cmd, q, nav, hand = self.sample(20)
        indices = sliding_indices(len(cmd))
        indices[:6] = np.minimum(indices[:6], 7)
        teacher = cmd[indices]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "online.npz"
            save_online_reference(
                path,
                cmd,
                q,
                nav,
                hand,
                {},
                teacher_windows=teacher,
                teacher_indices=indices,
            )
            trace = load_online_reference(path)
            np.testing.assert_array_equal(trace.teacher_windows, teacher)
            np.testing.assert_array_equal(trace.teacher_indices, indices)

            teacher[0, 0, 0, 0] += 0.01
            with self.assertRaisesRegex(ValueError, "current frames"):
                save_online_reference(
                    path,
                    cmd,
                    q,
                    nav,
                    hand,
                    {},
                    teacher_windows=teacher,
                    teacher_indices=indices,
                )
