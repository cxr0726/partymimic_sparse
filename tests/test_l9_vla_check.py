"""Exercise the production DataLoader and the 50 Hz chunk scheduler."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from partymimic.evokeypoint.l9.vla_check import hold_last_vla_step, vla_command_steps
from partymimic.evokeypoint.vla_chunk import ACTION_CONTRACT, ReplayChunkSource


def _reference(length):
    reference = np.zeros((length, 6, 7))
    reference[..., 3] = 1
    reference[:, :, 2] = [0.8, 1.2, 0.8, 0.8, 0.05, 0.05]
    reference[:, :, 0] = np.arange(length)[:, None] * 0.018 + 1.0
    reference[:, :, 1] = [0, 0, 0.25, -0.25, 0.10, -0.10]
    measured = reference[:, 0].copy()
    measured[:, 0] -= 0.7
    hand = np.zeros((length, 2))
    hand[20:50, 1] = 1
    return reference, hand, measured


class VlaScheduleTest(unittest.TestCase):
    def test_observation_hold_does_not_change_the_chunk_clock(self):
        raw, hand, measured = _reference(54)
        headings = iter(measured[::15])
        audit = {}
        steps = vla_command_steps(
            raw, hand, lambda: next(headings), execute=15, future=10, blend=4, audit=audit,
        )
        commands = list(hold_last_vla_step(steps, 70))
        self.assertEqual(len(commands), len(raw) + 70)
        self.assertEqual(audit["chunks"], 4)
        np.testing.assert_array_equal([act for _, act in commands[:len(raw)]], hand)
        for packet, hands in commands[len(raw):]:
            np.testing.assert_array_equal(packet, commands[len(raw) - 1][0])
            np.testing.assert_array_equal(hands, hand[-1])

    def test_50_15_and_50_20_rebase_and_pad_controller_window(self):
        raw, hand, measured = _reference(51)
        for execute in (15, 20):
            gauge = {}
            headings = iter(measured[::execute])
            commands = list(
                vla_command_steps(
                    raw,
                    hand,
                    lambda headings=headings: next(headings),
                    execute=execute,
                    future=10,
                    blend=4,
                    audit=gauge,
                )
            )
            packets = np.stack([packet for packet, _ in commands])
            current = packets[:, :1, :1, :3]
            reference = raw[
                np.minimum(np.arange(len(raw))[:, None] + np.arange(11), len(raw) - 1)
            ]
            expected = reference[..., :3] - reference[:, :1, :1, :3]
            np.testing.assert_allclose(
                (packets[..., :3] - current)[:, :, [0, 2, 3, 4, 5]],
                expected[:, :, [0, 2, 3, 4, 5]],
                atol=1e-7,
            )
            np.testing.assert_array_equal([pair[1] for pair in commands], hand)
            self.assertAlmostEqual(gauge["max_raw_label_bias_m"], 0.7)
            self.assertLess(gauge["max_relative_position_error_m"], 1e-7)

    def test_queue_can_start_at_its_existing_command_pelvis(self):
        raw, hand, measured = _reference(51)

        def packets(initial_command_pose):
            headings = iter(measured[::15])
            return np.stack([
                packet for packet, _ in vla_command_steps(
                    raw, hand, lambda: next(headings), execute=15, future=10,
                    blend=4, audit={}, initial_command_pose=initial_command_pose,
                )
            ])

        started_from_cmd = packets(raw[0])
        started_from_meas = packets(None)
        np.testing.assert_array_equal(started_from_cmd[0, 0, 0, :2], raw[0, 0, :2])
        np.testing.assert_allclose(started_from_cmd[..., 2:], started_from_meas[..., 2:])
        displacement = raw[0, 0, :2] - measured[0, :2]
        np.testing.assert_allclose(
            started_from_cmd[..., :2], started_from_meas[..., :2] + displacement
        )

    def test_dataset_chunk_marks_padded_tail_and_requires_validation(self):
        raw, hand, measured = _reference(51)
        with tempfile.TemporaryDirectory() as sandbox:
            path = Path(sandbox) / "reference.npz"
            for passed in (True, False):
                np.savez(
                    path,
                    cmd_ref_kp_pose_w=raw,
                    cmd_hand=hand,
                    obs_meas_pelvis_pose_w=measured,
                    control_hz=50,
                    vla_action_contract=ACTION_CONTRACT,
                    vla_chunk_replay_passed=passed,
                )
                if not passed:
                    with self.assertRaises(ValueError):
                        ReplayChunkSource(path)
                    continue
                data = ReplayChunkSource(path)
                labels, mask = data.action_chunk(49)
                self.assertEqual(labels.shape, (50, 53))
                self.assertEqual(labels.dtype, np.float32)
                np.testing.assert_array_equal(labels[0, :2], 0)
                self.assertEqual(mask.sum(), 2)
                np.testing.assert_array_equal(labels[2], labels[1])


if __name__ == "__main__":
    unittest.main()
