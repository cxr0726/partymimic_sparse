import unittest

import numpy as np
import torch

from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.robot import get_robot


def make_env(lengths=(101, 83, 32, 33, 2), device="cpu", cluster_labels=None, **options):
    robot = get_robot("g1mj")
    kin = Kinematics(robot, device)
    q = robot.default_joint_pos_list()

    def load(name):
        n = int(name)
        return np.tile([0, 0, 0.8], (n, 1)), np.tile([1, 0, 0, 0], (n, 1)), np.tile(q, (n, 1)), 50.0

    motion = MotionLib([str(n) for n in lengths], kin, device, load)
    motion.set_interface("sparse5", robot.tracked_bodies)
    if cluster_labels is not None:
        motion.bin_clusters = lambda k: torch.tensor(cluster_labels, device=device)
        options.update(div_k=max(cluster_labels) + 1, div_tau=0.0)
    mdp = MDP(kin, motion, torch.tensor(q, device=device), XiLayout(robot, device).dim, robot.sensing)
    return TrackingSim(make_sim(robot), 2, robot, motion, mdp, device, **options)


class RecordingAllocator:
    def __init__(self, weights):
        self.weights = weights

    def bin_probs(self):
        return self.weights

    def record_mixed(self, probs):
        self.probs = probs.clone()


class ResetSamplingTest(unittest.TestCase):
    def assert_legal(self, env, frames, bins, remaining):
        m = env.motion
        self.assertTrue(torch.equal(m.frame_bin[frames], bins))
        self.assertTrue(torch.all(m.clip_end[m.bin_clip[bins]] - frames >= remaining).item())
        self.assertTrue(torch.equal(m.clip_id[frames + remaining], m.bin_clip[bins]))

    def test_all_and_only_legal_starts(self):
        torch.manual_seed(17)
        for options, remaining in (({}, 1), ({"reset_min_remaining": 32}, 32)):
            with self.subTest(remaining=remaining):
                env = make_env(**options)
                # Original bin IDs stay intact, including the 101-frame clip's terminal-only bin.
                self.assertEqual(env.motion.bin_start.tolist(), [0, 50, 100, 101, 151, 184, 216, 249])
                f, b = env.sample_frames(32768)
                self.assert_legal(env, f, b, remaining)
                expected = set()
                for start, end in zip(env.motion.clip_start.tolist(), env.motion.clip_end.tolist()):
                    expected.update(range(start, end - remaining + 1))
                self.assertEqual(set(f.tolist()), expected)
                # With 32 required, bin 4 of the 83-frame clip has just one valid start.
                if remaining == 32:
                    self.assertEqual(set(f[b == 4].tolist()), {151})
                else:
                    self.assertIn(249, expected)  # two-frame clip's only transition

    def test_invalid_legacy_priorities_leave_softmax_on_valid_bins(self):
        env = make_env(reset_min_remaining=32)
        env.alloc = RecordingAllocator(torch.zeros_like(env.bin_G))
        env.bin_G[2] = -1e6  # terminal-only bin would cause all valid softmax weights to underflow
        env.bin_G[4] = -20  # the most difficult valid bin, so it should still get the softmax share
        env.bin_w_avg.zero_()
        env.bin_w_avg[5] = 1  # 32-frame clip has only 31 transitions
        f, b = env.sample_frames(4096, gate=torch.tensor(False))
        self.assert_legal(env, f, b, 32)
        probs = env.alloc.probs
        self.assertTrue(torch.isfinite(probs).all().item())
        self.assertAlmostEqual(probs.sum().item(), 1.0, places=5)
        self.assertGreater(probs[4].item(), 0.4)
        self.assertEqual(probs[[2, 5, 7]].tolist(), [0.0, 0.0, 0.0])

    def test_diversity_mass_includes_only_eligible_bins(self):
        env = make_env(reset_min_remaining=32, cluster_labels=[0, 1, 2, 0, 0, 3, 1, 3])
        torch.testing.assert_close(env.div_p, torch.tensor([1 / 6, 1 / 4, 0, 1 / 6, 1 / 6, 0, 1 / 4, 0]))

    def test_invalid_failure_and_allocator_weights(self):
        env = make_env(reset_min_remaining=32)
        env.bin_fail[7] = 1.0  # even the previous bin of this very short clip is invalid
        env.fail_reset = 1.0
        env.alloc = RecordingAllocator(env.bin_fail.clone())
        for weight, mix_last in ((0.0, False), (1.0, False), (1.0, True)):
            with self.subTest(weight=weight, mix_last=mix_last):
                env.alloc_lambda, env.alloc_last = weight, mix_last
                f, b = env.sample_frames(512)
                self.assert_legal(env, f, b, 32)
                self.assertEqual(env.alloc.probs[[2, 5, 7]].tolist(), [0.0, 0.0, 0.0])
                self.assertAlmostEqual(env.alloc.probs.sum().item(), 1.0, places=5)

    def test_no_clip_long_enough(self):
        with self.assertRaisesRegex(ValueError, r"(?i)(reset|transition)"):
            make_env(lengths=(32, 2), reset_min_remaining=32)

    def test_regular_and_masked_resets_respect_the_limit(self):
        env = make_env(reset_min_remaining=32)
        # Explicit frames let replay and evaluation start at a requested frame.
        env.reset(torch.tensor([0, 1]), frames=torch.tensor([99, 99]))
        self.assertEqual(env.f.tolist(), [99, 99])
        env.reset_masked(torch.tensor([True, False]))
        self.assert_legal(env, env.f[:1], env.start_bin[:1], 32)
        self.assertEqual(env.f[1].item(), 99)
        env.reset(torch.tensor([1]))
        self.assert_legal(env, env.f, env.start_bin, 32)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA graph capture")
    def test_cuda_graph_replay_with_restored_priorities(self):
        env = make_env(device="cuda:0", reset_min_remaining=32)
        gate = torch.tensor(True, device=env.device)
        env.sample_frames(512, gate=gate)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            f, b = env.sample_frames(512, gate=gate)
        env.bin_G[2] = -1e6
        env.bin_w_avg.zero_()
        env.bin_w_avg[5] = 1
        for _ in range(3):
            graph.replay()
            self.assert_legal(env, f, b, 32)


if __name__ == "__main__":
    unittest.main()
