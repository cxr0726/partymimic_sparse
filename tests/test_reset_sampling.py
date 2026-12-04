import unittest

import numpy as np
import torch

from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.robot import get_robot


def make_env(device="cpu", cluster_labels=None):
    robot = get_robot("g1mj")
    kin = Kinematics(robot, device)
    q = robot.default_joint_pos_list()

    def load(name):
        length = int(name)
        return (
            np.tile([0, 0, 0.8], (length, 1)),
            np.tile([1, 0, 0, 0], (length, 1)),
            np.tile(q, (length, 1)),
            50.0,
        )

    motion = MotionLib(["101", "54", "2"], kin, device, load)
    motion.set_interface("sparse5", robot.tracked_bodies)
    div_k = 0
    if cluster_labels is not None:
        div_k = max(cluster_labels) + 1
        motion.bin_clusters = lambda k: torch.tensor(cluster_labels, device=device)
    mdp = MDP(kin, motion, torch.tensor(q, device=device), XiLayout(robot, device).dim, robot.sensing)
    return TrackingSim(make_sim(robot), 2, robot, motion, mdp, device, div_k=div_k, div_tau=0.0)


class ResetSamplingTest(unittest.TestCase):
    def assert_valid_starts(self, env, frames, bins):
        motion = env.motion
        self.assertTrue(torch.equal(motion.frame_bin[frames], bins))
        self.assertTrue(torch.equal(motion.clip_id[frames + 1], motion.bin_clip[bins]))
        self.assertTrue(torch.all(frames < motion.clip_end[motion.bin_clip[bins]]).item())

    def test_legacy_bin_priorities_and_tail_transitions(self):
        torch.manual_seed(9)
        env = make_env()
        # Keep the original bin numbering used by checkpoints. Bin 2 contains
        # frame 100 (the final frame of the first clip), which has no successor.
        self.assertEqual(env.motion.bin_start.tolist(), [0, 50, 100, 101, 151, 155])
        env.bin_G.copy_(torch.tensor([0, 0, -1000, 0, 0, 0]))
        env.bin_w_avg.copy_(torch.tensor([0, 0, 1, 0, 0, 0]))
        env.fail_reset = 0.3
        env.bin_fail[4] = 1.0
        frames, bins = env.sample_frames(32768)
        self.assert_valid_starts(env, frames, bins)
        self.assertFalse((bins == 2).any().item())
        # The 101-frame clip can still start at frame 99. The 54-frame clip
        # retains all three starts in its partial last bin. The two-frame clip
        # retains its only possible transition.
        expected = set(range(100)) | set(range(101, 154)) | {155}
        self.assertEqual(set(frames.tolist()), expected)

    def test_cluster_mass_excludes_the_terminal_frame(self):
        labels = [0, 1, 1, 0, 0, 2]
        env = make_env(cluster_labels=labels)
        torch.testing.assert_close(env.div_p, torch.tensor([1 / 9, 1 / 3, 0, 1 / 9, 1 / 9, 1 / 3]))

    def test_allocation_concentrated_on_invalid_bin(self):
        env = make_env()

        class Allocator:
            def bin_probs(self):
                return torch.tensor([0, 0, 1, 0, 0, 0], dtype=torch.float32)

            def record_mixed(self, probs):
                self.probs = probs.clone()

        env.alloc = Allocator()
        env.alloc_lambda = 1.0
        for alloc_last in (False, True):
            with self.subTest(alloc_last=alloc_last):
                env.alloc_last = alloc_last
                frames, bins = env.sample_frames(512)
                self.assert_valid_starts(env, frames, bins)
                self.assertEqual(env.alloc.probs[2].item(), 0.0)
                self.assertAlmostEqual(env.alloc.probs.sum().item(), 1.0, places=6)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA graph capture")
    def test_cuda_graph_replay(self):
        env = make_env("cuda:0")
        gate = torch.tensor(True, device=env.device)
        env.sample_frames(512, gate=gate)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            frames, bins = env.sample_frames(512, gate=gate)
        env.bin_G[2] = -1000
        env.bin_w_avg.zero_()
        env.bin_w_avg[2] = 1
        for _ in range(3):
            graph.replay()
            self.assert_valid_starts(env, frames, bins)


if __name__ == "__main__":
    unittest.main()
