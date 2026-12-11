import unittest

import torch

from partymimic.kinematics import Kinematics
from partymimic.mdp import obs_dim
from partymimic.motion import SPARSE5_FRAME, sparse5_bodies
from partymimic.networks import Policy
from partymimic.robot import get_robot
from partymimic.sparse5_deploy import DeploySparse5


class Sparse5DeploymentTest(unittest.TestCase):
    @torch.inference_mode()
    def test_batch_matches_independent_flat_deploy_inputs(self):
        robot = get_robot("g1mj")
        joints = len(robot.joint_names)
        history, future, batch = 3, 4, 5
        rng = torch.Generator().manual_seed(21)
        module = DeploySparse5(
            Policy(
                obs_dim(joints, "sparse5"), future * SPARSE5_FRAME, joints, hist=history,
                enc_hidden=(32,), dec_hidden=(32,), kp_skip=(0.5, (32,)),
            ).eval(),
            history, future, joints, Kinematics(robot, "cpu"),
            sparse5_bodies(robot.tracked_bodies), robot.default_joint_pos_list(),
        )
        proprio, quats, reference = [
            torch.randn(batch, size, generator=rng) * 0.2 for size in module.input_sizes
        ]
        quats.view(batch, history, 2, 4)[..., 0] += 1
        reference.view(batch, future + 1, 6, 7)[..., 3] += 1
        inputs = proprio, quats, reference
        expected_obs = torch.cat([module.obs(*rows) for rows in zip(*inputs, strict=True)])
        expected_goal = torch.cat([module.goal(row) for row in reference])
        expected_action = torch.stack([module(*rows) for rows in zip(*inputs, strict=True)])
        torch.testing.assert_close(module.obs(*inputs), expected_obs)
        torch.testing.assert_close(module.goal(reference), expected_goal)
        torch.testing.assert_close(module(*inputs), expected_action, atol=2e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
