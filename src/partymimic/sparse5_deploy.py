"""PyTorch form of the Sparse5 deployment inputs, including batched inference."""

import torch
from torch import nn

from .kinematics import Kinematics
from .mdp import obs_dim
from .motion import SPARSE5_FRAME, sparse5_bodies
from .networks import Policy, policy_kwargs
from .robot import get_robot
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, so3_log, yaw_mat


def _batched(x):
    return x.unsqueeze(0) if x.ndim == 1 else x


def load_deploy_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    spec = get_robot(args.get("robot", "g1"))
    if args.get("wm_contact", 0) or args.get("pi_arch", "mlp") != "mlp":
        raise ValueError("unsupported policy architecture")
    joints = len(spec.joint_names)
    future = args["goal_frames"]
    interface = args.get("interface", "joint")
    frame_dim = SPARSE5_FRAME if interface == "sparse5" else 15 + 2 * joints

    def widths(name):
        return tuple(map(int, args.get(name, "2048,1024,512,256").split(",")))

    policy = Policy(
        obs_dim(joints, interface, args.get("obs_err", "none")), future * frame_dim, joints,
        hist=args["hist"], enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
        **policy_kwargs(args, spec),
    )
    policy.load_state_dict(checkpoint["pi"])
    return policy.eval(), args, spec


class DeploySparse5(nn.Module):
    """Accept the three flat ONNX inputs with or without a leading batch dimension."""

    def __init__(self, pi, hist, future, joints, kin, kp, default_q):
        super().__init__()
        self.pi, self.H, self.K, self.W, self.J = pi, hist, future, future, joints
        self.P = 3 * joints + 6
        self.kin, self.kp = kin, kp
        self.register_buffer("q0", torch.tensor(default_q, dtype=torch.float32))
        self.register_buffer("sel", torch.arange(1, future + 1))

    @property
    def input_sizes(self):
        return self.H * self.P, self.H * 8, (self.W + 1) * 42

    def _kp(self, ref_kp):
        poses = ref_kp.unflatten(-1, (self.W + 1, 6, 7))
        return poses[..., :3], quat_to_mat(poses[..., 3:])

    def _goal(self, p, rot):
        heading = yaw_mat(rot[..., 0, 0, :, :]).transpose(-1, -2)[..., None, None, :, :]
        position = mv3(heading, p[..., self.sel, :, :] - p[..., :1, :1, :])
        ori = mat_to_6d(mm3(heading, rot[..., self.sel, :, :, :]))
        limbs = torch.cat((position[..., 2:, :], ori[..., 2:, :]), -1).flatten(-2)
        return torch.cat((position[..., 0, :], ori[..., 0, :], ori[..., 1, :], limbs), -1).flatten(-2)

    def goal(self, ref_kp):
        return self._goal(*self._kp(_batched(ref_kp)))

    def _err(self, history, live_root, pos, rot):
        q = history[..., -1, :self.J] + self.q0
        root = live_root[..., -1, :, :]
        body_pos, body_rot = self.kin.pose(mm3(yaw_mat(root).transpose(-1, -2), root), q, self.kp[1:])
        ref_heading = yaw_mat(rot[..., 0, 0, :, :]).transpose(-1, -2)[..., None, :, :]
        ref_pos = mv3(ref_heading, pos[..., 0, 1:, :] - pos[..., 0, :1, :])
        ref_rot = mm3(ref_heading, rot[..., 0, 1:, :, :])
        angular = so3_log(mm3(ref_rot.transpose(-1, -2), body_rot))
        return torch.cat((
            (body_pos - ref_pos)[..., 1:, :].flatten(-2),
            angular[..., 1:, :].flatten(-2), angular[..., 0, :],
        ), -1)

    def err(self, proprio, root_quat_hist, ref_kp):
        history = proprio.unflatten(-1, (self.H, self.P))
        quats = root_quat_hist.unflatten(-1, (self.H, 8))
        return self._err(history, quat_to_mat(quats[..., :4]), *self._kp(ref_kp))

    def _obs(self, proprio, root_quat_hist, pos, rot):
        history = proprio.unflatten(-1, (self.H, self.P))
        quats = root_quat_hist.unflatten(-1, (self.H, 8))
        live_root = quat_to_mat(quats[..., :4])
        rel = mat_to_6d(mm3(live_root.transpose(-1, -2), quat_to_mat(quats[..., 4:])))
        err = self._err(history, live_root, pos, rot)
        err = err[..., None, :].expand(*history.shape[:-1], err.shape[-1])
        return torch.cat((history, rel, err), -1)

    def obs(self, proprio, root_quat_hist, ref_kp):
        return self._obs(
            _batched(proprio), _batched(root_quat_hist), *self._kp(_batched(ref_kp)),
        )

    def features(self, proprio, root_quat_hist, ref_kp):
        pos, rot = self._kp(ref_kp)
        return self._obs(proprio, root_quat_hist, pos, rot), self._goal(pos, rot)

    def forward(self, proprio, root_quat_hist, ref_kp):
        actions = self.pi(*self.features(_batched(proprio), _batched(root_quat_hist), _batched(ref_kp)))
        return actions[0] if proprio.ndim == 1 else actions


def load_sparse5_deployment(checkpoint, device):
    policy, args, spec = load_deploy_policy(checkpoint)
    if args.get("interface") != "sparse5" or spec.name != "g1mj":
        raise ValueError("GPU inference requires a G1 MuJoCo Sparse5 checkpoint")
    kp = sparse5_bodies(spec.tracked_bodies)
    return DeploySparse5(
        policy, args["hist"], args["goal_frames"], len(spec.joint_names),
        Kinematics(spec, device), kp, spec.default_joint_pos_list(),
    ).to(device).eval()
