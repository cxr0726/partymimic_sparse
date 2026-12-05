"""Differential floating-base IK for a 50 Hz sparse5 reference in the A-3 scene."""

from __future__ import annotations

import mujoco as mj
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from partymimic.g1.g1_constants import G1_JOINT_NAMES, motor_of
from partymimic.motion import CONTROL_DT

from .scene import BODY_NAMES
from .skill import compose, inverse


def rotation(quat):
    return Rotation.from_quat(quat, scalar_first=True)


def encode_windows(windows):
    """Pack the actual planner packets, including world-position feedback at each control tick."""
    windows = np.asarray(windows)
    n, horizon = windows.shape[:2]
    rot = (
        rotation(windows[..., 3:].reshape(-1, 4))
        .as_matrix()
        .reshape(n, horizon, 6, 3, 3)
    )
    yaw = np.arctan2(rot[:, 0, 0, 1, 0], rot[:, 0, 0, 0, 0])
    inv = Rotation.from_euler("z", -yaw[:, None]).as_matrix()
    relative = windows[:, 1:, :, :3] - windows[:, :1, :1, :3]
    pos = np.einsum("tij,tkbj->tkbi", inv, relative)
    ori = np.einsum("tij,tkbjl->tkbil", inv, rot[:, 1:])[..., :2].reshape(
        n, horizon - 1, 6, 6
    )
    ends = np.concatenate((pos[:, :, 2:], ori[:, :, 2:]), axis=-1)
    return np.concatenate(
        (pos[:, :, 0], ori[:, :, 0], ori[:, :, 1], ends.reshape(n, horizon - 1, 36)),
        axis=-1,
    ).astype(np.float32)


class WholeBodyIK:
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.bodies = np.array([model.body(n).id for n in BODY_NAMES])
        joints = np.array([model.joint(n).id for n in G1_JOINT_NAMES])
        root_joint = model.body_jntadr[self.bodies[0]]
        if model.jnt_type[root_joint] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("IK expects a floating pelvis")
        self.root_q = int(model.jnt_qposadr[root_joint])
        self.qidx = model.jnt_qposadr[joints]
        root_v = model.jnt_dofadr[root_joint]
        self.vidx = np.r_[np.arange(root_v, root_v + 6), model.jnt_dofadr[joints]]
        self.limits = model.jnt_range[joints]
        self.max_step = CONTROL_DT * np.array([motor_of(n)[1] for n in G1_JOINT_NAMES])
        self.posture = np.array(
            [
                0.65 if "knee" in n else -0.32 if "hip_pitch" in n else 0.0
                for n in G1_JOINT_NAMES
            ]
        )
        self.identity = np.eye(len(self.vidx))
        # Keep the torso and shins clear of the work surface, and the forearms clear of the trunk.
        table = [
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith("table")
            and (model.geom_contype[i] or model.geom_conaffinity[i])
        ]
        guard = [
            model.geom(n).id
            for n in (
                "torso_collision",
                "pelvis_collision",
                "left_shin_collision",
                "right_shin_collision",
                "left_thigh_collision",
                "right_thigh_collision",
            )
        ]
        self.pairs = [(g, t) for g in guard for t in table]
        for side in ("left", "right"):
            for part in ("elbow_yaw", "wrist"):
                self.pairs.append((model.geom(f"{side}_{part}_collision").id, guard[0]))

    def _point_jac(self, body, point):
        jac = np.zeros((3, self.model.nv))
        mj.mj_jac(self.model, self.data, jac, None, point, body)
        return jac[:, self.vidx]

    def _constraints(self, stance_poses):
        m, d = self.model, self.data
        rows, lower, upper = [], [], []
        if len(stance_poses):
            # Conservative inset footprint of mjlab G1's collision capsules.
            corners = np.array(
                [
                    [-0.045, -0.024, -0.032],
                    [-0.045, 0.024, -0.032],
                    [0.11, -0.024, -0.032],
                    [0.11, 0.024, -0.032],
                ]
            )
            vertices = np.concatenate(
                [rotation(p[3:]).apply(corners)[:, :2] + p[:2] for p in stance_poses]
            )
            hull = ConvexHull(vertices)
            com = d.subtree_com[self.bodies[0], :2]
            jac = np.empty((3, m.nv))
            mj.mj_jacSubtreeCom(m, d, jac, self.bodies[0])
            for line in hull.equations:
                normal, offset = line[:2], line[2]
                margin = -(normal @ com + offset)
                rows.append(normal @ jac[:2, self.vidx])
                lower.append(-np.inf)
                upper.append(
                    max(margin, -0.005)
                )  # recover an initial outside CoM over several ticks
        for first, second in self.pairs:
            segment = np.empty(6)
            dist = mj.mj_geomDistance(m, d, first, second, 0.05, segment)
            if dist >= 0.05 or abs(dist) < 1e-9:
                continue
            normal = (segment[3:] - segment[:3]) / dist
            j1 = self._point_jac(m.geom_bodyid[first], segment[:3])
            j2 = self._point_jac(m.geom_bodyid[second], segment[3:])
            rows.append(normal @ (j2 - j1))
            lower.append(min(0.008 - dist, 0.005))
            upper.append(np.inf)
        return rows, lower, upper

    def solve(self, targets, stance, initial_qpos, *, passive_left_in_pelvis=False):
        """Return feasible FK poses and robot qpos for execution.

        For a passive left wrist the supplied pelvis-to-wrist transform is the task.
        The other keypoints keep their world-space targets.
        """
        targets, stance = np.asarray(targets), np.asarray(stance, dtype=bool)
        if (
            targets.shape != (len(targets), 6, 7)
            or stance.shape != (len(targets), 2)
            or not len(targets)
        ):
            raise ValueError(
                "expected a nonempty [T,6,7] reference and [T,2] stance mask"
            )
        m, d = self.model, self.data
        d.qpos[:] = initial_qpos
        poses = np.empty_like(targets, dtype=float)
        states = np.empty((len(targets), 36))
        pinned = {}
        if passive_left_in_pelvis:
            left_local = compose(inverse(targets[:, 0]), targets[:, 2])
        for frame, (target, support) in enumerate(zip(targets, stance, strict=True)):
            mj.mj_forward(m, d)
            desired = target.copy()
            for side in range(2):
                if support[side]:
                    desired[4 + side] = pinned.setdefault(
                        side, desired[4 + side].copy()
                    )
                else:
                    pinned.pop(side, None)
            A, b = [], []
            for i, bid in enumerate(self.bodies):
                jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
                mj.mj_jacBody(m, d, jp, jr, bid)
                if i == 2 and passive_left_in_pelvis:
                    # The desired point moves and rotates with the pelvis during
                    # this solve. Its Jacobian must be subtracted from the wrist's.
                    root = self.bodies[0]
                    desired[i] = compose(
                        np.r_[d.xpos[root], d.xquat[root]], left_local[frame]
                    )
                    jp_goal, jr_goal = np.empty_like(jp), np.empty_like(jr)
                    mj.mj_jac(m, d, jp_goal, jr_goal, desired[i, :3], root)
                    jp -= jp_goal
                    jr -= jr_goal
                wp = (5.0, 0.0, 5.0, 9.0, 7.0, 7.0)[i]
                if i >= 4 and support[i - 4]:
                    wp = 30.0
                wr = (1.6, 1.1, 1.0, 1.3, 1.8, 1.8)[i]
                if wp:
                    A.append(wp * jp[:, self.vidx])
                    b.append(wp * (desired[i, :3] - d.xpos[bid]))
                error_rot = rotation(desired[i, 3:]) * rotation(d.xquat[bid]).inv()
                A.append(wr * jr[:, self.vidx])
                b.append(wr * error_rot.as_rotvec())
            q = d.qpos[self.qidx]
            A.append(0.035 * self.identity[6:])
            b.append(0.035 * (self.posture - q))
            a, residual = np.vstack(A), np.concatenate(b)
            lo = np.r_[
                np.full(3, -0.06),
                np.full(3, -0.12),
                np.maximum(-self.max_step, self.limits[:, 0] - q),
            ]
            hi = np.r_[
                np.full(3, 0.06),
                np.full(3, 0.12),
                np.minimum(self.max_step, self.limits[:, 1] - q),
            ]
            rows, lower, upper = self._constraints(desired[4:][support])
            C = np.vstack([self.identity, *rows])
            qp = osqp.OSQP()
            qp.setup(
                P=sparse.csc_matrix(np.triu(a.T @ a + 0.025 * self.identity)),
                q=-a.T @ residual,
                A=sparse.csc_matrix(C),
                l=np.r_[lo, lower],
                u=np.r_[hi, upper],
                eps_abs=2e-5,
                eps_rel=2e-5,
                max_iter=3000,
                verbose=False,
                polishing=False,
            )
            result = qp.solve(raise_error=False)
            if result.info.status_val not in (1, 2):
                raise ValueError(f"IK failed at frame {frame}: {result.info.status}")
            velocity = np.zeros(m.nv)
            velocity[self.vidx] = result.x
            mj.mj_integratePos(m, d.qpos, velocity, 1.0)
            mj.mj_forward(m, d)
            poses[frame] = np.c_[d.xpos[self.bodies], d.xquat[self.bodies]]
            states[frame] = np.r_[
                d.qpos[self.root_q : self.root_q + 7], d.qpos[self.qidx]
            ]
        return poses, states


def verify_fk_packets(ik, windows, states):
    """Independently recompute every transmitted body pose from its root + SDK29 witness."""
    windows, states = np.asarray(windows), np.asarray(states)
    if (
        windows.ndim != 4
        or min(windows.shape[:2]) < 1
        or states.shape != (*windows.shape[:2], 36)
        or windows.shape[2:] != (6, 7)
    ):
        raise ValueError(
            "FK certification requires one 36D configuration for every reference frame"
        )
    if not np.isfinite(windows).all() or not np.isfinite(states).all():
        return {"passed": False, "reason": "nonfinite reference pose or configuration"}
    for quats in (windows[..., 3:], states[..., 3:7]):
        if np.max(np.abs(np.linalg.norm(quats, axis=-1) - 1)) > 1e-6:
            return {"passed": False, "reason": "nonunit reference quaternion"}
    m = ik.model
    d = mj.MjData(m)
    worst_position = worst_angle = 0.0
    for packet, trajectory in zip(windows, states, strict=True):
        for pose, q in zip(packet, trajectory, strict=True):
            d.qpos[ik.root_q : ik.root_q + 7] = q[:7]
            d.qpos[ik.qidx] = q[7:]
            mj.mj_kinematics(m, d)
            worst_position = max(
                worst_position,
                float(np.max(np.linalg.norm(pose[:, :3] - d.xpos[ik.bodies], axis=1))),
            )
            dot = np.abs(np.sum(pose[:, 3:] * d.xquat[ik.bodies], axis=1))
            worst_angle = max(
                worst_angle, float(2 * np.arccos(np.clip(dot.min(), 0.0, 1.0)))
            )
    joints = states[..., 7:]
    bound_error = float(
        max(0.0, np.max(ik.limits[:, 0] - joints), np.max(joints - ik.limits[:, 1]))
    )
    speed_ratio = float(
        np.max(np.abs(np.diff(joints, axis=1)) / ik.max_step, initial=0.0)
    )
    emitted_speed_ratio = float(
        np.max(np.abs(np.diff(joints[:, 0], axis=0)) / ik.max_step, initial=0.0)
    )
    passed = bool(
        worst_position <= 1e-6
        and worst_angle <= 1e-5
        and bound_error <= 5e-5
        and max(speed_ratio, emitted_speed_ratio) <= 1.002
    )
    return {
        "passed": passed,
        "max_position_m": worst_position,
        "max_orientation_rad": worst_angle,
        "max_joint_limit_excess_rad": bound_error,
        "max_in_window_speed_ratio": speed_ratio,
        "max_emitted_speed_ratio": emitted_speed_ratio,
    }
