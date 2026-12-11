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
from .skill import _quintic, compose, inverse

THIGH_TRACKING_RESERVE_M = 0.055
MIN_NOMINAL_THIGH_CLEARANCE_M = 0.015
# Conservative inset footprint of mjlab G1's collision capsules.
_SOLE_CORNERS = np.array(
    [
        [-0.045, -0.024, -0.032],
        [-0.045, 0.024, -0.032],
        [0.11, -0.024, -0.032],
        [0.11, 0.024, -0.032],
    ]
)


def rotation(quat):
    return Rotation.from_quat(quat, scalar_first=True)


def _anchor_swing(nominal, foot_at_liftoff):
    """Start at the last solved foot pose and fade its offset before touchdown."""
    weight = 1.0 - _quintic(np.arange(len(nominal)) / max(1, len(nominal) - 1))
    swing = nominal.copy()
    swing[:, :3] += weight[:, None] * (foot_at_liftoff[:3] - nominal[0, :3])
    correction = rotation(foot_at_liftoff[3:]) * rotation(nominal[0, 3:]).inv()
    swing[:, 3:] = (
        Rotation.from_rotvec(weight[:, None] * correction.as_rotvec())
        * rotation(nominal[:, 3:])
    ).as_quat(scalar_first=True)
    return swing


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
    def __init__(self, model, *, anchor_liftoff=False):
        self.model = model
        self.anchor_liftoff = anchor_liftoff
        self.data = mj.MjData(model)
        self._support_hull = None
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
        self.waist_indices = [
            G1_JOINT_NAMES.index(name)
            for name in ("waist_roll_joint", "waist_pitch_joint")
        ]
        # Keep the torso and shins clear of the work surface, and the forearms clear of the trunk.
        table = [
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith("table")
            and (model.geom_contype[i] or model.geom_conaffinity[i])
        ]
        # At low tables a flexed thigh can hit the edge even if the nominal
        # keypoints are clear. Reserve room for the measured tracking error.
        guards = (
            "torso_collision",
            "pelvis_collision",
            "left_shin_collision",
            "right_shin_collision",
            "left_thigh_collision",
            "right_thigh_collision",
        )
        self.pairs = [(model.geom(name).id, t, 0.008) for name in guards for t in table]
        self.thigh_table_pairs = {
            (model.geom(name).id, t)
            for name in guards
            if "thigh" in name
            for t in table
        }
        torso = model.geom("torso_collision").id
        for side in ("left", "right"):
            for part in ("elbow_yaw", "wrist"):
                self.pairs.append(
                    (model.geom(f"{side}_{part}_collision").id, torso, 0.008)
                )

    def _point_jac(self, body, point):
        jac = np.zeros((3, self.model.nv))
        mj.mj_jac(self.model, self.data, jac, None, point, body)
        return jac[:, self.vidx]

    def minimum_thigh_table_gap(self, states):
        """Assess a nominal pick's capsule-to-table clearance with full-body FK."""
        d = mj.MjData(self.model)
        closest = 1.0
        for state in states:
            d.qpos[self.root_q : self.root_q + 7] = state[:7]
            d.qpos[self.qidx] = state[7:]
            mj.mj_kinematics(self.model, d)
            for leg, table in self.thigh_table_pairs:
                closest = min(
                    closest, mj.mj_geomDistance(self.model, d, leg, table, 1.0, None)
                )
        return float(closest)

    def _constraints(self, stance_poses, *, reserve_thigh_clearance=False):
        m, d = self.model, self.data
        rows, lower, upper = [], [], []
        if len(stance_poses):
            key = stance_poses.tobytes()
            if self._support_hull is None or self._support_hull[0] != key:
                vertices = np.concatenate(
                    [rotation(p[3:]).apply(_SOLE_CORNERS)[:, :2] + p[:2] for p in stance_poses]
                )
                self._support_hull = key, ConvexHull(vertices).equations
            com = d.subtree_com[self.bodies[0], :2]
            jac = np.empty((3, m.nv))
            mj.mj_jacSubtreeCom(m, d, jac, self.bodies[0])
            for line in self._support_hull[1]:
                normal, offset = line[:2], line[2]
                margin = -(normal @ com + offset)
                rows.append(normal @ jac[:2, self.vidx])
                lower.append(-np.inf)
                upper.append(
                    max(margin, -0.005)
                )  # recover an initial outside CoM over several ticks
        for first, second, clearance in self.pairs:
            if reserve_thigh_clearance and (first, second) in self.thigh_table_pairs:
                clearance = THIGH_TRACKING_RESERVE_M
            segment = np.empty(6)
            lookahead = max(0.05, clearance + 0.015)
            dist = mj.mj_geomDistance(m, d, first, second, lookahead, segment)
            if dist >= lookahead or abs(dist) < 1e-9:
                continue
            normal = (segment[3:] - segment[:3]) / dist
            j1 = self._point_jac(m.geom_bodyid[first], segment[:3])
            j2 = self._point_jac(m.geom_bodyid[second], segment[3:])
            rows.append(normal @ (j2 - j1))
            lower.append(min(clearance - dist, 0.005))
            upper.append(np.inf)
        return rows, lower, upper

    def solve(
        self,
        targets,
        stance,
        initial_qpos,
        *,
        passive_left_in_pelvis=False,
        sagittal_pick_end=None,
        reserve_thigh_clearance=False,
        frame_count=None,
    ):
        """Return feasible FK poses and robot qpos for execution.

        For a passive left wrist the supplied pelvis-to-wrist transform is the task.
        The other keypoints keep their world-space targets.
        A low pick can favor a neutral lateral waist and a modest forward bend
        up to the end of its near-table lift, before carrying or placement.
        A prefix solve retains the full input stance and targets so that
        liftoff blending still sees the original touchdown.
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
        frame_count = len(targets) if frame_count is None else frame_count
        if not 1 <= frame_count <= len(targets):
            raise ValueError("IK frame count must be inside the reference")
        if self.anchor_liftoff:
            targets = targets.copy()
        m, d = self.model, self.data
        d.qpos[:] = initial_qpos
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        poses = np.empty_like(targets[:frame_count], dtype=float)
        states = np.empty((frame_count, 36))
        pinned = {}
        if passive_left_in_pelvis:
            left_local = compose(inverse(targets[:, 0]), targets[:, 2])
        if sagittal_pick_end is not None:
            # The A-3 floor is at z=0. Fade in as the right wrist descends
            # below standing height, then fade out before leaving the table.
            low_wrist = np.clip((0.72 - targets[:, 3, 2]) / 0.19, 0.0, 1.0)
            lift = np.clip((sagittal_pick_end - np.arange(len(targets))) / 25, 0, 1)
            pick_weight = low_wrist * lift**2 * (3 - 2 * lift)
            joint_weights = np.array([3.0, 1.1])
            waist_rows = (
                joint_weights[:, None] * self.identity[6 + np.array(self.waist_indices)]
            )
            waist_target = np.deg2rad([0.0, 16.0])
        for frame, (target, support) in enumerate(
            zip(targets[:frame_count], stance[:frame_count], strict=True)
        ):
            desired = target.copy()
            for side in range(2):
                if support[side]:
                    desired[4 + side] = pinned.setdefault(
                        side, desired[4 + side].copy()
                    )
                elif pinned.pop(side, None) is not None and self.anchor_liftoff:
                    foot_index = 4 + side
                    later_support = np.flatnonzero(stance[frame:, side])
                    stop = frame + later_support[0] + 1 if len(later_support) else len(targets)
                    foot = self.bodies[foot_index]
                    held = np.r_[d.xpos[foot], d.xquat[foot]]
                    swing = _anchor_swing(targets[frame:stop, foot_index], held)
                    targets[frame:stop, foot_index] = swing
                    desired[foot_index] = swing[0]
            if passive_left_in_pelvis:
                root = self.bodies[0]
                desired[2] = compose(
                    np.r_[d.xpos[root], d.xquat[root]], left_local[frame]
                )
            # Vectorize over the six bodies while preserving the world-axis
            # quaternion product used by the rotational Jacobian.
            rot_errors = (
                rotation(desired[:, 3:]) * rotation(d.xquat[self.bodies]).inv()
            ).as_rotvec()
            A, b = [], []
            for i, bid in enumerate(self.bodies):
                jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
                mj.mj_jacBody(m, d, jp, jr, bid)
                if i == 2 and passive_left_in_pelvis:
                    # The desired point moves and rotates with the pelvis during
                    # this solve. Its Jacobian must be subtracted from the wrist's.
                    jp_goal, jr_goal = np.empty_like(jp), np.empty_like(jr)
                    mj.mj_jac(m, d, jp_goal, jr_goal, desired[i, :3], root)
                    jp -= jp_goal
                    jr -= jr_goal
                wp = (5.0, 0.0, 5.0, 9.0, 7.0, 7.0)[i]
                if i >= 4 and support[i - 4]:
                    wp = 30.0
                wr = (1.6, 1.1, 1.0, 1.3, 1.8, 1.8)[i]
                if i == 0 and sagittal_pick_end is not None and pick_weight[frame] > 0:
                    # Level the pelvis lateral axis softly: rotating its unit
                    # vector s by dθ changes s·up by (s × up)·dθ. This leaves
                    # hip-driven forward bending free while limiting side lean.
                    side = d.xmat[bid].reshape(3, 3)[:, 1]
                    weight = pick_weight[frame]
                    axis = np.cross(side, [0, 0, 1])
                    A.append((weight * axis @ jr[:, self.vidx])[None, :])
                    b.append(np.array([-weight * side[2]]))
                if wp:
                    A.append(wp * jp[:, self.vidx])
                    b.append(wp * (desired[i, :3] - d.xpos[bid]))
                A.append(wr * jr[:, self.vidx])
                b.append(wr * rot_errors[i])
            q = d.qpos[self.qidx]
            A.append(0.035 * self.identity[6:])
            b.append(0.035 * (self.posture - q))
            if sagittal_pick_end is not None and pick_weight[frame] > 0:
                weight = pick_weight[frame]
                A.append(weight * waist_rows)
                b.append(
                    weight * joint_weights * (waist_target - q[self.waist_indices])
                )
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
            rows, lower, upper = self._constraints(
                desired[4:][support], reserve_thigh_clearance=reserve_thigh_clearance
            )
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
            if result.info.status_val == osqp.SolverStatus.OSQP_MAX_ITER_REACHED:
                # Continue the same workspace with its current primal and dual iterates.
                qp.update_settings(max_iter=9000)
                result = qp.solve(raise_error=False)
            if result.info.status_val == osqp.SolverStatus.OSQP_MAX_ITER_REACHED:
                # A stalled adaptive penalty can leave a feasible problem unresolved.
                # Change only the ADMM penalty, keeping geometry and tolerances intact.
                qp.update_settings(max_iter=3000, rho=1.0)
                result = qp.solve(raise_error=False)
            if result.info.status_val not in (1, 2):
                raise ValueError(f"IK failed at frame {frame}: {result.info.status}")
            velocity = np.zeros(m.nv)
            velocity[self.vidx] = result.x
            mj.mj_integratePos(m, d.qpos, velocity, 1.0)
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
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
