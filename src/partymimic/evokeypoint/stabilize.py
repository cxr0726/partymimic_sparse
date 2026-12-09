"""A-3 approach footstep preview and whole-body feedback with an FK witness per frame."""

import itertools

import mujoco as mj
import numpy as np
from scipy.interpolate import BPoly
from scipy.linalg import solve_banded
from scipy.spatial.transform import Rotation

from .ik import WholeBodyIK, rotation
from .skill import _interpolate


def _smooth(u):
    return u**3 * (10 + u * (-15 + 6 * u))


def _blend(first, last, u):
    turn = rotation(last[3:]) * rotation(first[3:]).inv()
    attitude = Rotation.from_rotvec(u * turn.as_rotvec()) * rotation(first[3:])
    return np.r_[
        first[:3] + u * (last[:3] - first[:3]), attitude.as_quat(scalar_first=True)
    ]


def _lipm_bvp(zmp, height, dt=0.02):
    """Solve the discrete 2D linear inverted pendulum BVP c'' = (g/h)(c - z)."""
    a = height / 9.81 / dt**2
    n = len(zmp)
    bands = np.zeros((3, n))
    bands[0, 1:] = -a
    bands[1] = 1.0 + 2.0 * a
    bands[2, :-1] = -a
    bands[1, [0, -1]] = 1.0
    bands[0, 1] = 0.0
    bands[2, -2] = 0.0
    return solve_banded((1, 1), bands, zmp)


def _preview_com(
    zmp, initial_xy, final_xy, com_height, first_idx, settle_idx, hold_idx, dt=0.02
):
    """Preview CoM XY from a ZMP schedule with C2 zero-velocity/acceleration endpoints."""
    z = np.asarray(zmp, dtype=float).copy()
    z[0] = initial_xy
    z[-1] = final_xy
    xy = _lipm_bvp(z, com_height, dt)
    first = min(max(2, int(first_idx)), len(xy) - 2)
    v0 = (xy[first + 1] - xy[first - 1]) / (2 * dt)
    a0 = (xy[first + 1] - 2 * xy[first] + xy[first - 1]) / dt**2
    entry = BPoly.from_derivatives(
        [0.0, first * dt],
        [[initial_xy, np.zeros(2), np.zeros(2)], [xy[first], v0, a0]],
    )
    xy[: first + 1] = entry(np.arange(first + 1) * dt)
    settle = min(max(first + 2, int(settle_idx)), len(xy) - 2)
    hold = min(max(settle + 2, int(hold_idx)), len(xy) - 1)
    v1 = (xy[settle] - xy[settle - 2]) / (2 * dt)
    a1 = (xy[settle] - 2 * xy[settle - 1] + xy[settle - 2]) / dt**2
    finish = BPoly.from_derivatives(
        [0.0, (hold - settle) * dt],
        [[xy[settle - 1], v1, a1], [final_xy, np.zeros(2), np.zeros(2)]],
    )
    xy[settle:hold] = finish(np.arange(1, hold - settle + 1) * dt)
    xy[hold:] = final_xy
    return xy


def retarget_approach(
    poses, stance, approach_end, *, grasp=None, milk_pose=None, steps=4
):
    """Alternate short footsteps toward the demonstrated stance and preview pelvis XY at 50 Hz.

    The swing/stance schedule uses fixed support feet and smooth swing clearance. The
    pelvis solves the constant-height linear inverted pendulum's divergent component
    backward along the center-of-pressure schedule, then integrates position forward.
    The manipulation targets after the approach are kept in their object frames.
    """
    nominal, support = _footsteps(poses, stance, approach_end, steps, tuck=False)
    if milk_pose is None or grasp is None:
        return nominal, support
    # Broad-phase clearance for the open Dex3 distal fingers during approach.
    # Open index/middle extend ~20 cm from the wrist; the A-3 carton is ~19 cm tall.
    wrist = nominal[:approach_end, 3]
    fingertip = wrist[:, :3] + rotation(wrist[:, 3:]).apply([0.20, 0.0, 0.0])
    center = np.asarray(milk_pose[:3]) + rotation(milk_pose[3:]).apply(
        [0.0, 0.0, 0.095]
    )
    if np.linalg.norm(fingertip - center, axis=1).min() >= 0.10:
        return nominal, support
    staged, support = _footsteps(poses, stance, approach_end, steps, tuck=True)
    t = np.arange(len(staged))
    envelope = _smooth(np.clip((t - 10) / 30, 0, 1)) * _smooth(
        np.clip((grasp - t) / 40, 0, 1)
    )
    # Withdraw toward the operator side of this table, then lower along the
    # pre-grasp segment. The original pose is recovered exactly at closure.
    staged[:, 3, :3] += envelope[:, None] * np.array([-0.070, -0.050, 0.060])
    return staged, support


def _footsteps(
    poses,
    stance,
    approach_end,
    steps,
    tuck,
    *,
    first_swing=None,
    continuous=False,
    landings=None,
    landing_offsets=None,
    stride_ticks=None,
):
    poses, stance = poses.copy(), stance.copy()
    end = approach_end
    start = 20
    duration = min(end - 45, 150) if tuck else min(end - 15, 165)
    if continuous or stride_ticks is not None:
        duration = end - 15
    if (
        steps < 2
        or (stride_ticks is None and steps % 2)
        or duration - start < steps * 8
    ):
        raise ValueError("Invalid foot-swing count or walking segment too short")
    first, last = poses[0].copy(), poses[end].copy()
    approach_goal = last.copy()
    if tuck:
        turn = rotation(last[0, 3:]) * rotation(first[0, 3:]).inv()
        for arm in (2, 3):
            last[arm, :3] = last[0, :3] + turn.apply(first[arm, :3] - first[0, :3])
            last[arm, 3:] = (turn * rotation(first[arm, 3:])).as_quat(scalar_first=True)
    feet = first[4:].copy()
    planned = np.tile(feet, (duration + 1, 1, 1))
    support = np.ones((duration + 1, 2), dtype=bool)
    pressure = np.tile(feet[:, :2].mean(axis=0), (duration + 1, 1))
    if stride_ticks is None:
        boundaries = np.linspace(start, duration + 1, steps + 1).astype(int)
    else:
        boundaries = np.r_[start, start + np.cumsum(stride_ticks)]
        boundaries[-1] += 1  # include the last landing before the two-foot hold
        if (
            len(stride_ticks) != steps
            or min(stride_ticks) < 8
            or boundaries[-1] != duration + 1
        ):
            raise ValueError("Forward swing schedule must cover the walking segment")
    if first_swing is None:
        first_swing = int(last[0, 1] < first[0, 1])
    sides = (first_swing, 1 - first_swing)
    if landings is None:
        phase = np.arange(steps)
        landings = (
            np.minimum(1.0, (phase + 1) / (steps - 1))
            if continuous
            else 2 * (phase // 2 + 1) / steps
        )
    for phase, (lo, hi) in enumerate(itertools.pairwise(boundaries)):
        swing = sides[phase % 2]
        support_xy = feet[1 - swing, :2]
        # In a forward transit, consecutive feet pass each other. A half-length
        # first landing starts the stride, and the final one collects the feet.
        destination = _blend(first[4 + swing], last[4 + swing], landings[phase])
        if landing_offsets is not None:
            destination[:2] += landing_offsets[phase]
        pressure_target = support_xy
        if stride_ticks is not None:
            yaw = rotation(feet[1 - swing, 3:]).as_euler("xyz")[2]
            inward = np.array([-np.sin(yaw), np.cos(yaw)]) * (1 if swing == 0 else -1)
            pressure_target = support_xy + 0.025 * inward
        ticks = hi - lo
        double_support = 3
        for k in range(ticks):
            i = lo + k
            u = np.clip((k - double_support) / (ticks - 1 - 2 * double_support), 0, 1)
            planned[i] = feet
            planned[i, swing] = _blend(feet[swing], destination, _smooth(u))
            # The forward arc reaches the ground with zero vertical velocity
            # and acceleration at both ends (HITCH's 4.5 cm swing envelope).
            lift = (
                64 * (u * (1 - u)) ** 3
                if stride_ticks is not None
                else np.sin(np.pi * u) ** 2
            )
            planned[i, swing, 2] += 0.045 * lift
            support[i, swing] = u <= 0 or u >= 1
            midpoint = (
                (feet[swing, :2] + support_xy) / 2
                if k < double_support
                else (destination[:2] + support_xy) / 2
            )
            distance = abs(k - np.clip(k, double_support, ticks - 1 - double_support))
            pressure[i] = pressure_target + _smooth(distance / double_support) * (
                midpoint - pressure_target
            )
        feet[swing] = destination

    foot_bias = (
        first[0, :2]
        - first[4:, :2].mean(axis=0)
        + last[0, :2]
        - last[4:, :2].mean(axis=0)
    ) / 2
    pressure += foot_bias
    decay = np.exp(-np.sqrt(9.81 / 0.70) * 0.02)
    diverging = np.empty_like(pressure)
    diverging[-1] = last[0, :2]
    for i in range(duration - 1, -1, -1):
        diverging[i] = decay * diverging[i + 1] + (1 - decay) * pressure[i]
    pelvis_xy = np.empty_like(pressure)
    pelvis_xy[0] = first[0, :2]
    for i in range(1, duration + 1):
        pelvis_xy[i] = decay * pelvis_xy[i - 1] + (1 - decay) * diverging[i - 1]
    for i in range(duration + 1):
        u = _smooth(np.clip((i - start) / (duration - start), 0, 1))
        for body in range(4):
            poses[i, body] = _blend(first[body], last[body], u)
            poses[i, body, :2] += pelvis_xy[i] - (
                first[0, :2] + u * (last[0, :2] - first[0, :2])
            )
        poses[i, 4:] = planned[i]
    stance[: duration + 1] = support
    for i in range(duration + 1, end):
        u = _smooth((i - duration) / (end - duration))
        poses[i] = np.stack(
            [
                _blend(a, b, u)
                for a, b in zip(poses[duration], approach_goal, strict=True)
            ]
        )
    stance[duration + 1 : end] = True
    return poses, stance


class WalkingIK(WholeBodyIK):
    """Use the quasi-static support-polygon constraint in double support.

    During a foot swing, the COM can leave the stance foot's footprint. The
    planned base motion then follows the inverted-pendulum preview instead.
    """

    def __init__(self, model, *, low_reach=False, anchor_liftoff=False):
        super().__init__(model, anchor_liftoff=anchor_liftoff)
        self.knee_bin_pairs = []
        if low_reach:
            bin_hulls = [
                i
                for i in range(model.ngeom)
                if model.geom(i).name.startswith("bin_convex_")
            ]
            self.knee_bin_pairs = [
                (model.geom(f"{side}_{segment}_collision").id, hull)
                for side in ("left", "right")
                for segment in ("shin", "thigh")
                for hull in bin_hulls
            ]

    def _constraints(self, stance_poses, *, reserve_thigh_clearance=False):
        rows, lower, upper = super()._constraints(
            stance_poses if len(stance_poses) == 2 else [],
            reserve_thigh_clearance=reserve_thigh_clearance,
        )
        if not len(stance_poses):
            return rows, lower, upper
        # A low grasp flexes both knees beside the fixed bin. Constrain the
        # signed distance from either adjacent leg capsule to its convex hulls.
        for leg, hull in self.knee_bin_pairs:
            segment = np.empty(6)
            distance = mj.mj_geomDistance(
                self.model, self.data, leg, hull, 0.040, segment
            )
            if distance >= 0.040 or abs(distance) < 1e-9:
                continue
            normal = (segment[3:] - segment[:3]) / distance
            rows.append(
                -normal @ self._point_jac(self.model.geom_bodyid[leg], segment[:3])
            )
            lower.append(min(0.025 - distance, 0.003))
            upper.append(np.inf)
        return rows, lower, upper


class FeasibleReference:
    """Local whole-body damped least-squares corrections about the nominal IK path.

    The solve favors the active wrist, penalizes base/torso rotation and motion
    of the ankles, and produces one generalized-coordinate witness per pose.
    Clamp joint positions and speeds across both the emitted frame and its
    lookahead. The caller supplies the last emitted joints on its current branch.
    """

    def __init__(self, ik, states, poses, initial_qpos):
        self.ik, self.states = ik, np.asarray(states)
        self.data = mj.MjData(ik.model)
        self.data.qpos[:] = initial_qpos
        if len(poses) != len(states):
            raise ValueError("Expected one nominal configuration per pose")
        maps = []
        for state in states:
            self._forward(state)
            mj.mj_comPos(ik.model, self.data)
            pos, ori = [], []
            for bid in ik.bodies:
                jp = np.empty((3, ik.model.nv))
                jr = np.empty_like(jp)
                mj.mj_jacBody(ik.model, self.data, jp, jr, bid)
                pos.append(jp[:, ik.vidx])
                ori.append(jr[:, ik.vidx])
            pos_weights = (5.0, 0.0, 2.0, 10.0, 22.0, 22.0)
            rot_weights = (2.0, 1.5, 0.8, 1.9, 2.0, 2.0)
            costs = np.vstack(
                [
                    *(j * w for j, w in zip(pos, pos_weights, strict=True)),
                    *(j * w for j, w in zip(ori, rot_weights, strict=True)),
                ]
            )
            maps.append(
                np.linalg.solve(
                    costs.T @ costs + 0.01 * np.eye(35), pos[3].T * pos_weights[3] ** 2
                )
            )
        self.maps = np.stack(maps)

    def _forward(self, state):
        ik, d = self.ik, self.data
        d.qpos[ik.root_q : ik.root_q + 7] = state[:7]
        d.qpos[ik.qidx] = state[7:]
        mj.mj_kinematics(ik.model, d)

    def window(
        self,
        indices,
        wrist_offset_xyz,
        navigation_velocity_xy,
        *,
        previous_joints=None,
        previous_forecast=None,
        blend=1.0,
    ):
        ik = self.ik
        states = self.states[indices].copy()
        delta = self.maps[indices] @ np.asarray(wrist_offset_xyz)
        bound = np.max(abs(delta[:, 6:]), axis=1)
        delta *= np.minimum(1.0, 0.65 / np.maximum(bound, 1e-9))[:, None]
        states[:, :3] += delta[:, :3]
        states[:, :2] += 0.02 * np.arange(len(states))[:, None] * navigation_velocity_xy
        states[:, 3:7] = (
            rotation(states[:, 3:7]) * Rotation.from_rotvec(delta[:, 3:6])
        ).as_quat(scalar_first=True)
        states[:, 7:] = np.clip(states[:, 7:] + delta[:, 6:], *ik.limits.T)
        if previous_forecast is not None:
            states[:, :7] = _interpolate(previous_forecast[:, :7], states[:, :7], blend)
            states[:, 7:] = previous_forecast[:, 7:] + blend * (
                states[:, 7:] - previous_forecast[:, 7:]
            )
        packet = np.empty((len(indices), 6, 7))
        for i, state in enumerate(states):
            if previous_joints is not None:
                state[7:] = np.clip(
                    state[7:],
                    previous_joints - ik.max_step,
                    previous_joints + ik.max_step,
                )
            previous_joints = state[7:]
            self._forward(state)
            packet[i] = np.c_[self.data.xpos[ik.bodies], self.data.xquat[ik.bodies]]
        return packet, states
