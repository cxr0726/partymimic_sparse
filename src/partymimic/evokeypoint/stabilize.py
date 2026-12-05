"""A-3 approach footstep preview and whole-body feedback with an FK witness per frame."""

import itertools

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .ik import WholeBodyIK, rotation


def _smooth(u):
    return u**3 * (10 + u * (-15 + 6 * u))


def _blend(first, last, u):
    turn = rotation(last[3:]) * rotation(first[3:]).inv()
    attitude = Rotation.from_rotvec(u * turn.as_rotvec()) * rotation(first[3:])
    return np.r_[
        first[:3] + u * (last[:3] - first[:3]), attitude.as_quat(scalar_first=True)
    ]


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


def _footsteps(poses, stance, approach_end, steps, tuck, *, first_swing=None):
    poses, stance = poses.copy(), stance.copy()
    end = approach_end
    start = 20
    duration = min(end - 45, 150) if tuck else min(end - 15, 165)
    if steps < 2 or steps % 2 or duration - start < steps * 8:
        raise ValueError(
            "The approach must allow an even number of foot swings of at least 8 ticks"
        )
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
    boundaries = np.linspace(start, duration + 1, steps + 1).astype(int)
    if first_swing is None:
        first_swing = int(last[0, 1] < first[0, 1])
    sides = (first_swing, 1 - first_swing)
    for phase, (lo, hi) in enumerate(itertools.pairwise(boundaries)):
        swing = sides[phase % 2]
        support_xy = feet[1 - swing, :2]
        destination = _blend(
            first[4 + swing], last[4 + swing], 2 * (phase // 2 + 1) / steps
        )
        ticks = hi - lo
        double_support = 3
        for k in range(ticks):
            i = lo + k
            u = np.clip((k - double_support) / (ticks - 1 - 2 * double_support), 0, 1)
            planned[i] = feet
            planned[i, swing] = _blend(feet[swing], destination, _smooth(u))
            planned[i, swing, 2] += 0.045 * np.sin(np.pi * u) ** 2
            support[i, swing] = u <= 0 or u >= 1
            midpoint = (
                (feet[swing, :2] + support_xy) / 2
                if k < double_support
                else (destination[:2] + support_xy) / 2
            )
            distance = abs(k - np.clip(k, double_support, ticks - 1 - double_support))
            pressure[i] = support_xy + _smooth(distance / double_support) * (
                midpoint - support_xy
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

    def _constraints(self, stance_poses):
        return super()._constraints(stance_poses if len(stance_poses) == 2 else [])


class FeasibleReference:
    """Local whole-body damped least-squares corrections about the nominal IK path.

    The solve favors the active wrist, penalizes base/torso rotation and motion
    of the ankles, and produces one generalized-coordinate witness per pose.
    Clamp joint positions and within-window speed; physical contacts are checked
    independently in the executed rollout.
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

    def window(self, indices, wrist_offset_xyz, navigation_velocity_xy):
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
        packet = np.empty((len(indices), 6, 7))
        for i, state in enumerate(states):
            if i:
                state[7:] = np.clip(
                    state[7:],
                    states[i - 1, 7:] - ik.max_step,
                    states[i - 1, 7:] + ik.max_step,
                )
            self._forward(state)
            packet[i] = np.c_[self.data.xpos[ik.bodies], self.data.xquat[ik.bodies]]
        return packet, states
