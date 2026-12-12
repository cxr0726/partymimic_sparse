"""Double-support diagnostics and offline post-release recovery for Plan A."""

from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.g1.g1_constants import G1_JOINT_NAMES

from ..ik import verify_fk_packets
from ..skill import _interpolate, _quintic
from ..stabilize import WalkingIK
from ..walking import _yaw

SETTLE_TAIL_TICKS = 45
WRIST_RETRACT_TICKS = 24
FINAL_STILL_TICKS = 10
MAX_ANKLE_TRAVEL_M = 0.02
MIN_FOOT_LOAD_N = 20.0


def measure_stance(rows, ticks, audit_only_ticks=0):
    """Include both ends of the recorded interval. Ignore optional post-roll."""
    stop = len(rows) - audit_only_ticks
    first = stop - ticks - 1
    if ticks < 1 or audit_only_ticks < 0 or first < 0:
        raise ValueError("Terminal stance requires the entire recorded hold interval")
    tail = rows[first:stop]
    feet = np.stack([row["actual"][4:6, :2] for row in tail])
    loads = np.stack([row["foot_ground_N"] for row in tail])
    if not (np.isfinite(feet).all() and np.isfinite(loads).all()):
        return {"passed": False, "reason": "nonfinite_stance"}
    displacement = np.linalg.norm(feet - feet[0], axis=-1)
    low = loads < MIN_FOOT_LOAD_N
    drift = displacement > MAX_ANKLE_TRAVEL_M
    events = np.flatnonzero((low | drift).any(axis=1))
    return {
        "passed": not events.size,
        "first_frame": first,
        "last_frame": stop - 1,
        "first_violation": first + int(events[0]) if events.size else None,
        "ankle_max_xy_m": displacement.max(axis=0).tolist(),
        "min_ground_N": loads.min(axis=0).tolist(),
        "unloaded_observations": low.sum(axis=0).tolist(),
    }


def stance_results(rows, vla, ticks, audit_only_ticks):
    checks = {"full": measure_stance(rows, ticks, audit_only_ticks)}
    if vla is not None:
        for key in ("50_15", "50_20"):
            checks[key] = vla["variants"][key]["terminal_stance"]
    return {"passed": all(x["passed"] for x in checks.values()), "variants": checks}


def _fk(ik, state):
    d = ik.data
    d.qpos[ik.root_q : ik.root_q + 7] = state[:7]
    d.qpos[ik.qidx] = state[7:]
    mj.mj_kinematics(ik.model, d)
    mj.mj_comPos(ik.model, d)
    return np.c_[d.xpos[ik.bodies], d.xquat[ik.bodies]]


def _rise_targets(ik, origin, feet, length, *, center):
    """Interpolate a relaxed G1 posture, lifting before centering over the feet."""
    yaw = _yaw(origin[:7])
    heading = Rotation.from_euler("z", yaw)
    goal = origin.copy()
    midpoint = feet[:, :2].mean(axis=0)
    goal[:2] = midpoint + heading.apply([0.02 if center else -0.02, 0, 0])[:2]
    goal[2] = 0.765
    goal[3:7] = heading.as_quat(scalar_first=True)
    goal[19:22] = 0.0  # waist
    for start, side in ((22, 1), (29, -1)):
        goal[start:start + 7] = (0.10, side * 0.26, 0, 0.30, 0, 0, 0)
    if center:
        # Compensate for the bent legs and forward arm mass of the starting pose.
        _fk(ik, goal)
        goal[:2] += goal[:2] - ik.data.subtree_com[ik.bodies[0], :2]
    u = _quintic(np.linspace(0.0, 1.0, length + 1)[1:])[:, None]
    targets = (1 - u) * origin + u * goal
    targets[:, :7] = _interpolate(origin[:7], goal[:7], u)
    return targets


def _whole_body(ik, start, targets, feet, offset):
    """Align with the physical table for collision checks and restore the command XY gauge."""
    poses = np.stack([_fk(ik, q) for q in targets])
    poses[:, 4:] = feet
    poses[:, :, :2] += offset
    _fk(ik, start)
    initial = ik.data.qpos.copy()
    initial[ik.root_q : ik.root_q + 2] += offset
    solved, states = ik.solve(poses, np.ones((len(poses), 2), bool), initial)
    solved[:, :, :2] -= offset
    states[:, :2] -= offset
    return solved, states


def upright_candidate(
    scene, command, witness, release, hold_start, hold_ticks, side, measured_feet, *, separation,
):
    """Return one frozen, FK-backed candidate, with no changes through hand opening."""
    # Use neutral finger positions for a reproducible nominal CoM, independent of
    # the last simulator rollout. Finger motion itself is never rewritten.
    cmd, states = command.copy(), witness.copy()
    # The hold follows the existing wrist withdrawal. Start the rise halfway
    # through withdrawal, while there is still time to prevent a heel step.
    first = hold_start - SETTLE_TAIL_TICKS + WRIST_RETRACT_TICKS // 2
    pivot = hold_start + 1
    last = hold_start + hold_ticks - FINAL_STILL_TICKS
    if not release < first < pivot < last < len(command):
        raise ValueError("Insufficient double support after release")
    ik = WalkingIK(scene.model)
    feet = cmd[first, 4:].copy()
    offset = measured_feet[:, :2].mean(0) - feet[:, :2].mean(0)
    passive = "left" if side == 1 else "right"
    joint = 7 + G1_JOINT_NAMES.index(f"{passive}_shoulder_roll_joint")
    for i in range(release + 1, first + 1):
        blend = _quintic(min((i - release) / 16, 1.0))
        states[i, joint] += (1 if side == 1 else -1) * separation * blend
        cmd[i] = _fk(ik, states[i])
    for a, b in ((first, pivot), (pivot, last)):
        # Interrupt the slow rise with a smooth handover to the centered stance.
        n = hold_ticks + FINAL_STILL_TICKS if a == first else b - a
        targets = _rise_targets(ik, states[a], feet, n, center=a == first)[:b - a]
        poses, joints = _whole_body(ik, states[a], targets, feet, offset)
        states[a + 1:b + 1], cmd[a + 1:b + 1] = joints, poses
    states[last:], cmd[last:] = states[last], cmd[last]
    ankle = cmd[release:, 4:]
    shift = np.linalg.norm(ankle[:, :, :3] - feet[:, :3], axis=2).max()
    dot = np.abs(np.sum(ankle[:, :, 3:] * feet[:, 3:], axis=-1))
    if shift > 0.003 or dot.min() < np.cos(np.deg2rad(1.0) / 2):
        raise ValueError("IK lost a stance foot")
    cert = verify_fk_packets(ik, cmd[None, release:], states[None, release:])
    if not cert["passed"]:
        raise ValueError("Terminal FK, joint limit or velocity check failed")
    return cmd, states, {**cert, "max_ankle_3d_m": float(shift)}
