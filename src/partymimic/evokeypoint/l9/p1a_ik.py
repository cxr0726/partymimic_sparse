"""Smooth, FK-consistent retargeting of a tabletop grasp and a separate drop."""

from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..skill import _quintic
from .distill import _arm_dofs, project_wrist_offsets

MAX_WRIST_ERROR = 0.010
MAX_WAIST = np.deg2rad(3.0)
MAX_ARM = 0.18


def phase_weights(length, grasp, release):
    """Anchor the first pose, move with the fruit, cross to the basket, withdraw."""
    reach, lift = grasp - 32, grasp + 18
    place, leave = release - 20, release + 12
    end = min(release + 46, length - 1)
    if not 0 < reach < grasp < lift < place < release < leave < end:
        raise ValueError("No room for smooth grasp, carry and withdrawal")
    t = np.arange(length)

    def ramp(a, b):
        return _quintic(np.clip((t - a) / (b - a), 0, 1))

    transfer = ramp(lift, place)
    return np.column_stack((ramp(0, reach) - transfer, transfer - ramp(leave, end)))


def _load(scene, data, q):
    data.qpos[scene.root_qadr : scene.root_qadr + 7] = q[:7]
    data.qpos[scene.q_indices] = q[7:]
    mj.mj_kinematics(scene.model, data)


def _waist_at_event(scene, data, base, ids, limits, goal, body):
    """Fit two waist and seven arm joints, lightly preferring the parent pose."""
    _load(scene, data, base)
    q0 = base[7 + ids]
    trust = np.r_[np.full(2, MAX_WAIST), np.full(7, MAX_ARM)]
    low = np.maximum(-trust, limits[:, 0] - q0)
    high = np.minimum(trust, limits[:, 1] - q0)
    target = Rotation.from_quat(goal[3:], scalar_first=True)
    # Regularization keeps a solvable but poorly conditioned arm on the
    # demonstrated branch. Penalize the shared torso more than the elbow.
    reg = np.r_[0.035, 0.035, np.full(7, 0.008)]

    def residual(delta):
        data.qpos[scene.q_indices[ids]] = q0 + delta
        mj.mj_kinematics(scene.model, data)
        current = Rotation.from_quat(data.xquat[body], scalar_first=True)
        return np.r_[
            goal[:3] - data.xpos[body],
            0.24 * (target * current.inv()).as_rotvec(),
            reg * delta,
        ]

    fit = least_squares(
        residual,
        np.clip(np.zeros(9), low, high),
        bounds=(low, high),
        max_nfev=60,
        gtol=1e-10,
    )
    return fit.x[:2]


def retarget_operation(scene, cmd, witness, grasp, release, side, shifts):
    """Return a single suffix timeline. Shifts are in the reference world frame."""
    shifts = np.asarray(shifts, dtype=float)
    if shifts.shape != (2, 3) or not np.isfinite(shifts).all():
        raise ValueError("Expected finite grasp and delivery offsets")
    weights = phase_weights(len(cmd), grasp, release)
    events = np.array([grasp, release])
    active = 2 + side
    passive = 3 - side
    goals = cmd[events, active].copy()
    goals[:, :3] += shifts
    offsets = np.zeros((len(cmd), 2, 3))
    offsets[:, side] = weights @ shifts
    # Fast path for the common case. Test only the two contact frames first.
    local, _ = project_wrist_offsets(
        scene, cmd[events], witness[events], offsets[events]
    )
    error = np.linalg.norm(local[:, active, :3] - goals[:, :3], axis=1)
    model = scene.model
    data = mj.MjData(model)
    names = scene.robot.joint_names
    waist = np.array(
        [names.index(key) for key in ("waist_yaw_joint", "waist_pitch_joint")]
    )
    arm = _arm_dofs(scene, ("left", "right")[side])[0]
    ids = np.r_[waist, arm]
    limits = model.jnt_range[model.dof_jntid[scene.v_indices]]
    delta = np.zeros((2, 2))
    for j in np.flatnonzero(error > MAX_WRIST_ERROR):
        delta[j] = _waist_at_event(
            scene,
            data,
            witness[events[j]],
            ids,
            limits[ids],
            goals[j],
            scene.body_ids[active],
        )

    seed = witness.copy()
    waist_profile = weights @ delta
    frames = np.flatnonzero((weights > 0).any(axis=1))
    if np.any(delta):
        seed[:, 7 + waist] = np.clip(
            witness[:, 7 + waist] + waist_profile, *limits[waist].T
        )
        # Allow the passive hand to follow half of its natural FK displacement
        # and solve out the other half, instead of pulling it rigidly with the torso.
        for f in frames:
            _load(scene, data, seed[f])
            offsets[f, 1 - side] = 0.5 * (
                data.xpos[scene.body_ids[passive]] - cmd[f, passive, :3]
            )

    _, projected = project_wrist_offsets(scene, cmd, seed, offsets)
    # Smooth the correction only. Preserve the parent's timing, exact first
    # pose, root, leg configuration, waist roll, and the entire terminal hold.
    joints = ids
    if np.any(delta):
        joints = np.r_[ids, _arm_dofs(scene, ("right", "left")[side])[0]]
    cols = 7 + joints
    correction = projected[:, cols] - witness[:, cols]
    correction = gaussian_filter1d(correction, 1.5, axis=0, mode="constant")
    result = witness.copy()
    pos = np.ix_(frames, cols)
    result[pos] = np.clip(witness[pos] + correction[frames], *limits[joints].T)
    poses = cmd.copy()
    for f in frames:
        _load(scene, data, result[f])
        bodies = scene.body_ids[1:4]
        poses[f, 1:4] = np.c_[data.xpos[bodies], data.xquat[bodies]]
    final = np.linalg.norm(poses[events, active, :3] - goals[:, :3], axis=1)
    diagnostics = {
        "arm_only_error_m": error.tolist(),
        "waist_yaw_pitch_deg": np.rad2deg(delta).tolist(),
        "grasp_error_m": float(final[0]),
        "release_error_m": float(final[1]),
        "max_correction_step_rad": float(
            np.max(np.abs(np.diff(result - witness, axis=0)))
        ),
    }
    return poses, result, diagnostics
