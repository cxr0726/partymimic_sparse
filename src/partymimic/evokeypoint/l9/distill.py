"""Fit one FK-consistent wrist reference to overlapping online predictions."""

from itertools import pairwise

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ..skill import _quintic


def fit_teacher_wrist_offsets(cmd, teacher_windows, teacher_indices, wrist_stage):
    """Extract a regularized residual relative to the already corrected current frames.

    The stage array uses a positive ID for each active L/R phase and zero for
    inactive frames. A preview is eligible only within the same active phase
    and only when the teacher used its true future timeline index.
    """
    cmd = np.asarray(cmd, dtype=float)
    teacher = np.asarray(teacher_windows, dtype=float)
    indices = np.asarray(teacher_indices)
    stages = np.asarray(wrist_stage)
    length = len(cmd)
    if (
        cmd.shape != (length, 6, 7)
        or teacher.shape != (length, 11, 6, 7)
        or indices.shape != (length, 11)
        or stages.shape != (length, 2)
        or not np.isfinite(cmd).all()
        or not np.isfinite(teacher).all()
        or not np.issubdtype(stages.dtype, np.integer)
        or np.any(stages < 0)
    ):
        raise ValueError("Invalid reference, teacher packets or active wrist phases")
    residual = np.zeros((length, 2, 3))
    # This prior keeps the current command as one observation with trusted weight.
    # It already contains the online correction applied at that control tick.
    weight = np.full((length, 2), 2.0)
    nominal = cmd[:, 2:4, :3] - cmd[:, :1, :3]
    for lookahead in range(1, 11):
        if lookahead >= length:
            break
        sources = np.arange(length - lookahead)
        targets = sources + lookahead
        same_phase = (stages[sources] == stages[targets]) & (stages[targets] != 0)
        valid = same_phase & (indices[sources, lookahead, None] == targets[:, None])
        # Subtract within each time slice, eliminating the teacher's XY
        # navigation carrot and the student's integrated XY at that frame.
        sample = teacher[sources, lookahead]
        delta = sample[:, 2:4, :3] - sample[:, :1, :3] - nominal[targets]
        norm = np.linalg.norm(delta, axis=-1, keepdims=True)
        delta *= np.minimum(1, 0.035 / np.maximum(norm, 1e-12))
        w = valid / (1.0 + 0.25 * lookahead)
        residual[targets] += w[..., None] * delta
        weight[targets] += w

    offsets = np.zeros_like(residual)
    residual /= weight[..., None]
    for side in (0, 1):
        phase = stages[:, side]
        boundaries = np.r_[0, 1 + np.flatnonzero(np.diff(phase)), length]
        for begin, end in pairwise(boundaries):
            if phase[begin] == 0 or end - begin < 3:
                continue
            ticks = np.arange(end - begin)
            taper = _quintic(np.minimum(1, np.minimum(ticks, ticks[::-1]) / 6))
            smooth = gaussian_filter1d(
                residual[begin:end, side], sigma=2.0, axis=0, mode="nearest"
            )
            offsets[begin:end, side] = 0.70 * taper[:, None] * smooth
    return offsets


def _arm_dofs(scene, side):
    names = scene.robot.joint_names
    idx = np.array(
        [
            i
            for i, name in enumerate(names)
            if name.startswith((f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"))
        ],
        dtype=int,
    )
    if not len(idx):
        raise ValueError(f"No {side} arm joints in FK model")
    model = scene.model
    joints = [model.joint(names[i]).id for i in idx]
    return (
        idx,
        model.jnt_qposadr[joints],
        model.jnt_dofadr[joints],
        model.jnt_range[joints],
    )


def project_wrist_offsets(scene, cmd, witness, offsets, *, rotvec_offsets=None):
    """Apply wrist offsets through arm-only FK with bounded joint updates.

    Optional rotation vectors are in the reference world frame. Without them
    the original translation-only solver retains the input attitude. Root,
    waist, legs and inactive frames stay at the input witness.
    """
    result = np.asarray(cmd, dtype=float).copy()
    q = np.asarray(witness, dtype=float).copy()
    offsets = np.asarray(offsets, dtype=float)
    if (
        result.shape != (len(q), 6, 7)
        or q.shape != (len(result), 7 + len(scene.q_indices))
        or offsets.shape != (len(result), 2, 3)
        or not np.isfinite(result).all()
        or not np.isfinite(q).all()
        or not np.isfinite(offsets).all()
    ):
        raise ValueError("Invalid pose, FK witness or wrist correction arrays")
    active = np.linalg.norm(offsets, axis=-1) > 1e-9
    pose_ik = rotvec_offsets is not None
    if pose_ik:
        rotvec_offsets = np.asarray(rotvec_offsets, dtype=float)
        if rotvec_offsets.shape != offsets.shape or not np.isfinite(rotvec_offsets).all():
            raise ValueError("Invalid wrist rotation vectors")
        active |= np.linalg.norm(rotvec_offsets, axis=-1) > 1e-9
    trust = 0.58 if pose_ik else 0.18
    rot_weight = 0.22 if pose_ik else 0.24
    damping_weight = 0.003 if pose_ik else 0.0025
    model = scene.model
    data = mj.MjData(model)
    qroot = slice(scene.root_qadr, scene.root_qadr + 7)
    arms = [_arm_dofs(scene, side) for side in ("left", "right")]
    jac_pos = np.zeros((3, model.nv))
    jac_rot = jac_pos.copy()
    for f in np.flatnonzero(active.any(axis=1)):
        data.qpos[qroot] = q[f, :7]
        data.qpos[scene.q_indices] = q[f, 7:]
        for side in np.flatnonzero(active[f]):
            idx, qidx, dofs, limits = arms[side]
            body = 2 + side
            body_id = scene.body_ids[body]
            goal_p = result[f, body, :3] + offsets[f, side]
            goal_r = Rotation.from_quat(result[f, body, 3:], scalar_first=True)
            if pose_ik:
                goal_r = Rotation.from_rotvec(rotvec_offsets[f, side]) * goal_r
            center = q[f, 7 + idx]
            lower = np.maximum(limits[:, 0], center - trust)
            upper = np.minimum(limits[:, 1], center + trust)
            damping = damping_weight * np.eye(len(idx))
            for _ in range(14 if pose_ik else 6):
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                error_p = goal_p - data.xpos[body_id]
                current_r = Rotation.from_quat(data.xquat[body_id], scalar_first=True)
                error_r = (goal_r * current_r.inv()).as_rotvec()
                if not pose_ik and np.linalg.norm(error_p) < 0.0003 and np.linalg.norm(error_r) < 0.001:
                    break
                mj.mj_jacBody(model, data, jac_pos, jac_rot, body_id)
                jac = np.r_[jac_pos[:, dofs], rot_weight * jac_rot[:, dofs]]
                error = np.r_[error_p, rot_weight * error_r]
                rhs = jac.T @ error
                if pose_ik:
                    # Keep the elbow on the demonstrated branch during the wrist tilt.
                    rhs += (0.2 * damping_weight) * (center - data.qpos[qidx])
                delta = np.linalg.solve(jac.T @ jac + damping, rhs)
                if pose_ik:
                    delta = np.clip(delta, -0.16, 0.16)
                update = np.clip(data.qpos[qidx] + delta, lower, upper)
                if pose_ik and np.linalg.norm(update - data.qpos[qidx]) < 1e-5:
                    break
                data.qpos[qidx] = update
            q[f, 7 + idx] = data.qpos[qidx]
        mj.mj_kinematics(model, data)
        result[f] = np.c_[data.xpos[scene.body_ids], data.xquat[scene.body_ids]]
    return result, q


def distill_wrist_reference(
    scene, cmd_int, witness_int, teacher_windows, teacher_indices, wrist_stage
):
    """Fit a single sequence then project each fitted wrist offset to physical FK."""
    offsets = fit_teacher_wrist_offsets(
        cmd_int, teacher_windows, teacher_indices, wrist_stage
    )
    poses, witness = project_wrist_offsets(scene, cmd_int, witness_int, offsets)
    return (
        poses,
        witness,
        {
            "requested_peak_wrist_shift_m": float(
                np.linalg.norm(offsets, axis=-1).max(initial=0)
            ),
            "projected_peak_wrist_shift_m": float(
                np.linalg.norm(poses[:, 2:4, :3] - cmd_int[:, 2:4, :3], axis=-1).max(
                    initial=0
                )
            ),
            "active_frames": int(np.any(offsets != 0, axis=(1, 2)).sum()),
        },
    )
