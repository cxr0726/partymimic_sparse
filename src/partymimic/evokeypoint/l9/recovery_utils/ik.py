"""Local geometric gate and command FK audit for L-9 state-fork recovery.

The policy's XY queue and the physics world can be metres apart. The local
solve therefore takes place at the measured robot, never by overwriting the
policy's feet with observed world coordinates. A separate projection converts
a *complete* candidate queue to a MuJoCo witness before physical revalidation.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np

from ...ik import WholeBodyIK, rotation


def _poses(a, name):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 3 or a.shape[1:] != (6, 7) or len(a) == 0:
        raise ValueError(f"{name} must have shape (T,6,7), T > 0")
    if (
        not np.isfinite(a).all()
        or np.max(abs(np.linalg.norm(a[..., 3:], axis=-1) - 1)) > 1e-5
    ):
        raise ValueError(f"Invalid {name} poses or non-unit wxyz quaternions")
    return a


def replay_fk_certificate(scene, qpos, measured):
    """Recompute FK independently, for either full qpos or a root + SDK29 witness.

    A match between measured states and measured keypoints is only a replay
    consistency check. Command certification requires the command witness and
    the exact emitted reference, including the torso position.
    """
    poses = np.asarray(measured, dtype=float)
    q = np.asarray(qpos, dtype=float)
    model = scene.model
    if (
        q.ndim != 2
        or not len(q)
        or q.shape[1] not in (36, model.nq)
        or poses.shape != (len(q), 6, 7)
    ):
        raise ValueError(
            "Expected aligned [T,nq] or [T,36] configurations and [T,6,7] poses"
        )
    if not np.isfinite(q).all() or not np.isfinite(poses).all():
        return {"ok": False, "reason": "nonfinite"}
    if q.shape[1] == model.nq:
        q = q[:, np.r_[scene.root_qadr : scene.root_qadr + 7, scene.q_indices]]
    for quat in (q[:, 3:7], poses[..., 3:]):
        if np.max(np.abs(np.linalg.norm(quat, axis=-1) - 1)) > 1e-6:
            return {"ok": False, "reason": "nonunit_quaternion"}
    data = mj.MjData(model)
    fk = np.empty_like(poses)
    for row, target in zip(q, fk, strict=True):
        data.qpos[scene.root_qadr : scene.root_qadr + 7] = row[:7]
        data.qpos[scene.q_indices] = row[7:]
        mj.mj_kinematics(model, data)
        target[:, :3] = data.xpos[scene.body_ids]
        target[:, 3:] = data.xquat[scene.body_ids]
    pos = np.linalg.norm(fk[..., :3] - poses[..., :3], axis=-1).max()
    # The chord norm is stable for float32 witnesses and for q == -q_meas.
    a, b = fk[..., 3:], poses[..., 3:]
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    chord = np.minimum(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
    angle = 4 * np.arcsin(chord.max() / 2)
    return {
        "ok": bool(pos < 1e-6 and angle < 1e-5),
        "max_pos_err_m": float(pos),
        "max_rot_err_rad": float(angle),
        "frames": len(q),
    }


def _solve(scene, targets, start_qpos, active=None):
    """Warm-started bounded differential IK with one witness per 50 Hz frame.

    A nonzero root weight keeps the commanded navigation path. The torso
    position is unobserved by Sparse5 and must come from FK, not from the
    decoder's placeholder pelvis position. Root and stance-foot weights are
    stronger than the waist attitude cost, so arms/waist move first.
    """
    ik = WholeBodyIK(scene.model)
    # Stay on the flexed branches at full extension. Otherwise a small
    # pose residual can invert a knee in swing or flip an elbow at release.
    # In G1's SDK convention a straight elbow is near +pi/2.
    if active is None:

        def indices(joint):
            return [
                scene.robot.joint_names.index(f"{side}_{joint}_joint")
                for side in ("left", "right")
            ]

        knees, elbows = indices("knee"), indices("elbow")
        ik.limits[elbows, 1] = np.minimum(ik.limits[elbows, 1], 1.4)
        ik.limits[knees, 0] = np.maximum(ik.limits[knees, 0], 0.015)
    m, d = ik.model, ik.data
    seed = np.asarray(
        scene.data.qpos if start_qpos is None else start_qpos, dtype=float
    )
    if seed.shape != (m.nq,) or not np.isfinite(seed).all():
        raise ValueError("Expected a finite full MuJoCo start_qpos")
    d.qpos[:] = seed
    root = slice(ik.root_q, ik.root_q + 7)
    d.qpos[ik.qidx] = np.clip(seed[ik.qidx], *ik.limits.T)
    weights = np.array(
        [[3.0, 0.5], [0.0, 0.23], [1.0, 0.2], [1.0, 0.2], [4.0, 0.35], [4.0, 0.35]]
    )
    if active is not None:
        weights[active, 0] = 2.0
        weights[1, 1] = 0.11
    damping = (5e-4 if active is None else 4e-5) * ik.identity
    weights = np.repeat(weights.flatten(), 3)
    jac = np.empty((6, 2, 3, m.nv))
    err = np.empty((6, 2, 3))
    vel = np.zeros(m.nv)
    q = np.empty((len(targets), 36))
    result = np.empty_like(targets)
    min_gap = 0.05
    for t, target in enumerate(targets):
        # First fit at the requested gauge, even when the physics state
        # resides at a completely different world XY.
        d.qpos[root] = target[0]
        previous = d.qpos[ik.qidx]
        lo = np.maximum(ik.limits[:, 0], previous - ik.max_step)
        hi = np.minimum(ik.limits[:, 1], previous + ik.max_step)
        goal_rotation = rotation(target[:, 3:])
        for _ in range(12 if t == 0 else 5):
            mj.mj_kinematics(m, d)
            err[:, 0] = target[:, :3] - d.xpos[ik.bodies]
            err[:, 1] = (goal_rotation * rotation(d.xquat[ik.bodies]).inv()).as_rotvec()
            residual = weights * err.ravel()
            if np.max(abs(residual)) < 1e-7:
                break
            mj.mj_comPos(m, d)
            for i, body in enumerate(ik.bodies):
                mj.mj_jacBody(m, d, jac[i, 0], jac[i, 1], body)
            a = jac.reshape(36, m.nv)[:, ik.vidx] * weights[:, None]
            gram = a.T @ a + damping
            rhs = a.T @ residual
            update = np.linalg.solve(gram, rhs)
            joints = d.qpos[ik.qidx]
            # Reallocate residual from saturated joints to the other chains.
            blocked = (joints + update[6:] < lo) | (joints + update[6:] > hi)
            if blocked.any():
                saturated = np.flatnonzero(blocked) + 6
                limit = np.clip(joints + update[6:], lo, hi) - joints
                rhs -= gram[:, saturated] @ limit[blocked]
                gram[:, saturated] = 0
                gram[saturated, :] = 0
                gram[saturated, saturated] = 1
                rhs[saturated] = limit[blocked]
                update = np.linalg.solve(gram, rhs)
            vel[ik.vidx] = update * min(1.0, 0.18 / max(abs(update).max(), 1e-9))
            mj.mj_integratePos(m, d.qpos, vel, 1.0)
            d.qpos[ik.qidx] = np.clip(d.qpos[ik.qidx], lo, hi)
            if np.max(abs(update)) < 1e-6:
                break
        mj.mj_kinematics(m, d)
        result[t, :, :3] = d.xpos[ik.bodies]
        result[t, :, 3:] = d.xquat[ik.bodies]
        q[t, :7], q[t, 7:] = d.qpos[root], d.qpos[ik.qidx]
        if active is not None:
            for a, b, _ in ik.pairs:
                min_gap = min(min_gap, mj.mj_geomDistance(m, d, a, b, min_gap, None))
    return result, q, min_gap


def project_reference(scene, nominal, *, start_qpos=None):
    """Produce a frozen FK-consistent queue. Always replay this exact output."""
    nominal = _poses(nominal, "nominal")
    projected, witness, _ = _solve(scene, nominal, start_qpos)
    cert = replay_fk_certificate(scene, witness, projected)
    error = np.linalg.norm(projected[..., :3] - nominal[..., :3], axis=-1)
    cert["max_projection_m"] = float(error[:, [0, 2, 3, 4, 5]].max())
    cert["max_wrist_error_m"] = float(error[:, 2:4].max())
    return projected, witness, cert


def project_repair(scene, nominal, measured, delta, side, *, start_qpos=None):
    """Project an active-wrist translation in the observed motion's frame.

    The input delta already contains the takeover and handback envelopes.
    Preserve the original queue everywhere else, including moving supports.
    """
    nominal = _poses(nominal, "nominal")
    measured = _poses(measured, "measured")
    delta = np.asarray(delta, dtype=float)
    if (
        nominal.shape != measured.shape
        or delta.shape != (len(nominal), 3)
        or not np.isfinite(delta).all()
    ):
        raise ValueError(
            "Expected matching poses and [T,3] finite world-frame adjustments"
        )
    if side not in ("left", "right"):
        raise ValueError("Expected left or right")
    active = 2 if side == "left" else 3
    target = measured.copy()
    target[:, active, :3] += delta
    projected, _, gap = _solve(scene, target, start_qpos, active)
    shift = projected[:, active, :3] - measured[:, active, :3]
    # A measured pose may be slightly over a joint stop. Avoid bringing
    # that fitting residual into the queue at zero-correction boundaries.
    fade = np.minimum(1.0, np.linalg.norm(delta, axis=-1) / 0.003)
    shift = delta + fade[:, None] * (shift - delta)
    result = nominal.copy()
    result[:, active, :3] += shift
    err = np.linalg.norm(shift - delta, axis=-1)
    feet = np.linalg.norm(projected[:, 4:, :3] - measured[:, 4:, :3], axis=-1)
    return result, {
        "ok": bool(err.max() <= 0.010 and feet.max() <= 0.006 and gap >= -0.001),
        "max_wrist_error_m": float(err.max()),
        "max_support_error_m": float(feet.max()),
        "min_guard_distance_m": float(gap),
    }
