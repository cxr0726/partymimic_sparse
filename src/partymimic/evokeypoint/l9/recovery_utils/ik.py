"""Local geometric gate and command FK audit for L-9 state-fork recovery.

The policy's XY queue and the physics world can be metres apart. The local
solve therefore takes place at the measured robot, never by overwriting the
policy's feet with observed world coordinates. A separate projection converts
a *complete* candidate queue to a MuJoCo witness before physical revalidation.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np

from ...ik import WholeBodyIK, rotation, verify_fk_packets
from .stream import LOOKAHEAD, Queue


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


def _fit_upper(ik, targets, active, guard):
    """Recover each nominal stance independently of the two-arm/waist solve.

    The SDK29 witness is legs (12), waist (3), left/right arms (7 each).
    A fixed root separates the Jacobian into two blocks. Independent damping,
    iteration stops and step clipping keep even an unreachable wrist from
    changing the nominal stance. The stance itself can move along the path.
    """
    m, d = ik.model, ik.data
    command = active is None
    active = 3 if command else active
    if active not in (2, 3):
        raise ValueError("Upper-body IK requires a wrist target")
    root = slice(ik.root_q, ik.root_q + 7)
    poses = np.empty_like(targets)
    witness = np.empty((len(targets), 36))
    gap = 0.05
    # The policy's virtual world has no physical table. Its self-collision
    # tests remain valid. Only the measured repair uses table guards.
    tables = {b for _, b, _ in ik.pairs if m.geom(b).name.startswith("table")}
    pairs = [(a, b) for a, b, _ in ik.pairs if b not in tables]
    if guard is not None:
        guard["guard_space"] = "self_only" if command else "measured"
    if not command:
        guards = {a for a, _, _ in ik.pairs}
        guards.update(
            i for i in range(m.ngeom) if m.geom(i).name.endswith("palm_collision")
        )
        pairs.extend((a, b) for a in guards for b in tables)

    blocks = []
    for joints, bodies, weights in (
        (slice(0, 12), [4, 5], [1.0, 0.25, 1.0, 0.25]),
        (slice(12, 29), [1, active, 5 - active], [0.0, 0.11, 3.0, 0.30, 0.8, 0.16]),
    ):
        qid = ik.qidx[joints]
        vid = ik.vidx[6:][joints]
        jac = np.empty((len(bodies), 2, 3, m.nv))
        damp = 4e-5 * np.eye(len(qid))
        blocks.append(
            (
                joints,
                qid,
                vid,
                bodies,
                ik.bodies[bodies],
                np.repeat(weights, 3),
                jac,
                damp,
            )
        )
    for t, target in enumerate(targets):
        d.qpos[root] = target[0]
        prev = d.qpos[ik.qidx]
        lower = np.maximum(ik.limits[:, 0], prev - ik.max_step)
        upper = np.minimum(ik.limits[:, 1], prev + ik.max_step)
        for joints, qid, vid, ids, bodies, weights, jac, damp in blocks:
            lo, hi = lower[joints], upper[joints]
            goal = rotation(target[ids, 3:])
            for _ in range(12 if t == 0 else 6):
                mj.mj_kinematics(m, d)
                pos = target[ids, :3] - d.xpos[bodies]
                rot = (goal * rotation(d.xquat[bodies]).inv()).as_rotvec()
                err = np.column_stack((pos, rot)).ravel() * weights
                if np.max(np.abs(err)) < 1e-8:
                    break
                mj.mj_comPos(m, d)
                for j, body in enumerate(bodies):
                    mj.mj_jacBody(m, d, jac[j, 0], jac[j, 1], body)
                a = jac.reshape(-1, m.nv)[:, vid] * weights[:, None]
                gram, rhs = a.T @ a + damp, a.T @ err
                dx = np.linalg.solve(gram, rhs)
                x = d.qpos[qid]
                # Give free joints a chance to cover a saturated wrist or elbow.
                blocked = (x + dx < lo) | (x + dx > hi)
                if blocked.any():
                    stuck = np.flatnonzero(blocked)
                    step = (np.clip(x + dx, lo, hi) - x)[stuck]
                    rhs -= gram[:, stuck] @ step
                    gram[:, stuck] = gram[stuck, :] = 0
                    gram[stuck, stuck] = 1
                    rhs[stuck] = step
                    dx = np.linalg.solve(gram, rhs)
                largest = np.max(np.abs(dx))
                if largest < 1e-8:
                    break
                d.qpos[qid] = np.clip(x + dx * min(1.0, 0.18 / largest), lo, hi)
        mj.mj_kinematics(m, d)
        poses[t, :, :3] = d.xpos[ik.bodies]
        poses[t, :, 3:] = d.xquat[ik.bodies]
        witness[t, :7], witness[t, 7:] = d.qpos[root], d.qpos[ik.qidx]
        for a, b in pairs:
            distance = mj.mj_geomDistance(m, d, a, b, 0.05, None)
            if distance < gap:
                gap = distance
                if guard is not None:
                    guard["guard_pair"] = [m.geom(a).name, m.geom(b).name]
                    guard["guard_frame"] = t + (LOOKAHEAD if command else 0)
    return poses, witness, gap


def _solve(
    scene,
    targets,
    start_qpos,
    active=None,
    *,
    upper_only=False,
    guard=None,
    wrist_rotation_weight=0.2,
):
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
    if upper_only:
        return _fit_upper(ik, targets, active, guard)
    weights = np.array(
        [[3.0, 0.5], [0.0, 0.23], [1.0, 0.2], [1.0, 0.2], [4.0, 0.35], [4.0, 0.35]]
    )
    if active is not None:
        weights[active] = (2.0, wrist_rotation_weight)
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


def _upper_audit(scene, target, projected, witness, gap, active, *, locked=0):
    """Check the actual FK solution, including the locked/new velocity seam."""
    ik = WholeBodyIK(scene.model)
    cert = verify_fk_packets(ik, projected[None], witness[None])
    dist = np.linalg.norm(projected[..., :3] - target[..., :3], axis=-1)
    angle = (
        (
            rotation(projected[..., 3:].reshape(-1, 4))
            * rotation(target[..., 3:].reshape(-1, 4)).inv()
        )
        .magnitude()
        .reshape(len(target), 6)
    )
    checks = {
        "max_wrist_error_m": (dist[:, active].max(), 0.010),
        "max_wrist_rotation_rad": (angle[:, active].max(), 0.10),
        "max_passive_wrist_error_m": (dist[:, 5 - active].max(), 0.030),
        "max_support_error_m": (dist[:, 4:].max(), 0.006),
        "max_support_rotation_rad": (angle[:, 4:].max(), 0.03),
        "max_root_error_m": (dist[:, 0].max(), 1e-6),
        "max_root_rotation_rad": (angle[:, 0].max(), 1e-5),
    }
    violations = [key for key, (value, cap) in checks.items() if value > cap]
    if gap < -0.001:
        violations.append("guard_collision")
    if not cert["passed"]:
        violations.append("fk_joint_or_speed")
    return {
        "upper_only": True,
        "ok": not violations,
        "violations": violations,
        **({"reason": violations[0]} if violations else {}),
        "locked": locked,
        "fk": cert,
        "min_guard_distance_m": float(gap),
        "max_torso_rotation_rad": float(angle[:, 1].max()),
        "max_passive_wrist_rotation_rad": float(angle[:, 5 - active].max()),
        **{key: float(value) for key, (value, _) in checks.items()},
    }


def project_upper_queue(
    scene, nominal, locked_q, ticks, *, start_qpos=None, elbow_out=False
):
    """Certify an apple repair in command coordinates, preserving the prefix.

    Only rows [LOOKAHEAD, ticks + LOOKAHEAD) are solved. Return the complete
    queue with handback hints intact, the committed witness and its audit.
    A failed audit is diagnostic only and must not be executed.
    """
    pose = _poses(nominal.pose, "nominal").copy()
    if (
        not isinstance(ticks, (int, np.integer))
        or not 0 < ticks <= len(pose) - LOOKAHEAD
    ):
        raise ValueError("Expected a positive tick count with full Sparse5 lookahead")
    if nominal.hands.shape != (len(pose), 2) or not np.all(
        (nominal.hands >= 0) & (nominal.hands <= 1)
    ):
        raise ValueError("Expected aligned hand commands in [0, 1]")
    locked_q = np.asarray(locked_q, dtype=float)
    if locked_q.shape != (LOOKAHEAD, 36) or not np.isfinite(locked_q).all():
        raise ValueError("Expected a finite 10-frame locked witness")
    seed = np.array(scene.data.qpos if start_qpos is None else start_qpos, dtype=float)
    if seed.shape != (scene.model.nq,) or not np.isfinite(seed).all():
        raise ValueError("Expected a finite full MuJoCo start_qpos")
    seed[scene.root_qadr : scene.root_qadr + 7] = locked_q[-1, :7]
    seed[scene.q_indices] = locked_q[-1, 7:]
    if elbow_out:
        # Select the elbow-out branch of the redundant arm. Only bias the
        # initial iterate, never change a locked row or the desired wrist.
        # The final speed certificate still starts at the true locked pose.
        joint = scene.model.joint("right_shoulder_yaw_joint")
        seed[joint.qposadr.item()] += 0.08
    stop = ticks + LOOKAHEAD
    guard = {}
    pose[LOOKAHEAD:stop], q, gap = _solve(
        scene, pose[LOOKAHEAD:stop], seed, upper_only=True, guard=guard
    )
    witness = np.concatenate((locked_q, q))
    audit = _upper_audit(
        scene, nominal.pose[:stop], pose[:stop], witness, gap, 3, locked=LOOKAHEAD
    )
    return Queue(pose, nominal.hands), witness, {**audit, **guard}


def project_repair(
    scene, nominal, measured, delta, side, *, start_qpos=None, upper_only=False
):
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
    guard = {}
    projected, witness, gap = _solve(
        scene, target, start_qpos, active, upper_only=upper_only, guard=guard
    )
    shift = projected[:, active, :3] - measured[:, active, :3]
    # A measured pose may be slightly over a joint stop. Avoid bringing
    # that fitting residual into the queue at zero-correction boundaries.
    fade = np.minimum(1.0, np.linalg.norm(delta, axis=-1) / 0.003)
    shift = delta + fade[:, None] * (shift - delta)
    result = nominal.copy()
    result[:, active, :3] += shift
    if upper_only:
        audit = _upper_audit(scene, target, projected, witness, gap, active)
        return result, {**audit, **guard}
    err = np.linalg.norm(shift - delta, axis=-1)
    feet = np.linalg.norm(projected[:, 4:, :3] - measured[:, 4:, :3], axis=-1)
    return result, {
        "ok": bool(err.max() <= 0.010 and feet.max() <= 0.006 and gap >= -0.001),
        "max_wrist_error_m": float(err.max()),
        "max_support_error_m": float(feet.max()),
        "min_guard_distance_m": float(gap),
    }
