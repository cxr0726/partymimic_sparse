"""Apple-stage outcomes and frozen Plan A recovery references."""

from dataclasses import dataclass, replace

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..scene import SIDES
from ..skill import _interpolate, _quintic
from ..walking import _angle_difference, _yaw
from .distill import project_wrist_offsets
from .placement import apple_grasp_planar_error, apple_grasp_span_geometry, apple_release_offsets


@dataclass(frozen=True)
class AppleFault:
    stage: str
    frame: int
    stable_frame: int | None = None


@dataclass(frozen=True)
class AppleReference:
    command: np.ndarray
    witness: np.ndarray
    target: np.ndarray
    stance: np.ndarray
    hand: np.ndarray
    release: int


def apple_stage_fault(rows, grasp, release, side, *, delivered=False):
    """Distinguish a missed lift, loss after a stable lift, and an in-hand delivery miss."""
    if delivered or not 0 < grasp < release < len(rows):
        return None
    span = rows[grasp:release]
    load = np.array([r[f"apple_{SIDES[side]}_N"] for r in span])
    apple = np.array([r["apple"][:3] for r in span])
    wrist = np.array([r["actual"][2 + side] for r in span])
    if not (np.isfinite(load).all() and np.isfinite(apple).all() and np.isfinite(wrist).all()):
        return None
    local = rotation(wrist[:, 3:]).inv().apply(apple - wrist[:, :3])
    elevated = apple[:, 2] - rows[grasp - 1]["apple"][2] >= 0.025
    supported = (load >= 0.35) & elevated
    stable = next(
        (
            i for i in range(4, len(span))
            if supported[i - 4:i + 1].all()
            and np.linalg.norm(local[i - 4:i + 1] - local[i], axis=1).max() <= 0.015
        ),
        None,
    )
    if stable is None:
        return AppleFault("grasp", release - 1)

    anchor = stable
    for i in range(stable + 1, len(span)):
        if load[i] >= 0.35:
            anchor = i
            continue
        if i - anchor < 5 or np.any(load[i - 4:i + 1] >= 0.15):
            continue
        slid = np.linalg.norm(local[i] - local[anchor]) >= 0.018
        fell = apple[anchor, 2] - apple[i, 2] >= 0.025
        if slid or fell:
            return AppleFault("carry", grasp + i, grasp + stable)
    if np.count_nonzero(load[-6:] >= 0.35) >= 4 and np.any(load[-2:] >= 0.35):
        return AppleFault("release", release, grasp + stable)
    return None


def apple_checkpoints(grasp, release, earliest, future):
    # The packet immediately before a checkpoint already sees future reference poses.
    pregrasp = max(0, max(earliest, grasp - 38) - future)
    return {pregrasp: None, **{frame: None for frame in range(grasp, release, 3)}}


def _grasp_offset(scene, ref, rows, grasp, earliest, side, ideal, variant):
    start = max(earliest, grasp - 38)
    ready = grasp - 8
    end = min(ref.release - 8, grasp + 52)
    hold = min(grasp + 22, end - 1)
    if start >= ready or hold <= grasp:
        return None
    body = side + 2
    measured = np.array([r["actual"][body, :3] for r in rows[grasp - 6:grasp + 1]])
    tracking = np.median(ideal[grasp - 6:grasp + 1, body, :3] - measured, axis=0)
    delta = 0.65 * tracking
    if variant:
        geometry = apple_grasp_span_geometry(scene, side)
        error = apple_grasp_planar_error(rows, grasp, side, geometry)
        if error is None:
            return None
        axes_error, axes = error
        delta[:2] = 0.8 * axes_error @ axes
        delta[2] = np.clip(delta[2], -0.012, 0.012)
    delta *= min(1.0, 0.045 / max(np.linalg.norm(delta), 1e-12))
    if np.linalg.norm(delta) < 0.003:
        return None
    yaw = _angle_difference(_yaw(ref.command[grasp - 1, 0]), _yaw(rows[grasp - 1]["actual"][0]))
    delta = Rotation.from_euler("z", yaw).apply(delta)
    t = np.arange(len(ref.command))
    weight = _quintic(np.clip((t - start) / (ready - start), 0, 1))
    weight *= 1 - _quintic(np.clip((t - hold) / (end - hold), 0, 1))
    offsets = np.zeros((len(t), 2, 3))
    offsets[:, side] = weight[:, None] * delta
    return offsets


def _retime_carry(scene, ref, begin, ratio):
    """Slow the held transfer with a smooth time map and regenerate FK from its witness."""
    release = ref.release
    duration = release - begin
    if duration < 10 or not ref.stance[begin:release + 1].all():
        return None
    extra = max(6, round(ratio * duration))
    t = np.arange(duration + extra)
    source = begin + t - extra * _quintic(t / len(t))
    left = np.floor(source).astype(int)
    frac = source - left

    def resample(x, interpolated):
        return np.concatenate((x[:begin], interpolated, x[release:]))

    q = ref.witness
    tail_q = np.c_[
        _interpolate(q[left, :7], q[left + 1, :7], frac[:, None]),
        q[left, 7:] + frac[:, None] * (q[left + 1, 7:] - q[left, 7:]),
    ]
    tail_cmd = np.empty((len(t), *ref.command.shape[1:]))
    data = mj.MjData(scene.model)
    for i, state in enumerate(tail_q):
        data.qpos[scene.root_qadr:scene.root_qadr + 7] = state[:7]
        data.qpos[scene.q_indices] = state[7:]
        mj.mj_kinematics(scene.model, data)
        tail_cmd[i] = np.c_[data.xpos[scene.body_ids], data.xquat[scene.body_ids]]
    return AppleReference(
        resample(ref.command, tail_cmd), resample(q, tail_q),
        resample(ref.target, _interpolate(ref.target[left], ref.target[left + 1], frac[:, None, None])),
        resample(ref.stance, ref.stance[left]),
        resample(ref.hand, ref.hand[left] + frac[:, None] * (ref.hand[left + 1] - ref.hand[left])),
        release + extra,
    )


def retry_apple_stage(scene, ref, rows, fault, *, checkpoint, grasp, earliest, side, future, variant, ideal):
    """Edit only a suffix whose first changed reference was outside the saved lookahead."""
    begin = checkpoint + future
    if fault.stage == "carry":
        trial = _retime_carry(scene, ref, begin, (0.45, 0.75)[variant])
        if trial is not None:
            # Preserve the closing command that supported the measured attachment.
            hand = trial.hand.copy()
            ramp = _quintic(np.clip(np.arange(trial.release - begin) / 8, 0, 1))
            goal = ref.hand[fault.stable_frame, side]
            hand[begin:trial.release, side] += ramp * np.maximum(0, goal - hand[begin:trial.release, side])
            trial = replace(trial, hand=hand)
        return trial
    if fault.stage == "grasp":
        offsets = _grasp_offset(scene, ref, rows, grasp, earliest, side, ideal, variant)
    else:
        release = ref.release
        if release - begin < 10:
            return None
        row = rows[release - 1]
        yaw = _angle_difference(_yaw(ref.command[release - 1, 0]), _yaw(row["actual"][0]))
        axis_map = Rotation.from_euler("z", yaw).as_matrix()
        if variant == 0:
            basket = row["basket"]
            orientation = rotation(basket[3:])
            local = orientation.inv().apply(row["apple"][:3] - basket[:3])
            robot = orientation.inv().apply(row["actual"][0, :3] - basket[:3])
            pocket = np.array([np.copysign(0.078, robot[0]), 0.0, max(0.095, local[2])])
            delta = orientation.apply(pocket - local)
            delta *= min(1.0, 0.095 / max(np.linalg.norm(delta), 1e-12))
            delta[2] = np.clip(delta[2], -0.010, 0.018)
            if np.linalg.norm(delta) < 0.004:
                return None
            t = np.arange(len(ref.command))
            rise = _quintic(np.clip((t - begin) / (release - begin - 5), 0, 1))
            fall = 1 - _quintic(np.clip((t - release - 6) / 16, 0, 1))
            offsets = np.zeros((len(t), 2, 3))
            offsets[:, side] = (rise * fall)[:, None] * (axis_map @ delta)
        else:
            repair = apple_release_offsets(rows, release, side)
            offsets = repair[0] @ axis_map.T if repair is not None else np.zeros((len(ref.command), 2, 3))
            ramp = _quintic(np.clip((np.arange(len(offsets)) - begin) / 8, 0, 1))
            offsets *= ramp[:, None, None]
            if ref.hand[release - 1, side] < 0.65:
                return None
    if fault.stage == "release" and variant == 1:
        command, witness = project_wrist_offsets(scene, ref.command, ref.witness, offsets)
        pause = 12

        def hold(x):
            return np.concatenate((x[:release], np.repeat(x[release - 1:release], pause, axis=0), x[release:]))

        return AppleReference(hold(command), hold(witness), hold(ref.target), hold(ref.stance), hold(ref.hand), release + pause)
    if offsets is None or not np.any(offsets):
        return None
    command, witness = project_wrist_offsets(scene, ref.command, ref.witness, offsets)
    return replace(ref, command=command, witness=witness)
