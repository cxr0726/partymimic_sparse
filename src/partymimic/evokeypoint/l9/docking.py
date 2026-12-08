"""Offline re-planning from the measured end of a loaded L-9 approach."""

from dataclasses import dataclass

import numpy as np

from ..ik import rotation
from ..skill import _quintic
from ..walking import _angle_difference, _walk_leg, _yaw


@dataclass
class DockingCandidate:
    cmd: np.ndarray
    witness: np.ndarray
    target: np.ndarray
    stance: np.ndarray
    hand: np.ndarray
    frames: dict
    audit: dict
    diagnostics: dict


def measured_docking_steps(measured, goal, table, table_size):
    """Plan a short stance correction from a previous replay's planted pose."""
    displacement = np.asarray(goal[:2]) - measured[0, :2]
    correction = _bounded(displacement, 0.16)
    forward = rotation(table[3:]).as_matrix()[:2, 0]
    # Avoid issuing a new close-in stance if the planned ankles already
    # approach the table edge. Final physical clearance is audited separately.
    ankle_front = np.max((measured[4:, :2] - table[:2]) @ forward)
    limit = max(0.0, -table_size[0] / 2 - 0.095 - ankle_front)
    correction -= max(0.0, correction @ forward - limit) * forward
    if np.linalg.norm(correction) < 0.025:
        return None
    return _walk_leg(
        measured,
        correction,
        _angle_difference(goal[2], _yaw(measured[0])),
        stance_width=0.24,
        loaded=True,
    )


def _bounded(value, maximum):
    return value * min(1.0, maximum / max(np.linalg.norm(value), 1e-9))


def _bake(target, body, first, event, last, delta):
    first = min(first, event - 1)
    last = min(last, len(target) - 1)
    t = np.arange(first, min(len(target), max(event + 1, last + 1)))
    rise = np.clip((t - first) / (event - first), 0, 1)
    fall = np.clip((last - t) / max(1, last - event), 0, 1)
    weight = np.where(t <= event, _quintic(rise), _quintic(fall))
    target[t, body, :3] += weight[:, None] * _bounded(delta, 0.085)


def _wrist_refinement(rows, checks, ideal, start, frames, basket_body, apple_body):
    basket_release = frames["basket_release_frame"]
    apple_grasp = frames["apple_grasp_frame"]
    apple_release = frames["apple_release_frame"]
    if not checks["basket_on_table"]:
        error = (
            ideal[basket_release - start, basket_body, :3]
            - rows[basket_release]["actual"][basket_body, :3]
        )
        return 0, _bounded(0.55 * error, 0.045)
    if not checks["apple_lifted"]:
        pre_contact = slice(apple_grasp - 5, apple_grasp + 1)
        commanded = ideal[
            apple_grasp - 5 - start : apple_grasp + 1 - start, apple_body, :3
        ]
        measured = np.stack(
            [row["actual"][apple_body, :3] for row in rows[pre_contact]]
        )
        error = np.median(commanded - measured, axis=0)
        return 1, _bounded(0.64 * error, 0.05)
    if not checks["apple_in_basket"]:
        row = rows[apple_release - 4]
        basket = row["basket"]
        orientation = rotation(basket[3:]).as_matrix()
        facing = orientation[:, 0] @ (row["actual"][0, :3] - basket[:3])
        pocket = basket[:3] + np.copysign(0.085, facing) * orientation[:, 0]
        error = pocket - row["apple"][:3]
        error[2] = 0.0
        return 2, _bounded(0.60 * error, 0.04)
    return None


def try_measured_docking(
    *,
    ik,
    qpos0,
    cmd,
    witness,
    target,
    stance,
    hand,
    frames,
    arrived_pose,
    arrived_qpos,
    dock_goal,
    table,
    table_size,
    basket_body,
    apple_body,
    join_to_place,
    blend_seam,
    audit_candidate,
):
    """Insert a short loaded re-approach, solve the tail, and audit from reset.

    The solve uses the previous replay's actual stance in the physical scene.
    A single constant XY translation registers the new FK tail to the old
    command prefix. A fixed translation leaves the tracker input differences
    unchanged within the tail. The first seam is blended in joint space and
    audited with the rest of the frozen reference on every attempt.
    """
    start = frames["carry_arrival_frame"]
    if start == 0:
        return None
    footplan = measured_docking_steps(arrived_pose, dock_goal, table, table_size)
    if footplan is None:
        return None
    walk, walk_support = footplan
    motion_xy = walk[-1, 0, :2] - walk[0, 0, :2]
    remaining = target[start + 1 :].copy()
    remaining[:, :2, :2] += motion_xy
    ideal, tail_stance, arrival_local, manip_local = join_to_place(
        walk, walk_support, remaining, stance[start + 1 :]
    )
    new_frames = {name: time + manip_local - 1 for name, time in frames.items()}
    new_frames["carry_arrival_frame"] = start + arrival_local
    new_hand = np.concatenate(
        (
            hand[:start],
            np.repeat(hand[start : start + 1], manip_local, axis=0),
            hand[start + 1 :],
        )
    )
    new_stance = np.concatenate((stance[:start], tail_stance))
    b_rel = new_frames["basket_release_frame"] - start
    a_grasp = new_frames["apple_grasp_frame"] - start
    a_rel = new_frames["apple_release_frame"] - start
    settle = new_frames["basket_settle_frame"] - start
    baked = np.zeros((3, 3))
    for attempt in range(5):
        tail_target = ideal.copy()
        _bake(tail_target, basket_body, arrival_local, b_rel, b_rel + 16, baked[0])
        _bake(tail_target, apple_body, settle, a_grasp, a_rel - 10, baked[1])
        _bake(tail_target, apple_body, a_grasp + 12, a_rel, len(ideal) - 1, baked[2])
        tail_fk, tail_witness = ik.solve(tail_target, tail_stance, arrived_qpos)
        splice_xy = witness[start - 1, :2] - tail_witness[0, :2]
        tail_target[:, :, :2] += splice_xy
        tail_witness[:, :2] += splice_xy
        tail_fk[:, :, :2] += splice_xy
        tail_fk, tail_witness = blend_seam(
            ik, witness[start - 1], tail_witness, tail_fk, qpos0, n_blend=16
        )
        new_cmd = np.concatenate((cmd[:start], tail_fk))
        new_witness = np.concatenate((witness[:start], tail_witness))
        audit = audit_candidate(new_cmd, new_witness, new_hand, new_frames)
        task = audit["task"]
        if (
            task["passed"]
            and audit["fk_passed"]
            and audit["interfoot_peak_N"] <= 1.0
            and task["peak_robot_table_N"] <= 1.0
        ):
            rows = audit["rows"]
            measured = (
                rows[new_frames["carry_arrival_frame"]]["actual"][0, :2]
                - rows[start]["actual"][0, :2]
            )
            return DockingCandidate(
                new_cmd,
                new_witness,
                np.concatenate((target[:start], tail_target)),
                new_stance,
                new_hand,
                new_frames,
                audit,
                {
                    "start_frame": start,
                    "frames_added": manip_local - 1,
                    "physical_step_delta_xy_m": motion_xy.tolist(),
                    "actual_step_delta_xy_m": measured.tolist(),
                    "command_seam_translation_xy_m": splice_xy.tolist(),
                    "baked_wrist_delta_xyz_m": baked.tolist(),
                    "attempt": attempt,
                },
            )
        if not audit["arrival"]["passed"]:
            break
        refinement = _wrist_refinement(
            audit["rows"],
            task["checks"],
            ideal,
            start,
            new_frames,
            basket_body,
            apple_body,
        )
        if refinement is None:
            break
        idx, delta = refinement
        updated = _bounded(baked[idx] + delta, 0.085)
        if np.linalg.norm(updated - baked[idx]) < 0.001:
            break
        baked[idx] = updated
    return None
