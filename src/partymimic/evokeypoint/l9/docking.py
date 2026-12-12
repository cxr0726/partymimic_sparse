"""Offline re-planning from the measured end of a loaded L-9 approach."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..skill import _interpolate, _quintic, compose, inverse
from ..walking import _angle_difference, _walk_leg, _yaw, arrival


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


def measured_docking_steps(
    measured,
    goal,
    table,
    table_size,
    *,
    gain=1.0,
    max_shift=0.16,
    clearance=0.095,
):
    """Plan a short stance correction from a previous replay's planted pose."""
    displacement = np.asarray(goal[:2]) - measured[0, :2]
    correction = _bounded(gain * displacement, max_shift)
    forward = rotation(table[3:]).as_matrix()[:2, 0]
    # Avoid issuing a new close-in stance if the planned ankles already
    # approach the table edge. Final physical clearance is audited separately.
    ankle_front = np.max((measured[4:, :2] - table[:2]) @ forward)
    limit = max(0.0, -table_size[0] / 2 - clearance - ankle_front)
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


def _wrist_refinement(
    rows, checks, ideal, start, frames, basket_body, apple_body, table=None,
    *, apple_stage_rollback=False,
):
    basket_release = frames["basket_release_frame"]
    apple_grasp = frames["apple_grasp_frame"]
    apple_release = frames["apple_release_frame"]
    if not checks["basket_on_table"]:
        error = (
            ideal[basket_release - start, basket_body, :3]
            - rows[basket_release]["actual"][basket_body, :3]
        )
        return 0, _bounded(0.55 * error, 0.045)
    if not checks.get("basket_apple_clearance", True) and table is not None:
        y_axis = rotation(table[3:]).as_matrix()[:, 1]
        return 0, np.array([y_axis[0], y_axis[1], 0.0]) * 0.035
    needs_grasp = not checks["apple_lifted"]
    needs_release = not checks["apple_in_basket"]
    if apple_stage_rollback and (needs_grasp or needs_release):
        from .apple_recovery import apple_stage_fault

        fault = apple_stage_fault(rows, apple_grasp, apple_release, apple_body - 2)
        needs_grasp = fault is not None and fault.stage in ("grasp", "carry")
        needs_release = fault is not None and fault.stage == "release"
    if needs_grasp:
        pre_contact = slice(apple_grasp - 5, apple_grasp + 1)
        commanded = ideal[
            apple_grasp - 5 - start : apple_grasp + 1 - start, apple_body, :3
        ]
        measured = np.stack(
            [row["actual"][apple_body, :3] for row in rows[pre_contact]]
        )
        error = np.median(commanded - measured, axis=0)
        return 1, _bounded(0.64 * error, 0.05)
    if needs_release:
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
    gain=1.0,
    max_shift=0.16,
    clearance=0.095,
    apple_stage_rollback=False,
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
    footplan = measured_docking_steps(
        arrived_pose, dock_goal, table, table_size,
        gain=gain, max_shift=max_shift, clearance=clearance,
    )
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
        tail_witness[:, :2] += splice_xy
        tail_fk[:, :, :2] += splice_xy
        tail_fk, tail_witness = blend_seam(
            ik, witness[start - 1], tail_witness, tail_fk, qpos0, n_blend=16
        )
        new_cmd = np.concatenate((cmd[:start], tail_fk))
        new_witness = np.concatenate((witness[:start], tail_witness))
        audit = audit_candidate(new_cmd, new_witness, new_hand, new_frames)
        if audit is None:  # Measured arrival failed before the operation suffix.
            return None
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
            table=table,
            apple_stage_rollback=apple_stage_rollback,
        )
        if refinement is None:
            break
        idx, delta = refinement
        updated = _bounded(baked[idx] + delta, 0.085)
        if np.linalg.norm(updated - baked[idx]) < 0.001:
            break
        baked[idx] = updated
    return None


def _planted_table_body(template, landed, table):
    """Express the pelvis and torso motion over the measured support stance."""
    operation = template.copy()
    feet = landed[4:6].copy()
    feet[:, 2] = 0.034
    yaw = np.array([_yaw(foot) for foot in feet])[:, None]
    feet[:, 3:] = Rotation.from_euler("z", yaw).as_quat(
        scalar_first=True
    )
    operation[:, 4:6] = feet
    planar = rotation(table[3:]).as_matrix()[:2, :2]
    midpoint = feet[:, :2].mean(axis=0)
    over_feet = np.clip((landed[0, :2] - midpoint) @ planar, [-0.03, -0.04], [0.05, 0.04])
    excursion = (template[:, 0, :2] - template[0, 0, :2]) @ planar
    excursion = np.clip(0.15 * excursion, [-0.055, -0.045], [0.055, 0.045])
    pelvis = midpoint + (over_feet + excursion) @ planar.T
    operation[:, :2, :2] += (pelvis - template[:, 0, :2])[:, None]
    for body in (0, 1):
        angles = rotation(template[:, body, 3:]).as_euler("xyz")
        yaw_change = (angles[:, 2] - angles[0, 2] + np.pi) % (2 * np.pi) - np.pi
        angles[:, 2] = _yaw(landed[body]) + np.clip(yaw_change, -0.15, 0.15)
        angles[:, 0] = np.clip(angles[:, 0], -0.12, 0.12)
        operation[:, body, 3:] = Rotation.from_euler("xyz", angles).as_quat(scalar_first=True)
    return operation


def try_fresh_measured_docking(
    *, ik, qpos0, cmd, witness, target, stance, hand, frames,
    dock_goal, dock_stand, table, table_size, basket_body, apple_body, operation,
    operation_stance, operation_hand, operation_start, future, measure, blend_seam,
    audit_candidate, apple_world, apple_drop_world, gain, max_shift, clearance,
    apple_stage_rollback=False,
):
    """Preview up to two corrections, then solve a new operation from the replayed stance."""
    start = frames["carry_arrival_frame"]
    if start == 0:
        return None
    old_length = len(cmd)
    landings = []
    carry_hand = hand[start].copy()
    # Preview the nominal approach with a held endpoint. The old manipulation
    # must not be visible while measuring this or any later correction origin.
    cmd = np.concatenate((cmd[:start], np.repeat(cmd[start - 1:start], future + 1, axis=0)))
    witness = np.concatenate((witness[:start], np.repeat(witness[start - 1:start], future + 1, axis=0)))
    target = np.concatenate((target[:start], np.repeat(target[start - 1:start], future + 1, axis=0)))
    stance = np.concatenate((stance[:start], np.ones((future + 1, 2), dtype=bool)))
    hand = np.concatenate((hand[:start], np.repeat(carry_hand[None], future + 1, axis=0)))
    rows, prefix_clean = measure(cmd, hand, start)
    row = rows[start]
    if not prefix_clean or np.min(row["foot_ground_N"]) < 20.0:
        return None
    landed, landed_q = row["actual"], row["qpos"]
    frozen_poses = [(start, landed)]

    def solve_tail(physical, support, qpos, ref, joints, *, passive=False):
        fk, new_q = ik.solve(physical, support, qpos, passive_left_in_pelvis=passive)
        # Align the two command coordinates once. Keep the physical IK target in world axes.
        shift = ref[-1, 4:6, :2].mean(axis=0) - fk[0, 4:6, :2].mean(axis=0)
        fk[:, :, :2] += shift
        new_q[:, :2] += shift
        fk, new_q = blend_seam(ik, joints[-1], new_q, fk, qpos0, n_blend=16)
        return np.concatenate((ref, fk)), np.concatenate((joints, new_q)), shift

    best_landing = None
    preferred_error = 0.6 * dock_stand["xy_tol"]
    for _ in range(2):
        footplan = measured_docking_steps(
            landed, dock_goal, table, table_size, gain=gain, max_shift=max_shift,
            clearance=clearance,
        )
        if footplan is None:
            break
        walk, support = footplan
        # Record the pose inside a planted interval and keep its entire visible future
        # when appending another correction or the operation to this frozen prefix.
        cut = len(cmd)
        physical_walk = np.concatenate((walk, np.repeat(walk[-1:], future, axis=0)))
        support = np.concatenate((support, np.ones((future, 2), dtype=bool)))
        cmd, witness, _ = solve_tail(physical_walk, support, landed_q, cmd, witness)
        target = np.concatenate((target, physical_walk))
        stance = np.concatenate((stance, support))
        hand = np.concatenate((hand, np.repeat(carry_hand[None], len(physical_walk), axis=0)))
        landing_frame = cut + len(walk) - 1
        rows, prefix_clean = measure(cmd, hand, landing_frame)
        row = rows[landing_frame]
        landed, landed_q = row["actual"], row["qpos"]
        dock = arrival(landed[0], dock_goal, dock_stand)
        if not prefix_clean or np.min(row["foot_ground_N"]) < 20.0:
            break
        frozen_poses.append((landing_frame, landed))
        landings.append({"frame": landing_frame, "arrival": dock})
        if dock["passed"] and (
            best_landing is None or dock["xy_error_m"] < best_landing[0]
        ):
            best_landing = dock["xy_error_m"], row, cmd, witness, target, stance, hand, len(landings)
        if dock["passed"] and dock["xy_error_m"] <= preferred_error:
            break
    if best_landing is None:
        return None
    _, row, cmd, witness, target, stance, hand, count = best_landing
    landed, landed_q = row["actual"], row["qpos"]
    landings = landings[:count]
    frozen_poses = frozen_poses[:count + 1]
    landing_frame = landings[-1]["frame"]

    local = {name: time - operation_start for name, time in frames.items()}
    fresh = _planted_table_body(operation, landed, table)
    if apple_body != basket_body:
        idle_wrist = compose(fresh[:, 0], compose(inverse(landed[0]), landed[apple_body]))
        place_settle = local["basket_settle_frame"]
        pick = local["apple_grasp_frame"]
        pick_ramp = _quintic(np.clip(
            (np.arange(len(fresh)) - place_settle) / max(1, pick - place_settle - 25), 0, 1,
        ))
        fresh[:, apple_body] = _interpolate(idle_wrist, fresh[:, apple_body], pick_ramp[:, None])
    bridge_ticks = 56
    bridge = _interpolate(
        landed, fresh[0], _quintic(np.arange(bridge_ticks) / bridge_ticks)[:, None, None],
    )
    bridge[:, 4:6] = fresh[0, 4:6]
    bridge = np.concatenate((bridge, fresh))
    bridge_support = np.concatenate((np.ones((bridge_ticks, 2), dtype=bool), operation_stance))
    b_rel = local["basket_release_frame"] + bridge_ticks
    a_grasp = local["apple_grasp_frame"] + bridge_ticks
    a_rel = local["apple_release_frame"] + bridge_ticks
    settle = local["basket_settle_frame"] + bridge_ticks
    t = np.arange(len(bridge))
    apple_shift = _bounded(row["apple"][:2] - apple_world[:2], 0.18)
    reach = _quintic(np.clip((t - settle) / max(1, a_grasp - settle - 20), 0, 1))
    bridge[:, apple_body, :2] += reach[:, None] * apple_shift
    cut = len(cmd)
    new_frames = {name: cut + time + bridge_ticks for name, time in local.items()}
    new_frames["carry_arrival_frame"] = landing_frame
    new_hand = np.concatenate((hand, np.repeat(carry_hand[None], bridge_ticks, axis=0), operation_hand))
    new_stance = np.concatenate((stance, bridge_support))

    baked = np.zeros((3, 3))
    for attempt in range(5):
        physical = bridge.copy()
        _bake(physical, basket_body, 0, b_rel, b_rel + 16, baked[0])
        _bake(physical, apple_body, settle, a_grasp, a_rel - 10, baked[1])
        _bake(physical, apple_body, a_grasp + 12, a_rel, len(physical) - 1, baked[2])
        new_cmd, new_q, gauge = solve_tail(physical, bridge_support, landed_q, cmd, witness)
        settle_frame = new_frames["basket_settle_frame"]
        # Preview the realized basket pose. Preserve the entire observed lookahead before updating.
        observed_end = settle_frame + future + 1
        post = observed_end - cut
        preview, _ = measure(
            new_cmd, new_hand, settle_frame,
            through_frame=cut + a_grasp if post < a_grasp else None,
        )
        settled = preview[settle_frame]
        idle_body = 5 - apple_body
        drop_shift = apple_shift
        if settled["basket_on_table"] and post < a_grasp:
            actual = settled["actual"]
            suffix = _planted_table_body(physical[post:], actual, table)
            passive_wrist = compose(inverse(actual[0]), actual[idle_body])
            suffix[:, idle_body] = compose(suffix[:, 0], passive_wrist)
            reach_ramp = _quintic(np.clip((t[post:] - post) / max(1, min(28, a_grasp - post)), 0, 1))
            suffix[:, apple_body] = _interpolate(actual[apple_body], suffix[:, apple_body], reach_ramp[:, None])
            grasp_rise = _quintic(np.clip((t[post:] - max(post, a_grasp - 45)) / 40, 0, 1))
            grasp_fall = 1 - _quintic(np.clip((t[post:] - a_grasp - 10) / 45, 0, 1))
            residual = physical[a_grasp, apple_body, :3] - preview[cut + a_grasp]["actual"][apple_body, :3]
            suffix[:, apple_body, :3] += (grasp_rise * grasp_fall)[:, None] * _bounded(0.65 * residual, 0.05)
            basket = settled["basket"]
            axis = rotation(basket[3:]).as_matrix()[:2, 0]
            pocket = basket[:2] + np.copysign(0.108, (actual[0, :2] - basket[:2]) @ axis) * axis
            drop = _bounded(pocket - apple_drop_world[:2] - apple_shift, 0.28)
            drop_shift = apple_shift + drop
            release_u = np.clip((t[post:] - a_grasp - 40) / max(1, a_rel - a_grasp - 48), 0, 1)
            release_ramp = _quintic(release_u)
            suffix[:, apple_body, :2] += release_ramp[:, None] * drop
            drop_norm = float(np.linalg.norm(drop))
            if drop_norm > 0.05:
                lean = drop * min(0.35, 0.065 / drop_norm)
                suffix[:, 0, :2] += release_ramp[:, None] * lean
                suffix[:, 1, :2] += release_ramp[:, None] * lean
            transit = (t[post:] >= a_grasp + 40) & (t[post:] <= a_rel)
            if transit.any():
                rim_clear_z = float(basket[2] + 0.245)
                transit_peak = float(suffix[transit, apple_body, 2].max())
                z_boost = float(np.clip(rim_clear_z - transit_peak + 0.05, 0.0, 0.085))
                if z_boost > 0.005:
                    bell = np.sin(np.pi * release_u) ** 1.2
                    suffix[:, apple_body, 2] += z_boost * bell + 0.025 * release_ramp
            physical[post:] = suffix
            new_cmd, new_q, _ = solve_tail(
                suffix, bridge_support[post:], settled["qpos"], new_cmd[:observed_end],
                new_q[:observed_end], passive=idle_body == 2,
            )
        audit = audit_candidate(new_cmd, new_q, new_hand, new_frames)
        if audit is None:
            return None
        task = audit["task"]
        same_landings = all(np.array_equal(audit["rows"][frame]["actual"], pose) for frame, pose in frozen_poses)
        if (
            task["passed"] and audit["fk_passed"] and audit["interfoot_peak_N"] <= 1.0
            and task["peak_robot_table_N"] <= 1.0
            and same_landings
        ):
            return DockingCandidate(
                new_cmd, new_q, np.concatenate((target, physical)), new_stance, new_hand,
                new_frames, audit, {
                    "start_frame": start,
                    "frames_added": len(new_cmd) - old_length,
                    "command_seam_translation_xy_m": gauge.tolist(),
                    "baked_wrist_delta_xyz_m": baked.tolist(),
                    "attempt": attempt,
                    "measured_landings": landings,
                    "measured_landing_matches_final_replay": True,
                    "operation_template_start_frame": cut + bridge_ticks,
                    "apple_retarget_shift_xy_m": apple_shift.tolist(),
                    "basket_retarget_shift_xy_m": drop_shift.tolist(),
                },
            )
        if not audit["arrival"]["passed"]:
            return None
        refinement = _wrist_refinement(
            audit["rows"], task["checks"], physical, cut, new_frames, basket_body, apple_body,
            table=table, apple_stage_rollback=apple_stage_rollback,
        )
        if refinement is None:
            return None
        idx, delta = refinement
        updated = _bounded(baked[idx] + delta, 0.085)
        if np.linalg.norm(updated - baked[idx]) < 0.001:
            return None
        baked[idx] = updated
    return None
