"""Generate, execute and accept A-3 examples using frozen sparse5 and physical Dex3 contact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .controller import Sparse5Controller
from .gait_metrics import foot_alignment, footfall_report, interfoot_force
from .handoff import planted_pick_support, register_manipulation
from .height import LOW_REACH_DROP_M, retarget_table_height
from .ik import (
    MIN_NOMINAL_THIGH_CLEARANCE_M,
    THIGH_TRACKING_RESERVE_M,
    WholeBodyIK,
    encode_windows,
    rotation,
    verify_fk_packets,
)
from .joint_load import PickJointLoad
from .layout import (
    carton_support_margin,
    load_spawn_stance,
    place_carton,
    place_table,
    setback_spawn,
)
from .motion_audit import gait_posture, retreat_motion, station_sample, wrist_motion
from .posture import grasp_posture, measured_posture
from .release import LOADED_LIFT_M, ReleaseGeometry, verified_release
from .scene import CONTACT_CHANNELS, A3Scene
from .skill import expand_skill
from .stabilize import FeasibleReference, WalkingIK, retarget_approach
from .stance import (
    MAX_CORRECTED_WIDTH_M,
    MAX_POSITION_CORRECTIONS,
    MAX_WIDTH_STEPS,
    MIN_CORRECTED_WIDTH_M,
    SQUAT_TICKS,
    ankle_width,
    join_low_reach,
    lateral_axis,
    next_station_step,
    squat_readiness,
    step_result,
    widening_step,
    width_target,
)

CONTACT_KEYS = (
    "milk_left",
    "milk_right",
    "milk_table",
    "milk_bin",
    "unexpected_robot_force",
    "max_unexpected_penetration",
    "milk_left_slip_mps",
    "milk_right_slip_mps",
)
ANCHOR_TOL = 0.012
PRECLOSE_TRAVEL_M = 0.025
FUTURE = 10
CARRY_STAGE_FRAMES = (
    "retreat_start",
    "retreat_end",
    "turn_start",
    "straight_start",
    "arrival_frame",
    "place_start",
)


def walking_carton_disturbance(rows):
    """Find a measured right-hand contact followed by an out-of-budget carton excursion."""
    loaded = np.flatnonzero([row["task_contact"][1] > 0.05 for row in rows])
    if not loaded.size:
        return None
    first = int(loaded[0])
    origin = rows[0]["milk"][:3]
    travel = np.linalg.norm([row["milk"][:3] - origin for row in rows[first:]], axis=1)
    crossed = np.flatnonzero(travel > PRECLOSE_TRAVEL_M)
    if not crossed.size:
        return None
    return {
        "first_contact_frame": first,
        "first_excess_frame": first + int(crossed[0]),
        "max_carton_travel_m": float(travel.max()),
        "checked_at_frame": len(rows) - 1,
    }


def engagement(scene, forces):
    """Binary involvement per body region: external load or observed rigid-body speed."""
    names = (
        ("torso_link",),
        ("left_elbow_link", "right_elbow_link"),
        ("left_wrist_yaw_link", "right_wrist_yaw_link"),
        ("left_hand_index_1_link", "right_hand_index_1_link"),
        ("pelvis",),
        ("left_ankle_roll_link", "right_ankle_roll_link"),
    )
    active = np.array(forces) > 1.0
    velocity = np.zeros(6)
    for i, group in enumerate(names):
        for name in group:
            bid = scene.model.body(name).id
            mj.mj_objectVelocity(
                scene.model, scene.data, mj.mjtObj.mjOBJ_BODY, bid, velocity, 0
            )
            active[i] |= (
                np.linalg.norm(velocity[:3]) > 0.25
                or np.linalg.norm(velocity[3:]) > 0.08
            )
    return active.astype(np.uint8)


def observe(scene):
    contact = scene.contacts()
    return {
        "qpos": scene.data.qpos.copy(),
        "qvel": scene.data.qvel.copy(),
        "actual": scene.keypoints(),
        "milk": scene.anchors()["milk"].copy(),
        "forces": contact["forces"].copy(),
        "foot_ground_N": contact["foot_ground_N"],
        "robot_table_N": contact["robot_table_N"],
        "engagement": engagement(scene, contact["forces"]),
        "task_contact": np.array([contact[k] for k in CONTACT_KEYS]),
        "in_bin_bounds": scene.in_bin_bounds(),
        "centers_inside_bin": contact["centers_inside_bin"],
        "bin_interior_load_N": contact["bin_interior_load_N"],
        "center_depth_m": contact["center_depth_m"],
        "com_depth_m": contact["com_depth_m"],
        "in_bin": bool(scene.in_bin()),
    }


def preclose_contact_observer():
    """Aggregate brief hand/carton impacts between the recorded 50 Hz states."""
    stats = {"first_impact": None, "peak_normal_force_N": 0.0, "loaded_substeps": 0}
    wrench = np.empty(6)

    def observe_substep(scene, substep):
        load = 0.0
        first_body = None
        for i, contact in enumerate(scene.data.contact):
            g1, g2 = contact.geom1, contact.geom2
            a, b = scene.geom_part[g1], scene.geom_part[g2]
            if a == (-1, "milk"):
                a, b, g1 = b, a, g2
            if a[0] != 3 or b != (-1, "milk"):
                continue
            mj.mj_contactForce(scene.model, scene.data, i, wrench)
            if wrench[0] > 0:
                load += float(wrench[0])
                if first_body is None:
                    first_body = scene.model.body(scene.model.geom_bodyid[g1]).name
        stats["peak_normal_force_N"] = max(stats["peak_normal_force_N"], load)
        if load > 0.05:
            stats["loaded_substeps"] += 1
            if stats["first_impact"] is None:
                dt = scene.model.opt.timestep
                start = round(scene.data.time / dt) - 1
                stats["first_impact"] = {
                    "control_frame": start // 4,
                    "physics_substep": substep,
                    "time_s": start * dt,
                    "body": first_body,
                }

    return stats, observe_substep


def measure(rows, targets, grasp, release, bin_xy):
    actual = np.array([r["actual"] for r in rows])
    milk = np.array([r["milk"] for r in rows])
    c = np.array([r["task_contact"] for r in rows])
    # Task evidence spans the entire trial, including gravity settling after hand release.
    high = milk[:, 2] > milk[0, 2] + LOADED_LIFT_M
    held = c[:, 1] > 0.05
    # The carton can slide down the inside wall and briefly lose contact.
    # Require it to remain inside and unloaded by both hands, with a terminal
    # carton/bin contact after the opening interval.
    tail = rows[max(release + 1, len(rows) - 10) :]
    landing = {
        "post_open_samples": len(tail),
        "samples_in_bounds": sum(bool(r["in_bin_bounds"]) for r in tail),
        "samples_with_centers_inside": sum(bool(r["centers_inside_bin"]) for r in tail),
        "samples_with_in_bin_contact": sum(bool(r["in_bin"]) for r in tail),
        "hand_free_samples": sum(
            bool(np.all(r["task_contact"][:2] <= 0.05)) for r in tail
        ),
        "final_in_bin_contact": bool(rows[-1]["in_bin"]),
        "final_bin_interior_load_N": float(rows[-1]["bin_interior_load_N"]),
        "final_geometric_center_depth_m": rows[-1]["center_depth_m"],
        "final_mass_center_depth_m": rows[-1]["com_depth_m"],
    }
    landing["official_position_and_contact"] = (
        landing["samples_in_bounds"] == 10 and landing["final_in_bin_contact"]
    )
    landing["inside_with_interior_support"] = (
        landing["samples_with_centers_inside"] == 10
        and landing["final_bin_interior_load_N"] > 0.05
    )
    settled = (
        len(tail) == 10
        and landing["hand_free_samples"] == 10
        and (
            landing["official_position_and_contact"]
            or landing["inside_with_interior_support"]
        )
    )
    errors = actual[[grasp, release], 3, :3] - targets[[grasp, release], 3, :3]
    upright = rotation(actual[:, 0, 3:]).as_matrix()[:, 2, 2]
    pregrasp_motion = np.linalg.norm(milk[: grasp + 1, :3] - milk[0, :3], axis=1)
    pregrasp_tilt = (
        rotation(milk[: grasp + 1, 3:]) * rotation(milk[0, 3:]).inv()
    ).magnitude()
    touches = {}
    for side, column in (("left", 0), ("right", 1)):
        frames = np.flatnonzero(c[:, column] > 0.05)
        touches[side] = int(frames[0]) if frames.size else None
    checks = {
        "undisturbed_before_close": bool(
            pregrasp_motion.max() <= PRECLOSE_TRAVEL_M and pregrasp_tilt.max() < 0.35
        ),
        "right_hand_lift": bool(
            (held & high & (c[:, 2] < 0.05))[grasp : release + 1].any()
        ),
        "carry_to_release": bool(
            (held & (np.max(np.abs(milk[:, :2] - bin_xy), axis=1) <= 0.12))[
                max(0, release - 4) : release + 1
            ].any()
        ),
        "release_in_bin": bool(settled),
        "standing": bool(actual[:, 0, 2].min() > 0.34 and upright.min() > 0.4),
        "collision_clear": bool(c[:, 5].max() < 0.012),
        "contact_anchor": bool(np.linalg.norm(errors[0]) <= ANCHOR_TOL),
        "finite": bool(
            all(
                np.isfinite(r["qpos"]).all() and np.isfinite(r["qvel"]).all()
                for r in rows
            )
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "wrist_error_m": errors.tolist(),
        "milk_lift_m": float(milk[:, 2].max() - milk[0, 2]),
        "right_hand_peak_N": float(c[:, 1].max()),
        "first_hand_carton_contact_frame": touches,
        "preclose_max_carton_displacement_m": float(pregrasp_motion.max()),
        "release_wrist_error_m": float(np.linalg.norm(errors[1])),
        "grasp_wrist_error_m": float(np.linalg.norm(errors[0])),
        "min_pelvis_height_m": float(actual[:, 0, 2].min()),
        "peak_unexpected_robot_force_N": float(c[:, 4].max()),
        "unexpected_force_steps_above_1N": int(np.count_nonzero(c[:, 4] > 1.0)),
        "max_unexpected_penetration_m": float(c[:, 5].max()),
        "terminal_landing": landing,
        "terminal_frames_failing_in_bin": [
            f for f in range(max(0, len(rows) - 10), len(rows)) if not rows[f]["in_bin"]
        ],
        "final_milk_xyz": milk[-1, :3].tolist(),
    }, errors


def compensate(target, errors, frames, fork):
    # Corrections start after the frozen prefix's final lookahead. Zero endpoint slope
    # avoids a wrist velocity jump at the rollback boundary.
    t = np.arange(len(target))
    knots = [fork + FUTURE, *frames, len(t) - 1]
    clipped = [v * min(1.0, 0.16 / max(np.linalg.norm(v), 1e-9)) for v in errors]
    offsets = [np.zeros(3), *[-0.8 * v for v in clipped], -0.8 * clipped[-1]]
    for a, b, p, q in zip(
        knots[:-1], knots[1:], offsets[:-1], offsets[1:], strict=True
    ):
        if b <= a:
            raise ValueError("contact anchors too close for the rollback horizon")
        sel = (t >= a) & (t <= b if b == knots[-1] else t < b)
        u = ((t[sel] - a) / (b - a))[:, None]
        s = u**3 * (10 + u * (-15 + 6 * u))
        target[sel, 3, :3] += p + s * (q - p)


def grasp_response_error(error, goal, previous):
    """Refine the next correction along the direction measured on the last retry."""
    if previous is None:
        return error
    last_error, last_goal = previous
    change = error - last_error
    command = goal - last_goal
    size = np.linalg.norm(change)
    # A small or discordant response gives no useful local inverse.
    if size < 0.002 or change @ command <= 0.6 * size * np.linalg.norm(command):
        return error
    # A rank-one update to the identity maps measured change to command.
    # Keep the unobserved directions on the original proportional rule.
    extra = (command - change) * ((change @ error) / (size * size))
    limit = 0.85 * np.linalg.norm(error)
    return error + extra * min(1.0, limit / max(np.linalg.norm(extra), 1e-10))


def collect(
    skill,
    onnx,
    asset_root,
    out,
    seed=None,
    rounds=3,
    *,
    planner="planar",
    release_mode="settled",
    save_trajectory=False,
    foot_audit=False,
    video=False,
    start_setback=0.0,
    table_height=None,
    spawn_stance=None,
    measured_handoff=True,
    bin_xy=None,
    milk_offset_xy=None,
):
    if release_mode not in ("settled", "verified", "recorded"):
        raise ValueError("unknown release mode")
    if planner not in ("legacy", "whole_body", "footsteps", "planar"):
        raise ValueError("unknown planner")
    if release_mode == "settled" and planner == "legacy":
        raise ValueError(
            "Settled release requires a planner with FK-certified body references"
        )
    if rounds not in range(4):
        raise ValueError("A-3 supports zero to three rollback corrections")
    if planner != "planar" and (start_setback != 0 or table_height is not None):
        raise ValueError("Scene layout variations require the planar walking skill")
    if planner != "planar" and spawn_stance is not None:
        raise ValueError("A separate spawn stance requires the planar walking skill")
    if bin_xy is not None:
        bin_xy = np.asarray(bin_xy, dtype=float)
        if bin_xy.shape != (2,) or not np.isfinite(bin_xy).all():
            raise ValueError("bin_xy requires two finite world coordinates in metres")
        if planner != "planar" or release_mode != "settled":
            raise ValueError(
                "Carrying to a separate bin requires planar walking and settled release"
            )
    out = Path(out)
    initial = skill["initial"]
    reset = initial
    spawn_provenance = None
    if spawn_stance is not None:
        reset, spawn_provenance = load_spawn_stance(initial, spawn_stance)
    anchors = {k: np.array(v, dtype=float) for k, v in initial["anchors"].items()}
    table_size = initial["scene"]["table_size"]
    top, dz = place_table(anchors, table_size, table_height)
    low_right_pick = dz < -LOW_REACH_DROP_M and all(
        segment.get("active_arms") == ["right"]
        for segment in skill["segments"]
        if segment["skill_name"] != "approach"
    )
    staged_reach = low_right_pick and planner == "planar" and measured_handoff
    rng = np.random.default_rng(seed)
    if seed is not None:
        # Independent task placements: the table is stationary and the carton stays on its top.
        for obj in ("milk", "bin"):
            anchors[obj][:2] += rng.uniform(-0.018, 0.018, 2)
    source_milk_xy = np.asarray(initial["anchors"]["milk"][:2])
    if milk_offset_xy is not None:
        # Override after drawing both jitters so the other objects and spawn keep their seed.
        place_carton(anchors, source_milk_xy, milk_offset_xy)
    # Retain the source pick-to-lift geometry. The new bin pose belongs to the
    # carry and place phases; it must not stretch the lift away from the table.
    pick_anchors = anchors
    if bin_xy is not None:
        anchors = {**anchors, "bin": anchors["bin"].copy()}
        anchors["bin"][:2] = bin_xy
    ref = expand_skill(
        skill, anchors=pick_anchors, seed=seed, include_approach=planner != "planar"
    )
    ref = retarget_table_height(ref, dz)
    # Save the end of the near-table lift before a loaded walking leg extends it.
    near_table_end = next(
        (p["end"] for p in ref.segments if p["name"] == "transfer"), None
    )
    carry_plan = None
    relocated_bin = bin_xy is not None and not np.array_equal(
        bin_xy, pick_anchors["bin"][:2]
    )
    if relocated_bin or (staged_reach and release_mode == "settled"):
        from .carry import prepare_carry_pick

        pick_reference = ref
        ref, carry_plan = prepare_carry_pick(
            pick_reference, pick_anchors["bin"][:2], anchors["bin"][:2]
        )
    target = np.concatenate((ref.poses, np.repeat(ref.poses[-1:], 35, axis=0)))
    hand = np.concatenate((ref.hand, np.repeat(ref.hand[-1:], 35, axis=0)))
    stance = np.concatenate((ref.stance, np.repeat(ref.stance[-1:], 35, axis=0)))
    root = target[0, 0].copy() if planner == "legacy" else np.array(reset["root_pose"])
    if seed is not None:
        # Reconnect a small independent spawn offset to the demonstrated approach footsteps.
        delta = rng.uniform(-0.012, 0.012, 2)
        if planner != "planar":
            n = min(len(target), 75)
            s = np.linspace(0.0, 1.0, n)
            fade = 1 - s**3 * (10 + s * (-15 + 6 * s))
            target[:n, :, :2] += fade[:, None, None] * delta
        root[:2] += delta
    root, edge_distance = setback_spawn(
        root, anchors["table"], table_size, start_setback
    )
    layout = {
        "table_top_height_m": top,
        "table_height_delta_m": dz,
        "start_setback_m": float(start_setback),
        "spawn_to_table_edge_m": edge_distance,
        "robot_spawn_world_xyz": root[:3].tolist(),
    }
    scene = A3Scene(asset_root, anchors, table_size=table_size)
    margin = carton_support_margin(
        anchors["table"], table_size, anchors["milk"], scene.release_geometry.carton
    )
    if milk_offset_xy is not None and margin < -1e-8:
        raise ValueError(
            f"Requested carton offset puts its collision envelope {-margin:.4f} m beyond the tabletop"
        )
    table_rotation = rotation(anchors["table"][3:])
    displacement = np.r_[anchors["milk"][:2] - source_milk_xy, 0.0]
    layout.update(
        milk_offset_table_xy_m=table_rotation.inv().apply(displacement)[:2].tolist(),
        milk_support_margin_m=margin,
    )
    out.mkdir(parents=True, exist_ok=False)
    scene.reset(
        root, reset["joint_pos"], hand[0], reset["root_qvel"], reset["joint_vel"]
    )
    walk_report = None
    if planner == "planar":
        from .walking import (
            OPERATION_STANCE_WIDTH_M,
            arrival,
            join_manipulation,
            planar_approach,
            retract_handoff,
        )

        navigation, pick = skill["segments"][:2]
        # Older v1 approach records specify the *spawn* in their stance field;
        # the first manipulation segment holds the actual operation stance.
        destination = navigation if skill["schema_version"] == 2 else pick
        anchor = anchors[destination["target_object"]]
        stand = destination["approach_stand_in_obj"]
        if skill["schema_version"] == 1:
            stand = {
                **stand,
                "xy_tol": max(0.08, stand["xy_tol"]),
                "yaw_tol_deg": max(12.0, stand["yaw_tol_deg"]),
            }
        waypoints = navigation.get("waypoints_xy_in_obj", [])
        path = None
        if len(waypoints):
            anchor_yaw = rotation(anchor[3:]).as_euler("xyz")[2]
            c, s = np.cos(anchor_yaw), np.sin(anchor_yaw)
            path = np.asarray(waypoints) @ np.array([[c, s], [-s, c]]) + anchor[:2]
        # The deep reach establishes its working stance in a measured weight-
        # transfer stage before squatting. Keep that validated transit entry.
        station_width = None if staged_reach else OPERATION_STANCE_WIDTH_M
        walk, support, goal = planar_approach(
            scene.keypoints(), stand, anchor, path_xy=path, station_width=station_width
        )
        join_at_station = join_low_reach if staged_reach else join_manipulation
        target, stance, manip_start = join_at_station(walk, support, target, stance)
        hand = np.concatenate((np.repeat(hand[:1], manip_start, axis=0), hand))
        arrival_frame = len(walk) - 1
        walk_report = {
            "route_xy_m": [
                root[:2].tolist(),
                *([] if path is None else path.tolist()),
                goal[:2].tolist(),
            ],
            "goal_world_xyyaw": goal.tolist(),
            "arrival_frame": arrival_frame,
            "station_budgets": {
                "position_corrections": MAX_POSITION_CORRECTIONS
                if measured_handoff
                else 0,
                "width_steps_including_first": MAX_WIDTH_STEPS
                if measured_handoff
                else 0,
            },
            "manipulation_start_frame": manip_start,
            "handoff_mode": "measured_pelvis" if measured_handoff else "planned",
        }
        if carry_plan is not None:
            for stage in CARRY_STAGE_FRAMES:
                carry_plan[stage] += manip_start
            walk_report["carry"] = carry_plan
    crossings = np.flatnonzero((hand[:-1, 1] < 0.5) & (hand[1:, 1] >= 0.5)) + 1
    openings = np.flatnonzero((hand[:-1, 1] >= 0.5) & (hand[1:, 1] < 0.5)) + 1
    if len(crossings) != 1 or len(openings) != 1 or openings[0] <= crossings[0]:
        raise ValueError(
            "A-3 skill must include one right-hand close and subsequent release"
        )
    grasp, release = int(crossings[0]), int(openings[0])
    if planner == "footsteps":
        target, stance = retarget_approach(
            target,
            stance,
            ref.segments[0]["end"],
            grasp=grasp,
            milk_pose=anchors["milk"],
        )
    original = target.copy()
    recorded_release = release
    source_open = next(
        (
            frame.get("source_frame")
            for segment in skill["segments"]
            for frame in segment.get("keyframes", [])
            if "release" in frame["events"]
        ),
        None,
    )
    if release_mode == "settled":
        hand[grasp:, 1] = 1.0
    release_probes = []
    # Fork before grasp acquisition so a replay includes the entire approach-to-contact lead-in.
    fork = max(0, grasp - 80)
    controller = Sparse5Controller(onnx, scene)
    controller.reset()
    ik = (
        WholeBodyIK(scene.model)
        if planner == "legacy"
        else WalkingIK(scene.model, low_reach=dz < -LOW_REACH_DROP_M)
    )
    initial_state = scene.snapshot()
    qpos0 = scene.data.qpos.copy()
    audits, rows, actions, windows = [], [], [], []
    witnesses = []
    wrist_feedback = np.zeros(3)
    physics_fork = policy_fork = feedback_fork = None
    handoff_snapshot = None
    handoff_recovery = None
    previous_prefix = None
    missed_stance = False
    settled_branch = None
    split = len(walk) if walk_report is not None and measured_handoff else None
    width_check = (
        "ready_for_low_reach" if staged_reach else "ready_for_operation_stance"
    )
    measured_qpos = None
    stance_adjustment = None
    station_steps = []
    pending_step = None
    previous_grasp = None
    observed_lift = False
    if split is not None:
        # Only these poses can enter the controller during walking. Solve the rest
        # after the achieved stance is known, with the same seed on every rollback.
        walk_fk, walk_q = ik.solve(walk, support, qpos0)
        fork = max(fork, split)

    def solve_manipulation():
        sagittal_pick_end = (
            manip_start - split + near_table_end
            if low_right_pick and near_table_end is not None
            else None
        )

        def solve_pick(reserve):
            return ik.solve(
                target[split:],
                stance[split:],
                measured_qpos,
                passive_left_in_pelvis=low_right_pick,
                sagittal_pick_end=sagittal_pick_end,
                reserve_thigh_clearance=reserve,
            )

        clearance = walk_report.get("thigh_clearance_preflight")
        fk, joints = solve_pick(bool(clearance and clearance["reserve_applied"]))
        if sagittal_pick_end is not None and clearance is None:
            # Screen once from the achieved stance, before command feedback or
            # simulation. A retry reuses the same clearance and rollback prefix.
            gap = ik.minimum_thigh_table_gap(joints[: sagittal_pick_end + 1])
            reserve = gap < MIN_NOMINAL_THIGH_CLEARANCE_M
            walk_report["thigh_clearance_preflight"] = {
                "nominal_min_gap_m": gap,
                "trigger_gap_m": MIN_NOMINAL_THIGH_CLEARANCE_M,
                "reserve_applied": reserve,
                "reserved_gap_m": THIGH_TRACKING_RESERVE_M if reserve else 0.008,
            }
            if reserve:
                fk, joints = solve_pick(True)
        return np.concatenate((walk_fk, fk)), np.concatenate((walk_q, joints))

    for attempt in range(rounds + 1):
        if split is None:
            feasible, ik_state = ik.solve(target, stance, qpos0)
        elif attempt == 0:
            feasible, ik_state = walk_fk, walk_q
        else:
            feasible, ik_state = solve_manipulation()
        projection = (
            None
            if planner == "legacy"
            else FeasibleReference(ik, ik_state, feasible, qpos0)
        )
        if attempt:
            # Commands before fork saw no changed FK keypoint within their lookahead.
            if not np.allclose(
                feasible[: len(previous_prefix)], previous_prefix, atol=1e-8, rtol=0
            ):
                raise ValueError("modified IK prefix invalidates controller rollback")
            scene.restore(physics_fork)
            controller.restore(policy_fork)
            rows, actions, windows = rows[:fork], actions[:fork], windows[:fork]
            witnesses = witnesses[:fork]
            wrist_feedback = feedback_fork.copy()
        # All commands through arrival use a preview clamped at the last walking frame.
        prefix_end = fork + FUTURE
        if walk_report is not None and fork <= arrival_frame + 1:
            prefix_end = min(prefix_end, arrival_frame + 1)
        previous_prefix = feasible[:prefix_end].copy()
        start = fork if attempt else 0
        carry_gate_failure = None
        pickup_schedule = None
        lift_frame = None
        rise_gate = None
        route_started = False
        f = start
        while f < len(target) - 1:
            if split is not None and f == split and attempt == 0 and pending_step:
                achieved = scene.keypoints()
                phase = {
                    "kind": pending_step,
                    "entry_frame": f,
                    "gate_frame": f - 1,
                    "arrival_at_gate": walk_report["arrival"],
                    "before_width_m": ankle_width(achieved),
                    "arrival_before": arrival(achieved[0], goal, stand),
                }
                if pending_step == "position":
                    # Only the remaining planar displacement matters at this station.
                    step, planted, _ = planar_approach(
                        achieved, stand, anchor, station_width=station_width
                    )
                    swings = np.argwhere(~planted)
                    swing = int(swings[-1, 1]) if len(swings) else None
                else:
                    previous = next(
                        (p for p in reversed(station_steps) if p["kind"] == "width"),
                        None,
                    )
                    width = width_target(previous, phase["before_width_m"])
                    step, planted, swing = widening_step(
                        achieved, goal[:2], stand["xy_tol"], target_width=width
                    )
                    phase["target_width_m"] = width
                n = len(step)
                phase["final_frame"] = arrival_frame + n
                if swing is not None:
                    phase["swing_side"] = ("left", "right")[swing]
                if pending_step == "width" or (
                    stance_adjustment
                    and stance_adjustment["triggered"]
                    and swing is not None
                ):
                    stance_adjustment = phase
                    stance_adjustment.update(
                        triggered=True,
                        trigger_width_m=MIN_CORRECTED_WIDTH_M,
                        min_width_m=MIN_CORRECTED_WIDTH_M,
                        max_width_m=MAX_CORRECTED_WIDTH_M,
                    )
                    walk_report["reach_stance"] = stance_adjustment
                station_steps.append(phase)
                walk_report["station_steps"] = station_steps
                pending_step = None
                # Earlier previews ended at the old station. Append from measured
                # qpos and keep the controller preview inside this new phase.
                step_fk, step_q = ik.solve(step, planted, scene.data.qpos.copy())
                walk_fk = np.concatenate((walk_fk, step_fk))
                walk_q = np.concatenate((walk_q, step_q))
                feasible, ik_state = walk_fk, walk_q
                projection = FeasibleReference(ik, ik_state, feasible, qpos0)
                walk = np.concatenate((walk, step))
                support = np.concatenate((support, planted))
                target = np.concatenate((walk, target[split:]))
                stance = np.concatenate((support, stance[split:]))
                hand = np.concatenate(
                    (
                        hand[:split],
                        np.repeat(hand[split - 1 : split], n, axis=0),
                        hand[split:],
                    )
                )
                original = target.copy()
                arrival_frame += n
                manip_start += n
                split += n
                fork += n
                prefix_end += n
                grasp += n
                release += n
                recorded_release += n
                walk_report["arrival_frame"] = arrival_frame
                walk_report["manipulation_start_frame"] = manip_start
                if carry_plan is not None:
                    for stage in CARRY_STAGE_FRAMES:
                        carry_plan[stage] += n
            if walk_report is not None and f == arrival_frame + 1 and attempt == 0:
                handoff_snapshot = (
                    scene.snapshot(),
                    controller.snapshot(),
                    wrist_feedback.copy(),
                )
                if split is not None:
                    achieved = scene.keypoints()
                    handoff_anchors = scene.anchors()
                    registered, registration = register_manipulation(
                        target[manip_start:],
                        achieved[0],
                        anchors,
                        handoff_anchors,
                        ref.segments,
                        grasp - manip_start,
                        passive_left_wrist=achieved[2] if low_right_pick else None,
                    )
                    if low_right_pick and near_table_end is not None:
                        near = slice(manip_start, manip_start + near_table_end + 1)
                        pick_support, held = planted_pick_support(
                            registered[: near_table_end + 1, 4:], stance[near]
                        )
                        stance[near] = pick_support
                        registration["planted_shuffles"] = held
                    # The bridge starts at the actual robot and pins each measured
                    # ankle until the first swing in the manipulation reference.
                    suffix, _, _ = join_at_station(
                        achieved[None],
                        np.ones((1, 2), bool),
                        registered,
                        stance[manip_start:],
                    )
                    target[split:] = suffix[1:]
                    target[split:manip_start, 4:] = achieved[4:]
                    original[split:] = target[split:]
                    registration["frame"] = f
                    walk_report["handoff_registration"] = registration
                    measured_qpos = scene.data.qpos.copy()
                    feasible, ik_state = solve_manipulation()
                    projection = FeasibleReference(
                        ik, ik_state, feasible, measured_qpos
                    )
                    previous_prefix = feasible[:prefix_end].copy()
            if f == fork and attempt == 0:
                physics_fork, policy_fork = scene.snapshot(), controller.snapshot()
                feedback_fork = wrist_feedback.copy()
            rows.append(observe(scene))
            if staged_reach and f == split + SQUAT_TICKS:
                # The actual station may differ from the nominal end of walking.
                drop = float(rows[split]["actual"][0, 2] - target[f - 1, 0, 2])
                walk_report["pregrasp"] = squat_readiness(rows, split, drop)
                if not walk_report["pregrasp"]["passed"]:
                    missed_stance = True
                    break
            if walk_report is not None and f == arrival_frame:
                if (
                    split is not None
                    and rounds > 0
                    and attempt == 0
                    and not station_steps
                    and "approach_contact_recovery" not in walk_report
                ):
                    disturbance = walking_carton_disturbance(rows)
                    if disturbance:
                        from .walking import retract_approach_wrist

                        disturbance["max_wrist_shift_m"] = retract_approach_wrist(
                            walk, anchors["milk"][:2]
                        )
                        walk_report["approach_contact_recovery"] = disturbance
                        if disturbance["max_wrist_shift_m"] > 0:
                            disturbance["rollback_frame"] = 0
                            # No packets after this initial walk have been emitted.
                            # Rebuild its bridge, then replay from the physical and
                            # policy reset states with the same layout and timing.
                            target, stance, _ = join_at_station(
                                walk,
                                support,
                                target[manip_start:],
                                stance[manip_start:],
                            )
                            original = target.copy()
                            scene.restore(initial_state)
                            controller.reset()
                            walk_fk, walk_q = ik.solve(walk, support, qpos0)
                            feasible, ik_state = walk_fk, walk_q
                            projection = FeasibleReference(
                                ik, ik_state, feasible, qpos0
                            )
                            previous_prefix = feasible[:prefix_end].copy()
                            rows.clear()
                            actions.clear()
                            windows.clear()
                            witnesses.clear()
                            f = 0
                            continue
                walk_report["arrival"] = arrival(rows[-1]["actual"][0], goal, stand)
                width = ankle_width(rows[-1]["actual"])
                needs_width = split is not None and width < MIN_CORRECTED_WIDTH_M
                if station_steps:
                    station_steps[-1].update(
                        arrival_after=walk_report["arrival"], after_width_m=width
                    )
                if stance_adjustment is not None and stance_adjustment["triggered"]:
                    stance_adjustment.update(step_result(rows, stance_adjustment))
                    needs_width = needs_width or not stance_adjustment["passed"]
                decision = next_station_step(
                    walk_report["arrival"]["passed"],
                    needs_width,
                    sum(p["kind"] == "position" for p in station_steps),
                    sum(p["kind"] == "width" for p in station_steps),
                )
                if decision == "exhausted" or (decision and split is None):
                    if decision == "exhausted":
                        walk_report["station_recovery_exhausted"] = (
                            "position"
                            if not walk_report["arrival"]["passed"]
                            else "width"
                        )
                    missed_stance = True
                    break
                pending_step = decision
                if split is not None and decision is None and stance_adjustment is None:
                    stance_adjustment = {
                        "entry_frame": f + 1,
                        "before_width_m": width,
                        "trigger_width_m": MIN_CORRECTED_WIDTH_M,
                        "triggered": False,
                    }
                    walk_report["reach_stance"] = stance_adjustment
            new_tail = False
            if carry_plan is not None and lift_frame is None and f >= grasp + 4:
                from .carry import (
                    RISE_TICKS,
                    RISE_WAIT_TICKS,
                    loaded_rise,
                    pickup_evidence,
                )

                deadline = manip_start + near_table_end
                pickup = pickup_evidence(rows, grasp)
                if pickup["passed"] or f == deadline:
                    pickup["max_loaded_lift_m"] = max(
                        (
                            r["milk"][2] - rows[0]["milk"][2]
                            for r in rows[grasp:]
                            if r["task_contact"][1] > 0.05
                            and max(r["task_contact"][2:4]) < 0.05
                        ),
                        default=0.0,
                    )
                    carry_plan.setdefault("pick_checks", []).append(
                        {"attempt": attempt, "frame": f, **pickup}
                    )
                if f == deadline and not pickup["passed"]:
                    carry_gate_failure = "ready_to_carry"
                    break
                if pickup["passed"]:
                    pickup_schedule = (
                        ref,
                        target,
                        original,
                        stance,
                        hand,
                        release,
                        recorded_release,
                        carry_plan.copy(),
                    )
                    lift_frame = f
                    carry_plan.update(
                        dispatch_frame=f,
                        rise_start=f,
                        rise_end=f,
                        source_transfer_deadline_frame=deadline,
                    )
                    if rows[-1]["actual"][0, 2] < 0.69:
                        recovery = loaded_rise(rows[-1]["actual"])
                        rise_gate = f + RISE_TICKS
                        hold = np.repeat(recovery[-1:], RISE_WAIT_TICKS + 2, axis=0)
                        tail = np.concatenate((recovery, hold))
                        target = np.concatenate((target[:f], tail))
                        original = np.concatenate((original[:f], tail))
                        stance = np.concatenate(
                            (stance[:f], np.ones((len(tail), 2), bool))
                        )
                        hand = np.concatenate(
                            (hand[:f], np.repeat(hand[f : f + 1], len(tail), axis=0))
                        )
                        new_tail = True
            if rise_gate is not None and f > lift_frame:
                forces = rows[-1]["task_contact"]
                if (
                    forces[1] <= 0.05
                    or max(forces[2:4]) >= 0.05
                    or rows[-1]["robot_table_N"] > 1
                ):
                    carry_gate_failure = "held_while_rising"
                    carry_plan["rise_end"] = f
                    carry_plan.setdefault("rise_checks", []).append(
                        {
                            "attempt": attempt,
                            "frame": f,
                            "passed": False,
                            "milk_right_table_bin_N": forces[1:4].tolist(),
                            "robot_table_N": rows[-1]["robot_table_N"],
                        }
                    )
                    break
            if rise_gate is not None and f >= rise_gate:
                from .carry import rise_readiness

                readiness = rise_readiness(rows)
                if readiness["passed"] or f == rise_gate + RISE_WAIT_TICKS:
                    carry_plan.setdefault("rise_checks", []).append(
                        {"attempt": attempt, "frame": f, **readiness}
                    )
                    carry_plan["rise_end"] = f
                    if not readiness["passed"]:
                        carry_gate_failure = "stable_loaded_stance"
                        break
                    rise_gate = None
            if lift_frame is not None and not route_started and rise_gate is None:
                from .carry import CarryLayoutError, dispatch_loaded_route

                cut = f - manip_start
                try:
                    ref, revised, clearance = dispatch_loaded_route(
                        pick_reference,
                        pick_anchors["bin"][:2],
                        scene,
                        cut,
                        rows[-1]["actual"],
                        # A stable loaded rise can end below this robot's
                        # measured standing height at the pickup station.
                        cruise_height=rows[arrival_frame]["actual"][0, 2]
                        if carry_plan["rise_end"] > carry_plan["rise_start"]
                        else None,
                    )
                except CarryLayoutError as exc:
                    carry_gate_failure = "carry_route_reachable"
                    carry_plan.setdefault("unreachable_routes", []).append(
                        {"attempt": attempt, "frame": f, "reason": str(exc)}
                    )
                    break
                route_started = True
                carry_plan.setdefault("clearance_checks", []).append(
                    {"attempt": attempt, "frame": f, "replanned": True, **clearance}
                )
                extra = manip_start + revised["place_start"] - carry_plan["place_start"]
                tail = np.concatenate(
                    (ref.poses[cut:], np.repeat(ref.poses[-1:], 35, axis=0))
                )
                target = np.concatenate((target[:f], tail))
                original = np.concatenate((original[:f], tail))
                stance = np.concatenate(
                    (
                        stance[:f],
                        ref.stance[cut:],
                        np.repeat(ref.stance[-1:], 35, axis=0),
                    )
                )
                hold = revised["place_start"] - cut
                hand = np.concatenate(
                    (
                        hand[:f],
                        np.repeat(hand[f : f + 1], hold, axis=0),
                        pickup_schedule[4][carry_plan["place_start"] :],
                    )
                )
                for stage in CARRY_STAGE_FRAMES:
                    revised[stage] += manip_start
                carry_plan.update(revised)
                release += extra
                recorded_release += extra
                new_tail = True
            if new_tail:
                tail_fk, tail_joints = ik.solve(
                    target[f:],
                    stance[f:],
                    scene.data.qpos.copy(),
                    passive_left_in_pelvis=low_right_pick,
                )
                feasible = np.concatenate((feasible[:f], tail_fk))
                ik_state = np.concatenate((ik_state[:f], tail_joints))
                projection = FeasibleReference(ik, ik_state, feasible, qpos0)
            walking = walk_report is not None and f <= arrival_frame
            # The last walking packet still contains the stationary arrival pose
            # throughout its horizon. No manipulation pose is visible before handoff.
            end = arrival_frame if walking else len(target) - 1
            if staged_reach and split <= f < split + SQUAT_TICKS:
                end = split + SQUAT_TICKS - 1
            if carry_plan is not None and pickup_schedule is None:
                end = min(end, manip_start + near_table_end)
            indices = np.minimum(f + np.arange(FUTURE + 1), end)
            window = feasible[indices]
            # Global translation cancels in sparse5. Close that outer loop against the
            # two task anchors using simulated pelvis/wrist localization at this tick.
            if planner == "legacy":
                active = np.clip((f - grasp + 110) / 60, 0, 1) * np.clip(
                    (release + 100 - f) / 100, 0, 1
                )
                error = feasible[f, 3, :3] - rows[-1]["actual"][3, :3]
                wrist_feedback = 0.85 * wrist_feedback + 0.15 * error
                base_error = feasible[f, 0, :3] - rows[-1]["actual"][0, :3]
                window[:, 3, :3] += np.clip(
                    active * (wrist_feedback + base_error), -0.2, 0.2
                )
                drift = base_error[:2]
                approach_v = np.clip(3.0 * drift, -0.3, 0.3)
                window[:, :, :2] += (
                    np.arange(FUTURE + 1)[:, None, None] * 0.02 * approach_v
                )
            else:
                ramp = np.clip((f - grasp + 100) / 60, 0, 1)
                if walking:
                    ramp = 0.0
                else:
                    error = target[f, 3, :3] - rows[-1]["actual"][3, :3]
                    wrist_feedback = 0.85 * wrist_feedback + 0.15 * error
                base_error = feasible[f, 0, :3] - rows[-1]["actual"][0, :3]
                offset = wrist_feedback + 0.5 * base_error
                navigation_velocity = np.clip(2 * base_error[:2], -0.22, 0.22)
                if (
                    lift_frame is not None
                    and lift_frame <= f <= carry_plan["arrival_frame"]
                ):
                    # The load travels with the robot. Transition from manipulation
                    # wrist feedback to the body-relative grasp during double support.
                    ticks = min(f - lift_frame, carry_plan["arrival_frame"] - f)
                    u = np.clip(ticks / 15.0, 0.0, 1.0)
                    gain = u * u * (3.0 - 2.0 * u)
                    ramp *= 1.0 - gain
                    path_error = target[f, 0, :2] - rows[-1]["actual"][0, :2]
                    nav_gain, nav_cap = 6.0, 0.38
                    turn_start = carry_plan["turn_start"]
                    straight_start = carry_plan["straight_start"]
                    if (
                        straight_start > turn_start
                        and turn_start <= f <= straight_start
                    ):
                        # During an in-place pivot, soften planar tracking gain so
                        # sinusoidal CoM sway lag does not push the planted foot
                        # sideways across the lookahead window.
                        edge = min(f - turn_start, straight_start - f)
                        pw = np.clip(edge / 15.0, 0.0, 1.0)
                        pw = pw * pw * (3.0 - 2.0 * pw)
                        nav_gain = 6.0 - 3.0 * pw
                        nav_cap = 0.38 - 0.20 * pw
                    transit_velocity = np.clip(
                        nav_gain * path_error, -nav_cap, nav_cap
                    )
                    navigation_velocity += gain * (
                        transit_velocity - navigation_velocity
                    )
                window, joint_window = projection.window(
                    indices,
                    np.clip(offset * ramp, -0.13, 0.13),
                    navigation_velocity,
                    previous_joints=witnesses[-1][0, 7:] if witnesses else None,
                )
                witnesses.append(joint_window)
            windows.append(window)
            action = controller.act(window)
            actions.append(action.copy())
            scene.step(action, hand[f])
            f += 1
        if missed_stance:
            task_target = original
            failure = {"arrived_at_stance": walk_report["arrival"]["passed"]}
            if "pregrasp" in walk_report:
                failure["settled_before_reach"] = walk_report["pregrasp"]["passed"]
            if stance_adjustment is not None and stance_adjustment["triggered"]:
                failure[width_check] = stance_adjustment["passed"]
            audits.append({"passed": False, "checks": failure})
            break
        if carry_gate_failure is None:
            rows.append(observe(scene))
        settled_branch = None
        loaded_route = None
        if carry_plan is not None and carry_gate_failure is None:
            from .carry_metrics import measure_carry

            loaded_route = measure_carry(rows, carry_plan, stand)
        if (
            release_mode == "settled"
            and carry_gate_failure is None
            and (loaded_route is None or loaded_route["passed"])
        ):
            from .release import settle_metrics, settled_release

            settled_branch, probes = settled_release(
                scene,
                controller,
                initial_state,
                rows,
                actions,
                windows,
                witnesses,
                hand,
                grasp,
                original,
                projection,
                observe,
                measure,
                ANCHOR_TOL,
                earliest_candidate=carry_plan["arrival_frame"] if carry_plan else 0,
            )
            release_probes.append(probes)
            if settled_branch is not None:
                release, rows, actions = (
                    settled_branch.release,
                    settled_branch.rows,
                    settled_branch.actions,
                )
                windows, witnesses = settled_branch.windows, settled_branch.witnesses
                hand = settled_branch.hand
        if release_mode == "verified":
            branch, probes = verified_release(
                scene,
                controller,
                initial_state,
                rows,
                actions,
                windows,
                hand,
                grasp,
                recorded_release,
                original,
                anchors["bin"][:2],
                observe,
                measure,
                ANCHOR_TOL,
            )
            release_probes.append(probes)
            if branch is not None:
                release, rows, actions = branch
                windows = windows[: len(actions)]
                hand = hand[: len(rows)].copy()
                hand[release:, 1] = 0.0
        task_target = settled_branch.target if settled_branch is not None else original
        audit_end = len(rows) - 1 if carry_gate_failure else release
        audit, errors = measure(rows, task_target, grasp, audit_end, anchors["bin"][:2])
        if carry_gate_failure:
            audit["checks"][carry_gate_failure] = False
            # No place was attempted. Only the observed pickup error informs this retry.
            errors[1] = 0
        if loaded_route is not None:
            audit["loaded_route"] = loaded_route
            audit["checks"]["loaded_carry"] = loaded_route["passed"]
        if release_mode == "settled":
            audit["checks"]["stable_before_open"] = settled_branch is not None
        if walk_report is not None:
            audit["checks"]["arrived_at_stance"] = walk_report["arrival"]["passed"]
        audit["passed"] = all(audit["checks"].values())
        audits.append(audit)
        # An opening selected by the live stability gate gets one landing outcome.
        if audit["passed"] or attempt == rounds or settled_branch is not None:
            release = audit_end
            break
        if pickup_schedule is not None:
            # Restore the pre-dispatch plan before refining this grasp. The next
            # branch must observe its own lift and may choose a different route.
            ref, target, original, stance, hand, release, recorded_release, pending = (
                pickup_schedule
            )
            history = {
                k: carry_plan[k]
                for k in (
                    "pick_checks",
                    "clearance_checks",
                    "rise_checks",
                    "unreachable_routes",
                )
                if k in carry_plan
            }
            carry_plan.clear()
            carry_plan.update(pending, **history)
        if (
            attempt == 0
            and handoff_snapshot is not None
            and not audit["checks"]["undisturbed_before_close"]
        ):
            origin = rows[0]["milk"][:3]
            displacement = np.linalg.norm(
                np.array([r["milk"][:3] for r in rows[arrival_frame : manip_start + 1]])
                - origin,
                axis=1,
            )
            if displacement[0] <= PRECLOSE_TRAVEL_M < displacement.max():
                # The usual pre-grasp fork can already contain a displaced carton.
                # Restore the instant before reaching, then re-solve the whole-body IK.
                fork = arrival_frame + 1
                physics_fork, policy_fork, feedback_fork = handoff_snapshot
                previous_prefix = feasible[:fork].copy()
                width = float(
                    np.ptp(ReleaseGeometry(scene).carton[:, :2], axis=0).max()
                )
                start_reach = arrival_frame + (SQUAT_TICKS if staged_reach else 0)
                retract_handoff(target, start_reach, manip_start, origin[:2], width)
                handoff_recovery = {
                    "fork_frame": fork,
                    "original_max_handoff_displacement_m": float(displacement.max()),
                    "wrist_retraction_m": width,
                }
                continue
        if low_right_pick and split is not None:
            goal_at_close = target[grasp, 3, :3].copy()
            observed_error = errors[0].copy()
            observed_lift |= audit["checks"]["right_hand_lift"]
            if observed_lift:
                # Only refine a contact trajectory after it has physically lifted
                # the carton on at least one branch of this same pickup.
                errors[0] = grasp_response_error(
                    observed_error, goal_at_close, previous_grasp
                )
            previous_grasp = observed_error, goal_at_close
            if not audit["checks"]["carry_to_release"]:
                # A wrist pose reached without a held carton cannot calibrate the drop.
                errors[1] = 0.0
        compensate(target, errors, (grasp, release), fork)
        travel = audit["preclose_max_carton_displacement_m"]
        if low_right_pick and split is not None and travel > 0.003:
            # Clear a carton already nudged by the open fingers. Preserve the
            # fork's emitted preview and the object-relative contact pose itself.
            lo = max(fork + FUTURE, grasp - 40)
            u = np.linspace(0.0, 1.0, grasp - lo + 1)
            clearance = min(0.04, ANCHOR_TOL + travel)
            target[lo : grasp + 1, 3, 2] += clearance * 16 * (u * (1 - u)) ** 2

    # Open-loop verification uses the saved 29 raw actions and both hand commands.
    # Independently reconstruct actions from the saved reference packets; physics always
    # receives the original motor commands, even if the controller check differs.
    scene.restore(initial_state)
    replay = []
    controller.reset()
    action_error = 0.0
    preclose_contacts, observe_substep = preclose_contact_observer()
    foot_forces = np.zeros((len(actions), 4))
    if carry_plan is not None:
        from .carry_metrics import carry_table_forces

        table_geom = scene.model.geom("table_geom").id
        table_forces = np.zeros((*foot_forces.shape, 2))
    wrench = np.empty(6)
    pick_start = arrival_frame + 1 if walk_report is not None else 0
    joint_load = PickJointLoad(scene.model)
    spans = {}
    sole_measurements = []
    if foot_audit:
        from .foot_audit import SoleMeasurements, write_foot_frames

        sole_sensor = SoleMeasurements(scene)

    def observe_replay_contact(current_scene, substep):
        if pick_start <= f < grasp:
            joint_load.observe(current_scene.data)
        if walk_report is not None or foot_audit:
            foot_forces[f, substep] = interfoot_force(current_scene, wrench)
        if (
            carry_plan is not None
            and lift_frame is not None
            and f >= lift_frame
            and (not route_started or f < carry_plan["arrival_frame"])
        ):
            table_forces[f, substep] = carry_table_forces(
                current_scene, table_geom, wrench
            )
        if f < grasp:
            observe_substep(current_scene, substep)

    for f, action in enumerate(actions):
        replay.append(observe(scene))
        if foot_audit:
            sole_measurements.append(sole_sensor.measure(scene))
        action_error = max(
            action_error, float(np.max(abs(controller.act(windows[f]) - action)))
        )
        scene.step(action, hand[f], substep_observer=observe_replay_contact)
    replay.append(observe(scene))
    if missed_stance:
        replay_audit = {"checks": {}}
    else:
        replay_audit, _ = measure(
            replay, task_target, grasp, release, anchors["bin"][:2]
        )
    settle_report = None
    if release_mode == "settled" and not missed_stance:
        if settled_branch is not None:
            settle_report = settle_metrics(scene, replay, release)
        replay_audit["checks"]["stable_before_open"] = bool(
            settle_report and settle_report["passed"]
        )
    if walk_report is not None:
        if "pregrasp" in walk_report:
            checked = squat_readiness(
                replay, split, walk_report["pregrasp"]["commanded_drop_m"]
            )
            replay_audit["checks"]["settled_before_reach"] = checked["passed"]
            end_squat = checked["reach_start_frame"]
            walk_report["pregrasp"]["posture_at_gate"] = measured_posture(
                scene, replay[end_squat]
            )
        replay_arrival = arrival(replay[arrival_frame]["actual"][0], goal, stand)
        replay_audit["checks"]["arrived_at_stance"] = replay_arrival["passed"]
        if stance_adjustment is not None:
            if stance_adjustment["triggered"]:
                replay_audit["checks"][width_check] = step_result(
                    replay, stance_adjustment
                )["passed"]
            if not missed_stance:
                reach_start = replay[arrival_frame + 1]["actual"]
                at_close = replay[grasp]["actual"]
                delta = at_close[:, :2] - reach_start[:, :2]
                stance_adjustment["at_close_width_m"] = ankle_width(at_close)
                stance_adjustment["pelvis_lateral_travel_to_close_m"] = float(
                    delta[0] @ lateral_axis(reach_start)
                )
                stance_adjustment["ankle_xy_travel_to_close_m"] = np.linalg.norm(
                    delta[4:], axis=1
                ).tolist()
        walk_replay = replay[: arrival_frame + 1]
        gate_frames = [step["gate_frame"] for step in station_steps] + [arrival_frame]
        walk_report["station_references"] = [
            station_sample(frame, walk, windows, replay) for frame in gate_frames
        ]
        measured = np.stack([row["actual"] for row in walk_replay])
        walk_report["footfalls"] = footfall_report(
            walk,
            support,
            measured,
            np.stack([row["foot_ground_N"] for row in walk_replay]),
            goal[:2],
        )
        spans = {"approach": (0, arrival_frame)}
        if station_steps:
            spans["approach"] = (0, station_steps[0]["entry_frame"])
            for index, phase in enumerate(station_steps):
                name = (
                    "widening_step" if phase["kind"] == "width" else "station_position"
                )
                if name in spans:
                    name += f"_{index + 1}"
                spans[name] = (phase["entry_frame"], phase["final_frame"])
        if not missed_stance and near_table_end is not None:
            transfer_start = next(
                p["start"] for p in ref.segments if p["name"] == "transfer"
            )
            reach_start = arrival_frame + 1
            if "pregrasp" in walk_report:
                reach_start = walk_report["pregrasp"]["reach_start_frame"]
                spans["planted_squat"] = (arrival_frame + 1, reach_start)
            spans.update(
                pregrasp=(reach_start, grasp),
                lift=(grasp, manip_start + transfer_start),
            )
            if carry_plan is None:
                spans["near_table_transfer"] = (
                    manip_start + transfer_start,
                    manip_start + near_table_end,
                )
            else:
                wait_end = lift_frame if lift_frame is not None else len(replay) - 1
                spans["planted_lift_wait"] = (manip_start + transfer_start, wait_end)
        if carry_plan is not None:
            turn, straight, end = (
                carry_plan[k] for k in ("turn_start", "straight_start", "arrival_frame")
            )
            spans.update(
                loaded_retreat=(carry_plan["retreat_start"], carry_plan["retreat_end"]),
                loaded_rise=(
                    carry_plan.get("rise_start", turn),
                    carry_plan.get("rise_end", turn),
                ),
                loaded_turn=(turn, straight),
            )
            span_name = (
                "bin_station_hold"
                if carry_plan.get("place_from_stance")
                else "loaded_walk"
            )
            spans[span_name] = (straight, end)
        poses = np.stack([r["actual"] for r in replay])
        ground = np.stack([r["foot_ground_N"] for r in replay])
        if carry_plan is not None:
            a, b = carry_plan["retreat_start"], carry_plan["retreat_end"]
            if a < b < len(windows):
                delta = carry_plan["retreat_delta_xy_m"]
                carry_plan["retreat_motion"] = {
                    "start_frame": a,
                    "end_frame": b,
                    "emitted": retreat_motion(
                        np.stack([w[0] for w in windows[a : b + 1]]), delta
                    ),
                    "actual": retreat_motion(poses[a : b + 1], delta),
                    "end_foot_load_lr_N": ground[b].tolist(),
                }
        if not missed_stance and settled_branch is not None:
            place_start = manip_start + next(
                p["start"] for p in ref.segments if p["name"] == "place"
            )
            if place_start < release < len(windows):
                walk_report["place_wrist_motion"] = {
                    "start_frame": place_start,
                    "open_frame": release,
                    "emitted": wrist_motion(
                        np.stack([w[0, 3] for w in windows[place_start : release + 1]])
                    ),
                    "actual": wrist_motion(poses[place_start : release + 1, 3]),
                }
        walk_report["foot_alignment"] = {
            name: foot_alignment(poses, ground, foot_forces, a, b)
            for name, (a, b) in spans.items()
            if a < b < len(replay)
        }
        knee_addresses = [
            scene.model.joint(f"{side}_knee_joint").qposadr.item()
            for side in ("left", "right")
        ]
        gait_phases = {"approach"}
        if not missed_stance and carry_gate_failure is None:
            gait_phases.update(("loaded_retreat", "loaded_turn", "loaded_walk"))
        walk_report["gait_posture"] = {
            name: gait_posture(
                target[a:b], feasible[a:b], windows[a:b], replay[a:b], knee_addresses
            )
            for name, (a, b) in spans.items()
            if name in gait_phases and a < b <= len(windows)
        }
        if foot_forces.size:
            peak_frame, substep = np.unravel_index(
                foot_forces.argmax(), foot_forces.shape
            )
            walk_report["interfoot_contact_200hz"] = {
                "peak_N": float(foot_forces[peak_frame, substep]),
                "peak_action_frame": int(peak_frame) if foot_forces.any() else None,
                "peak_substep_0_based": int(substep) if foot_forces.any() else None,
                "substeps_above_1N": int((foot_forces > 1).sum()),
            }
        if (
            carry_plan is not None
            and not missed_stance
            and carry_gate_failure is None
            and end < len(replay)
            and not carry_plan.get("place_from_stance")
        ):
            segment = slice(straight, end + 1)
            carry_plan["straight_footfalls"] = footfall_report(
                target[segment],
                stance[segment],
                poses[segment],
                ground[segment],
                np.asarray(carry_plan["goal_xyyaw"][:2]),
                frame_offset=straight,
            )
        pelvis = measured[:, 0]
        roll = rotation(pelvis[:, 3:]).as_euler("xyz", degrees=True)[:, 0]
        walk_report["roll_peak_to_peak_whole_walk_deg"] = float(np.ptp(roll))
        walk_report["actual_root_xy_path_length_m"] = float(
            np.linalg.norm(np.diff(pelvis[:, :2], axis=0), axis=1).sum()
        )
        walk_report["min_walking_pelvis_height_m"] = float(pelvis[:, 2].min())
        if arrival_frame >= 150:
            walk_report["roll_peak_to_peak_1_to_3_s_deg"] = float(np.ptp(roll[50:151]))
        if walk_report.get("carry") is not None:
            from .carry_metrics import measure_carry

            route = walk_report["carry"]
            if missed_stance or carry_gate_failure:
                reasons = {
                    "ready_to_carry": "pickup gate",
                    "stable_loaded_stance": "unstable after loaded rise",
                    "held_while_rising": "lost loaded clearance during rise",
                    "carry_route_reachable": "unreachable carry route",
                }
                finished = len(replay) - 1
                carry_result = {
                    "status": "stopped_before_navigation"
                    if lift_frame is not None
                    else "not_started",
                    "reason": "station gate"
                    if missed_stance
                    else reasons[carry_gate_failure],
                    "samples": finished - lift_frame + 1
                    if lift_frame is not None
                    else 0,
                }
                if carry_gate_failure:
                    replay_audit["checks"][carry_gate_failure] = False
            else:
                finished = route["arrival_frame"]
                carry_result = measure_carry(replay, route, stand)
                replay_audit["checks"]["loaded_carry"] = carry_result["passed"]
                if route["rise_end"] > route["rise_start"]:
                    from .carry import rise_readiness

                    achieved = rise_readiness(replay[: route["rise_end"] + 1])
                    carry_result["rise_readiness"] = achieved
                    replay_audit["checks"]["stable_loaded_stance"] = achieved["passed"]
            route["measured"] = carry_result
            if lift_frame is not None:
                loads = table_forces[lift_frame:finished]
                for channel, label in enumerate(("robot", "carton")):
                    load = loads[..., channel]
                    carry_result[f"peak_{label}_table_200hz_N"] = float(
                        load.max(initial=0)
                    )
                    carry_result[f"{label}_table_substeps_above_1N"] = int(
                        (load > 1).sum()
                    )
                replay_audit["checks"]["carry_clear_of_table"] = (
                    carry_result.get("robot_table_samples_above_1N", 0) == 0
                    and carry_result["robot_table_substeps_above_1N"] == 0
                    and carry_result["carton_table_substeps_above_1N"] == 0
                )
    replay_audit["passed"] = all(replay_audit["checks"].values())
    replay_audit["preclose_hand_carton_contact_200hz"] = preclose_contacts
    if not missed_stance:
        replay_audit["posture_at_close"] = grasp_posture(
            scene, replay[grasp], task_target[grasp]
        )
        if joint_load.torques:
            replay_audit["pick_joint_load"] = joint_load.report(pick_start, grasp)
    differences = {
        k: float(
            max(np.max(abs(a[k] - b[k])) for a, b in zip(rows, replay, strict=True))
        )
        for k in ("qpos", "qvel", "forces")
    }
    differences["action_from_ref_window"] = action_error
    deterministic = bool(
        action_error <= 1e-6
        and differences["qpos"] <= 1e-7
        and differences["qvel"] <= 1e-6
        and differences["forces"] <= 1e-4
    )
    accepted = bool(audits[-1]["passed"] and replay_audit["passed"] and deterministic)
    certificate = (
        verify_fk_packets(ik, windows, witnesses[: len(actions)]) if witnesses else None
    )
    if certificate is not None:
        accepted = accepted and certificate["passed"]
    summary = {
        "reference_certificate": certificate,
        "skill_name": skill["skill_name"],
        "task": skill["source"]["task"],
        "source_episode": skill["source"]["episode_index"],
        "instruction": skill["source"]["instruction"],
        "skill_sha256": hashlib.sha256(
            json.dumps(skill, sort_keys=True).encode()
        ).hexdigest(),
        "table_size": initial["scene"]["table_size"],
        "layout": layout,
        "seed": seed,
        "frames": len(actions),
        "hz": 50,
        "planner": planner,
        "release_mode": release_mode,
        "walk": walk_report,
        "handoff_recovery": handoff_recovery,
        "settled_release": settle_report,
        "hold_frame": settled_branch.hold_frame if settled_branch is not None else None,
        "source_release_frame": source_open,
        "scheduled_release_frame": recorded_release,
        "release_probes": release_probes,
        "close_frame": None if missed_stance else grasp,
        "release_frame": release
        if not missed_stance
        and (release_mode != "settled" or settled_branch is not None)
        else None,
        "rollback_frame": fork if physics_fork is not None else None,
        "checks": audits,
        "replay": replay_audit,
        "replay_max_abs": differences,
        "deterministic": deterministic,
        "accepted": accepted,
        "anchor_tolerance_m": ANCHOR_TOL,
        "anchor_tolerance_applies_to": "grasp",
        "force_groups": CONTACT_CHANNELS,
        "task_contact_columns": CONTACT_KEYS,
        "anchors": {k: v.tolist() for k, v in anchors.items()},
        "onnx_sha256": hashlib.sha256(Path(onnx).read_bytes()).hexdigest(),
    }
    if spawn_provenance is not None:
        summary["spawn_stance"] = spawn_provenance
    summary["trajectory_file"] = (
        ("clean.npz" if accepted else "rejected.npz") if save_trajectory else None
    )
    if foot_audit:
        filename = "foot_frames.csv.gz"
        nominal_end = min(
            len(target), settled_branch.hold_frame if settled_branch else len(actions)
        )
        write_foot_frames(
            out / filename,
            target,
            stance,
            windows,
            replay,
            foot_forces,
            sole_measurements,
            spans,
            nominal_end,
        )
        summary["foot_audit_file"] = filename
    if save_trajectory:
        if settled_branch is None:
            export_target, export_fk, export_q = (
                a[: len(rows)] for a in (target, feasible, ik_state)
            )
        else:
            # For a newly generated settle/hold phase, store its actual commanded IK
            # solution. The terminal reference repeats the last commanded lookahead.
            cut = settled_branch.hold_frame
            tail = [w[0] for w in windows[cut:]] + [windows[-1][1]]
            qtail = [w[0] for w in witnesses[cut:]] + [witnesses[-1][1]]
            export_fk = np.concatenate((feasible[:cut], tail))
            export_q = np.concatenate((ik_state[:cut], qtail))
            export_target = np.concatenate((target[:cut], task_target[cut : len(rows)]))
        sparse5_goals = encode_windows(windows)
        record = {k: np.array([r[k] for r in replay]) for k in replay[0]}
        np.savez_compressed(
            out / summary["trajectory_file"],
            **record,
            physics_initial=initial_state,
            **(
                {
                    "physics_fork": physics_fork,
                    "fork_history": policy_fork[0],
                    "fork_orientations": policy_fork[1],
                    "fork_previous_action": policy_fork[2],
                    "fork_fresh": policy_fork[3],
                    "fork_wrist_filter": feedback_fork,
                }
                if policy_fork is not None
                else {}
            ),
            time=np.arange(len(rows)) * 0.02,
            target_world=task_target[: len(rows)],
            corrected_world=export_target,
            fk_world=export_fk,
            ik_root_joint=export_q,
            action=np.array(actions),
            hand=hand[: len(actions)],
            **(
                {"ref_qpos_window": np.array(witnesses[: len(actions)])}
                if witnesses
                else {}
            ),
            ref_window=np.array(windows),
            sparse5_goal=sparse5_goals,
            label53=np.c_[sparse5_goals[:, 0], hand[: len(actions)]].astype(np.float32),
        )
    (out / "report.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    if video:
        from .review import render_rollout

        render_rollout(scene, replay, accepted, out / "replay.mp4", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", type=Path, required=True)
    p.add_argument("--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx"))
    p.add_argument("--assets", type=Path, default=Path("data/humano_a3"))
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument(
        "--seed",
        type=int,
        help="enable randomized placement and transition augmentation",
    )
    p.add_argument(
        "--rounds",
        type=int,
        choices=range(4),
        default=3,
        help="corrections after baseline",
    )
    p.add_argument(
        "--planner",
        choices=("legacy", "whole_body", "footsteps", "planar"),
        default="planar",
    )
    p.add_argument(
        "--release-mode", choices=("settled", "verified", "recorded"), default="settled"
    )
    p.add_argument(
        "--save-trajectory",
        action="store_true",
        help="also export the full NPZ for training or diagnosis",
    )
    p.add_argument(
        "--foot-audit",
        action="store_true",
        help="write frame-aligned foot references, ground loads, sole clearance, slip and four physics contact samples per action",
    )
    p.add_argument(
        "--video",
        action="store_true",
        help="render an overview and ego review from memory",
    )
    p.add_argument(
        "--start-setback",
        type=float,
        default=0.0,
        metavar="M",
        help="extra spawn distance away from the nearest tabletop edge, metres",
    )
    p.add_argument(
        "--table-height",
        type=float,
        metavar="M",
        help="absolute tabletop height above floor, metres",
    )
    p.add_argument(
        "--spawn-stance",
        type=Path,
        metavar="SKILL_JSON",
        help="planar walk initialization from this skill's standing pose and velocities",
    )
    p.add_argument(
        "--no-measured-handoff",
        action="store_false",
        dest="measured_handoff",
        help="use the planned walking endpoint for comparison instead of registering at arrival",
    )
    p.add_argument(
        "--bin-xy",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="floor bin centre, world XY in metres; insert a loaded turn and walk before placing",
    )
    p.add_argument(
        "--milk-offset-xy",
        type=float,
        nargs=2,
        metavar=("DEPTH", "LATERAL"),
        help="carton displacement from the demonstration in table-frame metres (+X deeper, +Y left in A-3); overrides seeded carton jitter",
    )
    args = p.parse_args()
    result = collect(
        json.loads(args.skill.read_text()),
        args.onnx,
        args.assets,
        args.out,
        args.seed,
        args.rounds,
        planner=args.planner,
        release_mode=args.release_mode,
        save_trajectory=args.save_trajectory,
        foot_audit=args.foot_audit,
        video=args.video,
        start_setback=args.start_setback,
        table_height=args.table_height,
        spawn_stance=args.spawn_stance,
        measured_handoff=args.measured_handoff,
        bin_xy=args.bin_xy,
        milk_offset_xy=args.milk_offset_xy,
    )
    print(
        json.dumps(
            {k: result[k] for k in ("accepted", "deterministic", "replay")}, indent=2
        )
    )
    raise SystemExit(0 if result["accepted"] else 2)


if __name__ == "__main__":
    main()
