"""Fork a held-carton rollout to verify release over the bin and stop after settling."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from .skill import _quintic

LOADED_LIFT_M = 0.045


def verified_release(
    scene,
    controller,
    initial_state,
    rows,
    actions,
    windows,
    hand,
    grasp,
    recorded,
    target,
    bin_xy,
    observe,
    measure,
    tolerance,
):
    """Return a shortened, physically executed trajectory, or keep the recorded release.

    Each probe uses the same planned body references for its short settling interval.
    The controller receives the new post-release observations. A failed probe restores
    both the MuJoCo integration state and the controller's history before continuing.
    """
    milk = np.array([r["milk"][:3] for r in rows])
    contact = np.array([r["task_contact"] for r in rows])
    wrist = np.array([r["actual"][3, :3] for r in rows])
    had_lift = np.maximum.accumulate(
        (milk[:, 2] > milk[0, 2] + LOADED_LIFT_M)
        & (contact[:, 1] > 0.05)
        & (contact[:, 2] < 0.05)
        & (np.arange(len(rows)) >= grasp)
    )
    aligned = np.max(np.abs(milk[:, :2] - bin_xy), axis=1) <= 0.12
    eligible = had_lift & aligned & (contact[:, 1] > 0.05)
    candidates = np.flatnonzero(eligible & (np.arange(len(rows)) < recorded))
    attempts = []
    if (
        not len(candidates)
        or np.linalg.norm(wrist[grasp] - target[grasp, 3, :3]) > tolerance
    ):
        return None, attempts

    end_state, end_history = scene.snapshot(), controller.snapshot()
    scene.restore(initial_state)
    controller.reset()
    cursor = 0
    last_probe = -5
    for f in candidates:
        if f - last_probe < 5:
            continue
        f = int(f)
        for i in range(cursor, f):
            controller.act(windows[i])  # advance the saved observation/action history
            scene.step(actions[i], hand[i])
        cursor = last_probe = f
        state, history = scene.snapshot(), controller.snapshot()
        branch_rows, branch_actions = [], []
        # One second covers free fall, impact and a ten-tick stable-contact test.
        for i in range(f, min(f + 50, len(actions))):
            branch_rows.append(observe(scene))
            action = controller.act(windows[i])
            branch_actions.append(action)
            scene.step(action, [hand[i, 0], 0.0])
        branch_rows.append(observe(scene))
        trial = rows[:f] + branch_rows
        audit, _ = measure(trial, target, grasp, f, bin_xy)
        attempts.append(
            {
                "frame": f,
                "passed": audit["passed"],
                "failed_checks": [key for key, ok in audit["checks"].items() if not ok],
            }
        )
        if audit["passed"]:
            return (f, trial, actions[:f] + branch_actions), attempts
        scene.restore(state)
        controller.restore(history)
    scene.restore(end_state)
    controller.restore(end_history)
    return None, attempts


# A-3 uses one small carton and a circular bin. All velocities are measured at 50 Hz.
DWELL_STEPS = 20
PARK_ENTRY_STEPS = 20
CLEARANCE_GOALS = (0.12, 0.17)
OPEN_STEPS = 12
OPEN_CONTACT_CHECK_STEPS = OPEN_STEPS + 6
WITHDRAW_STEPS = 20
MIN_DROP_MARGIN_M = 0.005
# Observe the same two seconds after every opening, including bounces inside the bin.
LANDING_STEPS = 100
CLEARANCE_RANGE = (0.07, 0.22)
SPEED_LIMITS = {
    "milk_speed_mps": 0.055,
    "wrist_speed_mps": 0.055,
    "pelvis_speed_mps": 0.045,
    "ankle_speed_mps": 0.035,
    "milk_angular_radps": 0.35,
    "wrist_angular_radps": 0.35,
    "pelvis_angular_radps": 0.25,
}


def _collision_box(model, body):
    vertices = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != model.body(body).id:
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        points = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        rot = Rotation.from_quat(model.geom_quat[geom], scalar_first=True)
        vertices.append(rot.apply(points) + model.geom_pos[geom])
    cloud = np.concatenate(vertices)
    return np.array(
        list(product(*zip(cloud.min(axis=0), cloud.max(axis=0), strict=True)))
    )


class ReleaseGeometry:
    def __init__(self, scene):
        self.downward_gravity = -float(scene.model.opt.gravity[2])
        if self.downward_gravity <= 0:
            raise ValueError("A-3 needs downward gravity to drop the carton")
        self.carton = _collision_box(scene.model, "milk")
        self.carton_center = self.carton.mean(axis=0)
        box = _collision_box(scene.model, "bin")
        bin_pose = scene.anchors()["bin"]
        rot = Rotation.from_quat(bin_pose[3:], scalar_first=True)
        box = rot.apply(box) + bin_pose[:3]
        self.rim_z = float(box[:, 2].max())
        self.floor_z = float(box[:, 2].min())
        self.center_xy = (box[:, :2].max(axis=0) + box[:, :2].min(axis=0)) / 2
        self.interior_point = np.r_[self.center_xy, (self.rim_z + self.floor_z) / 2]
        # Inset the bin's outer hull to exclude its wall and give clearance at the rim.
        self.radius = float(np.ptp(box[:, :2], axis=0).min() / 2 - 0.024)

    def contains_center(self, point):
        return (
            self.floor_z < point[2] < self.rim_z
            and np.linalg.norm(point[:2] - self.center_xy) < self.radius
        )

    def supports_from_inside(self, pos, normal_on_carton, carton_center_z):
        # An inside wall or the bucket floor pushes toward its interior. A carton
        # balanced across the lip has support at the rim, above an inserted centre.
        return (
            pos[2] < carton_center_z
            and normal_on_carton @ (self.interior_point - pos) > 0
        )

    def carton_bounds(self, poses):
        poses = np.atleast_2d(poses)
        rot = Rotation.from_quat(poses[:, 3:], scalar_first=True).as_matrix()
        corners = self.carton @ rot.transpose(0, 2, 1) + poses[:, None, :3]
        center = corners.mean(axis=1)
        bottom = corners[:, :, 2].min(axis=1)
        radial_edge = np.linalg.norm(corners[:, :, :2] - self.center_xy, axis=-1).max(
            axis=1
        )
        return center, bottom, radial_edge


def _angular_speeds(quats):
    rot = Rotation.from_quat(quats, scalar_first=True)
    return (rot[1:] * rot[:-1].inv()).magnitude() * 50


def settle_metrics(scene, rows, release, *, geometry=None):
    """Evaluate the entire held interval ending at the pre-action opening state."""
    if release < DWELL_STEPS or release >= len(rows):
        return {"passed": False, "reason": "missing pre-open dwell interval"}
    g = geometry or ReleaseGeometry(scene)
    trace = rows[release - DWELL_STEPS : release + 1]
    milk = np.array([r["milk"] for r in trace])
    poses = np.array([r["actual"] for r in trace])
    contact = np.array([r["task_contact"] for r in trace])
    center, bottom, edge = g.carton_bounds(milk)
    clearance = bottom - g.rim_z
    # Estimate the radial drift during a free fall to the rim from the most
    # recent 100 ms. The edge radius includes translation and carton rotation.
    flight_time = np.sqrt(2 * max(0.0, clearance[-1]) / g.downward_gravity)
    radial_speed = (edge[-1] - edge[-6]) / 0.10
    available = g.radius - edge[-6:].max()
    required = MIN_DROP_MARGIN_M + max(0.0, radial_speed) * flight_time
    values = {}
    for name, xyz, quat in (
        ("milk", center, milk[:, 3:]),
        ("wrist", poses[:, 3, :3], poses[:, 3, 3:]),
        ("pelvis", poses[:, 0, :3], poses[:, 0, 3:]),
    ):
        values[f"{name}_speed_mps"] = float(
            np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() * 50
        )
        values[f"{name}_angular_radps"] = float(_angular_speeds(quat).max())
    values["ankle_speed_mps"] = float(
        np.linalg.norm(np.diff(poses[:, 4:, :3], axis=0), axis=-1).max() * 50
    )
    upright = 1 - 2 * np.sum(poses[:, 0, 4:6] ** 2, axis=1)
    geometric = (
        clearance.min() >= CLEARANCE_RANGE[0]
        and clearance.max() <= CLEARANCE_RANGE[1]
        and edge.max() <= g.radius
    )
    continuous_hold = np.all(contact[:, 1] > 0.05) and np.all(contact[:, 2:4] < 0.05)
    checks = {
        "over_opening": bool(geometric),
        "drop_margin": bool(available >= required),
        "held_clear": bool(continuous_hold),
        "upright": bool(upright.min() > 0.4 and poses[:, 0, 2].min() > 0.34),
        "slow": all(values[k] <= v for k, v in SPEED_LIMITS.items()),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        **values,
        "duration_s": DWELL_STEPS / 50,
        "clearance_min_m": float(clearance.min()),
        "clearance_max_m": float(clearance.max()),
        "rim_z_m": g.rim_z,
        "carton_bottom_z_at_open_m": float(bottom[-1]),
        "carton_edge_radius_max_m": float(edge.max()),
        "drop_margin": {
            "available_m": float(available),
            "required_m": float(required),
            "estimated_flight_to_rim_s": float(flight_time),
            "edge_radial_velocity_mps": float(radial_speed),
        },
        "usable_bin_radius_m": g.radius,
        "speed_limits": SPEED_LIMITS,
        "clearance_limits_m": list(CLEARANCE_RANGE),
    }


def _supported_carton_withdrawal(geometry, post_open):
    """Pull the open fingers from under a carton that has stayed on the hand."""
    if any(
        row["task_contact"][1] <= 0.05 or row["task_contact"][3] >= 0.05
        for row in post_open
    ):
        return None
    first, last = post_open[0], post_open[-1]
    center, bottom, _ = geometry.carton_bounds([first["milk"], last["milk"]])
    if bottom[0] - bottom[-1] >= 0.025:
        return None
    outward = last["actual"][3, :2] - center[-1, :2]
    distance = np.linalg.norm(outward)
    if distance < 1e-6:
        return None
    return np.r_[0.10 * outward / distance, -0.07]


@dataclass
class SettledBranch:
    release: int
    hold_frame: int
    rows: list
    actions: list
    windows: list
    witnesses: list
    hand: np.ndarray
    target: np.ndarray


def _parking_candidates(held_near_bin, bottom_above_rim):
    """Prefer the lower parking height. Try the higher pose only before opening."""
    for clearance in CLEARANCE_GOALS:
        near_height = np.abs(bottom_above_rim - clearance) <= 0.11
        next_frame = 0
        for index in np.flatnonzero(held_near_bin & near_height):
            if index >= next_frame:
                yield clearance, int(index)
                next_frame = index + 20


def _park_wrist_offset(projection, frame, wrist_offset):
    """Preserve XY centering authority when vertical parking reach saturates local IK."""
    offset = np.clip(wrist_offset, -0.22, 0.22)
    maps = getattr(projection, "maps", None)
    if not isinstance(maps, np.ndarray):
        return offset
    # Only intervene when the full offset strongly saturates FeasibleReference's
    # 0.65 rad joint-step clamp (> 1.0 rad). Reachable low-table postures stay
    # untouched; singular tall-standing postures cap Z so XY centering keeps authority.
    if np.max(abs((maps[frame] @ offset)[6:])) <= 1.0:
        return offset
    offset = offset.copy()
    offset[2] = np.clip(offset[2], -0.06, 0.06)
    return offset


def settled_release(
    scene,
    controller,
    initial_state,
    rows,
    actions,
    windows,
    witnesses,
    hand,
    grasp,
    target,
    projection,
    observe,
    measure,
    tolerance,
    *,
    earliest_candidate=0,
):
    """Physically approach a bin-relative parking pose, hold while loaded, then open."""
    geometry = ReleaseGeometry(scene)
    milk = np.array([row["milk"] for row in rows])
    center, bottom, _ = geometry.carton_bounds(milk)
    contact = np.array([row["task_contact"] for row in rows])
    lifted = np.maximum.accumulate(
        (milk[:, 2] > milk[0, 2] + LOADED_LIFT_M)
        & (contact[:, 1] > 0.05)
        & (contact[:, 2] < 0.05)
        & (np.arange(len(rows)) >= grasp)
    )
    approach = np.linalg.norm(center[:-1, :2] - geometry.center_xy, axis=1) < 0.11
    eligible = lifted[:-1] & approach & (contact[:-1, 1] > 0.05)
    eligible[:earliest_candidate] = False
    candidates = list(_parking_candidates(eligible, bottom[:-1] - geometry.rim_z))
    attempts = []
    if (
        not len(candidates)
        or np.linalg.norm(rows[grasp]["actual"][3, :3] - target[grasp, 3, :3])
        > tolerance
    ):
        return None, attempts

    end_state, end_history = scene.snapshot(), controller.snapshot()
    scene.restore(initial_state)
    controller.reset()
    cursor = 0
    for clearance, f in candidates:
        if f < cursor:
            scene.restore(initial_state)
            controller.reset()
            cursor = 0
        for i in range(cursor, f):
            controller.act(windows[i])
            scene.step(actions[i], hand[i])
        cursor = f
        state, history = scene.snapshot(), controller.snapshot()
        # Determine the wrist setpoint once from the measured rigid grasp and the fixed bin.
        # No part of this goal is fitted to the wrist state later used for release acceptance.
        entry = rows[f]["actual"][3, :3]
        goal = (
            entry
            + np.r_[
                geometry.center_xy - center[f, :2],
                geometry.rim_z + clearance - bottom[f],
            ]
        )
        trial_rows, trial_actions, trial_windows, trial_q, trial_hand, trial_target = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        correction = np.zeros(3)
        open_at = None
        withdraw_offset = None
        first_deferred = None
        previous_joints = witnesses[f - 1][0, 7:] if f else None
        dwell = {"passed": False}
        best_stable = None
        max_hold_steps = 130
        for k in range(max_hold_steps + LANDING_STEPS + 1):
            row = observe(scene)
            trial_rows.append(row)
            u = np.clip(k / 40, 0.0, 1.0)
            blend = u**3 * (10 + u * (-15 + 6 * u))
            anchor = entry + blend * (goal - entry)
            if open_at is not None:
                since_check = k - open_at - OPEN_CONTACT_CHECK_STEPS
                if since_check == 0:
                    withdraw_offset = _supported_carton_withdrawal(
                        geometry, trial_rows[open_at:]
                    )
                if withdraw_offset is not None:
                    anchor += (
                        _quintic(min(1.0, since_check / WITHDRAW_STEPS))
                        * withdraw_offset
                    )
            desired = target[f].copy()
            desired[3, :3] = anchor
            trial_target.append(desired)
            err = anchor - row["actual"][3, :3]
            if open_at is None and k >= 40 + DWELL_STEPS:
                dwell = settle_metrics(scene, trial_rows, k, geometry=geometry)
                if first_deferred is None and [
                    key for key, ok in dwell["checks"].items() if not ok
                ] == ["drop_margin"]:
                    first_deferred = {"frame": f + k, **dwell["drop_margin"]}
                    # The held carton has settled too close to the rim. Try
                    # the next parking pose before committing an opening.
                    break
                if dwell["passed"]:
                    residual = float(np.linalg.norm(err))
                    # Open on the object's first stable, clear pose over the
                    # aperture. Keep the wrist residual as a tracking diagnostic.
                    best_stable = {"probe_tick": k, "wrist_error_m": residual}
                    open_at = k
            if (open_at is not None and k == open_at + LANDING_STEPS) or (
                open_at is None and k == max_hold_steps
            ):
                break
            # Follow a smooth bin-relative setpoint with bounded integral tracking bias.
            correction = np.clip(correction + 0.04 * err, -0.07, 0.07)
            wrist_offset = anchor - target[f, 3, :3] + 0.9 * err + correction
            base_error = target[f, 0, :2] - row["actual"][0, :2]
            idx = np.full(controller.future + 1, f)
            # The previous moving packet already told the policy where the arm
            # would go next. Honor its overlapping preview and extend its last
            # pose, then ease into the new parking reference before recomputing FK.
            previous_forecast = None
            if f and k < PARK_ENTRY_STEPS:
                ticks = np.minimum(k + 1 + np.arange(len(idx)), controller.future)
                previous_forecast = witnesses[f - 1][ticks]
            window, q = projection.window(
                idx,
                _park_wrist_offset(projection, f, wrist_offset),
                np.clip(2 * base_error, -0.18, 0.18),
                previous_joints=previous_joints,
                previous_forecast=previous_forecast,
                blend=_quintic(min(1.0, k / PARK_ENTRY_STEPS)),
            )
            previous_joints = q[0, 7:]
            trial_windows.append(window)
            trial_q.append(q)
            motors = controller.act(window)
            trial_actions.append(motors.copy())
            closure = (
                1.0
                if open_at is None
                else max(0.0, 1.0 - (k - open_at + 1) / OPEN_STEPS)
            )
            fingers = np.array([hand[f, 0], closure])
            trial_hand.append(fingers)
            scene.step(motors, fingers)
        diag = {
            "hold_frame": f,
            "entry_preview_wrist_jump_m": float(
                np.linalg.norm(
                    windows[f - 1][1:, 3, :3] - trial_windows[0][:-1, 3, :3], axis=1
                ).max()
            )
            if f
            else None,
            "target_bottom_above_rim_m": clearance,
            "wrist_goal_xyz": goal.tolist(),
            "first_deferred_for_drop_margin": first_deferred,
            "open_hand_withdrawal": {
                "triggered": withdraw_offset is not None,
                "frame": f + open_at + OPEN_CONTACT_CHECK_STEPS
                if withdraw_offset is not None
                else None,
                "wrist_goal_xyz": (goal + withdraw_offset).tolist()
                if withdraw_offset is not None
                else None,
            },
            "dwell": dwell,
            "stable_decisions": int(open_at is not None),
            "best_stable_decision": best_stable,
            "wrist_error_m": float(
                np.linalg.norm(goal - trial_rows[-1]["actual"][3, :3])
            ),
            "passed": False,
            "failed_checks": ["stable_hold"],
        }
        if open_at is not None:
            release = f + open_at
            trajectory = rows[:f] + trial_rows
            corrected = np.concatenate((target[:f], trial_target))
            audit, _ = measure(
                trajectory, corrected, grasp, release, scene.anchors()["bin"][:2]
            )
            diag.update(
                frame=release,
                hand_open_duration_s=OPEN_STEPS / 50,
                post_open_observation_s=LANDING_STEPS / 50,
                final_milk_xyz=trajectory[-1]["milk"][:3].tolist(),
                final_milk_right_N=float(trajectory[-1]["task_contact"][1]),
                final_bin_N=float(trajectory[-1]["task_contact"][3]),
                first_free_after_open=next(
                    (
                        k
                        for k, row in enumerate(trial_rows[open_at:])
                        if row["task_contact"][1] <= 0.05
                    ),
                    None,
                ),
                post_open_max_xy_m=float(
                    np.max(
                        np.linalg.norm(
                            np.asarray([r["milk"][:2] for r in trial_rows[open_at:]])
                            - geometry.center_xy,
                            axis=1,
                        )
                    )
                ),
                passed=audit["passed"],
                wrist_error_m=audit["release_wrist_error_m"],
                failed_checks=[k for k, v in audit["checks"].items() if not v],
            )
            attempts.append(diag)
            # The gate makes the opening decision using only past and present states.
            # Its first commanded opening is final, including a failed landing.
            return SettledBranch(
                release,
                f,
                trajectory,
                actions[:f] + trial_actions,
                windows[:f] + trial_windows,
                witnesses[:f] + trial_q,
                np.concatenate((hand[:f], trial_hand, [trial_hand[-1]])),
                corrected,
            ), attempts
        else:
            attempts.append(diag)
        scene.restore(state)
        controller.restore(history)
    scene.restore(end_state)
    controller.restore(end_history)
    return None, attempts
