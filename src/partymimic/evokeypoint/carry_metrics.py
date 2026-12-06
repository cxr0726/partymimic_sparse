"""Check an executed, loaded turn and straight walk using the physics replay."""

import mujoco as mj
import numpy as np

from .gait_metrics import _touchdowns
from .ik import rotation
from .walking import arrival


def carry_table_forces(scene, table_geom, wrench):
    """Measure robot and carried-carton contact with the tabletop separately."""
    robot, carton = 0.0, 0.0
    for i, contact in enumerate(scene.data.contact):
        if table_geom == contact.geom1:
            other = contact.geom2
        elif table_geom == contact.geom2:
            other = contact.geom1
        else:
            continue
        part, name = scene.geom_part[other]
        if part < 0 and name != "milk":
            continue
        mj.mj_contactForce(scene.model, scene.data, i, wrench)
        normal = max(0.0, wrench[0])
        if part >= 0:
            robot += normal
        else:
            carton += normal
    return robot, carton


def measure_carry(rows, route, stand):
    turn, straight, last = (
        route[key] for key in ("turn_start", "straight_start", "arrival_frame")
    )
    first = route.get("dispatch_frame", route.get("retreat_start", turn))
    if not 0 <= first <= turn <= straight < last < len(rows):
        return {"passed": False, "reason": "incomplete carry interval"}
    goal = np.asarray(route["goal_xyyaw"])
    trace = rows[first : last + 1]
    actual = np.stack([r["actual"] for r in trace])
    pelvis = actual[:, 0]
    milk = np.stack([r["milk"][:3] for r in trace])
    contact = np.stack([r["task_contact"] for r in trace])
    wrists = actual[:, 3]
    grasp_local = rotation(wrists[:, 3:]).inv().apply(milk - wrists[:, :3])
    angles = rotation(pelvis[:, 3:]).as_euler("xyz")
    yaw = np.unwrap(angles[:, 2])
    split = straight - first
    target_yaw_error = np.rad2deg(
        np.arctan2(np.sin(yaw[split] - goal[2]), np.cos(yaw[split] - goal[2]))
    )
    forward = np.array([np.cos(goal[2]), np.sin(goal[2])])
    line = pelvis[split:, :2] - pelvis[split, :2]
    endpoint = arrival(pelvis[-1], goal, stand)
    pivot = turn - first
    turn_drift = float(np.linalg.norm(pelvis[split, :2] - pelvis[pivot, :2]))
    turning = slice(pivot, split + 1)
    delta_yaw = np.diff(yaw[turning])
    turn_sign = np.sign(route.get("turn_rad", yaw[split] - yaw[pivot]))
    pivot_radius = np.linalg.norm(pelvis[turning, :2] - pelvis[pivot, :2], axis=1)
    travel = float(line[-1] @ forward)
    # Both ends of a leg may lie anywhere inside their stance tolerance.
    leg_slack = 2 * stand["xy_tol"]
    feet = np.stack([r["foot_ground_N"] for r in trace])
    table_load = np.array([r["robot_table_N"] for r in trace])
    checks = {
        "turned_to_route": abs(float(target_yaw_error)) <= stand["yaw_tol_deg"],
        "turned_near_start": turn_drift <= leg_slack,
        "reached_bin_stance": endpoint["passed"],
        "held_off_supports": bool(
            (contact[:, 1] > 0.05).all() and (contact[:, 2:4] < 0.05).all()
        ),
    }
    if route.get("place_from_stance", False):
        checks["stayed_at_bin_stance"] = (
            float(np.linalg.norm(line, axis=1).max()) <= stand["xy_tol"]
        )
    else:
        checks["advanced_after_turn"] = (
            travel > 0 and travel >= route["distance_m"] - leg_slack
        )
    retreat = {}
    backed = route.get("retreat_end", turn) - first
    withdrawing = route.get("retreat_start", turn) - first
    if backed > withdrawing:
        displacement = np.asarray(route["retreat_delta_xy_m"])
        distance = float(np.linalg.norm(displacement))
        progress = float(
            (pelvis[backed, :2] - pelvis[withdrawing, :2]) @ (displacement / distance)
        )
        checks["retreated_before_turn"] = progress >= distance - stand["xy_tol"]
        retreat = {
            "retreat_planned_m": distance,
            "retreat_travel_m": progress,
            "retreat_peak_robot_table_N": float(
                table_load[withdrawing : backed + 1].max()
            ),
            "turn_peak_robot_table_N": float(table_load[pivot : split + 1].max()),
        }
    if withdrawing > 0:
        retreat["rise_pelvis_gain_m"] = float(pelvis[withdrawing, 2] - pelvis[0, 2])
        retreat["rise_pelvis_xy_drift_m"] = float(
            np.linalg.norm(pelvis[withdrawing, :2] - pelvis[0, :2])
        )
        retreat["rise_wrist_gain_m"] = float(wrists[withdrawing, 2] - wrists[0, 2])
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "turn_deg": float(np.rad2deg(yaw[split] - yaw[pivot])),
        "turn_pelvis_roll_peak_to_peak_deg": float(
            np.rad2deg(np.ptp(angles[turning, 0]))
        ),
        "turn_pelvis_pitch_peak_to_peak_deg": float(
            np.rad2deg(np.ptp(angles[turning, 1]))
        ),
        "turn_counter_yaw_travel_deg": float(
            np.rad2deg(np.maximum(0, -turn_sign * delta_yaw).sum())
        ),
        "turn_max_displacement_from_pivot_m": float(pivot_radius.max()),
        **retreat,
        "heading_error_after_turn_deg": float(target_yaw_error),
        "turn_drift_xy_m": turn_drift,
        "forward_travel_m": travel,
        "max_cross_track_from_straight_start_m": float(
            abs(line @ [-forward[1], forward[0]]).max()
        ),
        "carton_forward_travel_m": float((milk[-1, :2] - milk[split, :2]) @ forward),
        "max_carton_displacement_in_wrist_m": float(
            np.linalg.norm(grasp_local - grasp_local[0], axis=1).max()
        ),
        "right_hand_loaded_samples": int((contact[:, 1] > 0.05).sum()),
        "peak_robot_table_N": float(table_load.max()),
        "robot_table_samples_above_1N": int((table_load > 1.0).sum()),
        "samples": len(trace),
        "straight_touchdowns": {
            side: sum(f >= split for f in _touchdowns(feet[:, j]))
            for j, side in enumerate(("left", "right"))
        },
        "arrival": endpoint,
    }
