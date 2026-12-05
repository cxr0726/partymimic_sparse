"""Check an executed, loaded turn and straight walk using the physics replay."""

import numpy as np

from .gait_metrics import _touchdowns
from .ik import rotation
from .walking import arrival


def measure_carry(rows, route, stand):
    first, straight, last = (
        route[key] for key in ("turn_start", "straight_start", "arrival_frame")
    )
    if not 0 <= first <= straight < last < len(rows):
        return {"passed": False, "reason": "incomplete carry interval"}
    goal = np.asarray(route["goal_xyyaw"])
    trace = rows[first : last + 1]
    actual = np.stack([r["actual"] for r in trace])
    pelvis = actual[:, 0]
    milk = np.stack([r["milk"][:3] for r in trace])
    contact = np.stack([r["task_contact"] for r in trace])
    wrists = actual[:, 3]
    grasp_local = rotation(wrists[:, 3:]).inv().apply(milk - wrists[:, :3])
    yaw = np.unwrap(rotation(pelvis[:, 3:]).as_euler("xyz")[:, 2])
    split = straight - first
    target_yaw_error = np.rad2deg(
        np.arctan2(np.sin(yaw[split] - goal[2]), np.cos(yaw[split] - goal[2]))
    )
    forward = np.array([np.cos(goal[2]), np.sin(goal[2])])
    line = pelvis[split:, :2] - pelvis[split, :2]
    endpoint = arrival(pelvis[-1], goal, stand)
    turn_drift = float(np.linalg.norm(pelvis[split, :2] - pelvis[0, :2]))
    travel = float(line[-1] @ forward)
    # Both ends of a leg may lie anywhere inside their stance tolerance.
    leg_slack = 2 * stand["xy_tol"]
    feet = np.stack([r["foot_ground_N"] for r in trace])
    table_load = np.array([r["robot_table_N"] for r in trace])
    checks = {
        "turned_to_route": abs(float(target_yaw_error)) <= stand["yaw_tol_deg"],
        "turned_near_start": turn_drift <= leg_slack,
        "advanced_after_turn": travel > 0 and travel >= route["distance_m"] - leg_slack,
        "reached_bin_stance": endpoint["passed"],
        "held_off_supports": bool(
            (contact[:, 1] > 0.05).all() and (contact[:, 2:4] < 0.05).all()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "turn_deg": float(np.rad2deg(yaw[split] - yaw[0])),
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
