"""Offline pickup station search and IK registration for large T2 turns."""

import numpy as np

from ..l9.collector import _blend_ik_seam, _translate_rigid_fk, _update_station
from ..l9.replay import sliding_windows
from ..walking import _angle_difference, _yaw, approach_preturn
from .plan import PICK_WALK_XY, PICK_WRIST_XYZ, Segment, heading

STATION_TOLERANCE_M = 0.045


def _registered_grasp(planner, approach, measured, qpos, left):
    """Solve at physical feet, then express the new suffix in the command frame."""
    ik = planner.ik
    targets = measured.copy()
    # Anchor each foot at its measured XY and yaw. Never carry a transient
    # measured tilt into the entire double-support phase.
    for foot in targets[4:]:
        foot[2] = 0.034
        foot[3:] = heading(_yaw(foot)).as_quat(scalar_first=True)
    robot = np.r_[qpos[ik.root_q : ik.root_q + 7], qpos[ik.qidx]]
    seed = Segment(targets[None], robot[None], approach.hand[-1:])
    # The seed is already in scene coordinates. Remove the walk lead from
    # the demonstrated wrist offset, retaining only the grip calibration.
    residual = PICK_WRIST_XYZ - np.r_[PICK_WALK_XY - left, 0.0]
    grasp = planner.grasp(seed, offset=residual)
    gauge = approach.cmd[-1, 4:, :2].mean(0) - grasp.cmd[0, 4:, :2].mean(0)
    previous = approach.q[-1].copy()
    previous[:2] -= gauge
    grasp.cmd, grasp.q = _blend_ik_seam(
        ik, previous, grasp.q, grasp.cmd, planner.initial_qpos, n_blend=15
    )
    _translate_rigid_fk(grasp.cmd, grasp.q, np.broadcast_to(gauge, (len(grasp.q), 2)))
    return grasp, gauge, residual


def measured_pickup(scene, controller, planner, left):
    """Preview up to three bounded L9 station updates, keeping the closest landing."""
    initial = scene.snapshot()
    station = planner.pick[:2] + left
    shift = np.zeros(2)
    attempts = []
    best = None
    for index in range(4):
        lead = PICK_WALK_XY + shift
        turn = approach_preturn(planner.start, planner.pick[:2] + lead)
        approach = planner.approach(shift=lead, preturn=turn)
        scene.restore(initial)
        controller.reset()
        # Provisional final-pose padding is for this measurement only. The
        # entire walk is re-executed with the true grasp lookahead below.
        windows = sliding_windows(approach.cmd, controller.future)
        for command, hand in zip(windows, approach.hand, strict=True):
            scene.step(controller.act(command), hand)
        measured = scene.keypoints().copy()
        error = measured[0, :2] - station
        distance = float(np.linalg.norm(error))
        attempts.append(
            {
                "shift_xy_m": shift.tolist(),
                "preturn_rad": turn,
                "arrival_error_xy_m": error.tolist(),
                "yaw_error_rad": float(
                    _angle_difference(_yaw(measured[0]), _yaw(planner.pick))
                ),
            }
        )
        if best is None or distance < best[0]:
            best = distance, index, approach, measured, scene.data.qpos.copy()
        updated = _update_station(
            shift, error, tolerance=STATION_TOLERANCE_M, limit=0.33
        )
        if np.array_equal(updated, shift):
            break
        shift = updated
    _, selected, approach, measured, qpos = best
    grasp, gauge, residual = _registered_grasp(planner, approach, measured, qpos, left)
    scene.restore(initial)
    controller.reset()
    return (
        approach,
        grasp,
        {
            "station_attempts": attempts,
            "selected_station": selected,
            "measured_feet": measured[4:].tolist(),
            "command_translation_xy_m": gauge.tolist(),
            "grip_offset_xyz_m": residual.tolist(),
        },
    )
