"""T2 task anchors and physical goal offsets for the two table handoffs."""

from functools import partial

import numpy as np

from ..station import combine, search_station, solve_at_station, update_station
from ..walking import _yaw, approach_preturn
from .plan import CARRY_WALK_XY, PICK_WALK_XY, PICK_WRIST_XYZ, heading

STATION_TOLERANCE_M = 0.045
PICK_BACK_TOLERANCE_M = 0.025
DROP_OFFSET_XY = (0.0, 0.027)
# Local to the pickup table, relative to the nominal bottle cavity. Calibrated
# at the measured stance for the T2 bottle and Dex3, independent of walk lead.
GRIP_OFFSET_TABLE_M = (0.032, 0.034, -0.015)


def _registered_grasp(planner, approach, measured, qpos, residual):
    return solve_at_station(
        planner.ik,
        approach,
        measured,
        qpos,
        planner.initial_qpos,
        partial(planner.grasp, offset=residual),
        ankle_height=0.034,
        blend_ticks=15,
    )


def measured_pickup(
    scene, controller, planner, left, *, legacy=False, routes=None, reuse=None
):
    def plan(shift):
        lead = PICK_WALK_XY + shift
        turn = approach_preturn(planner.start, planner.pick[:2] + lead)
        if routes is not None:
            return routes.solve(planner, lead, turn), turn
        return planner.approach(shift=lead, preturn=turn), turn

    def adjust(shift, error, **bounds):
        if routes is not None and np.linalg.norm(error) <= bounds["tolerance"]:
            # A small lateral miss is reachable. The same distance behind
            # the pickup station can leave the palm short of the bottle.
            forward = heading(_yaw(planner.pick)).apply([1.0, 0.0, 0.0])[:2]
            if error @ forward < -PICK_BACK_TOLERANCE_M:
                return update_station(
                    shift, error, tolerance=0.0, limit=bounds["limit"], gain=1.0
                )
        # Shorter ordinary steps respond almost one-for-one to a changed
        # station. The curved-walk gain would leave the palm too far back.
        if routes is not None and routes.attempts[-1]["gait"] == "ordinary":
            return update_station(shift, error, gain=1.0, **bounds)
        return update_station(shift, error, **bounds)

    approach, measured, qpos, info = search_station(
        scene,
        controller,
        plan,
        planner.pick[:2] + left,
        _yaw(planner.pick),
        tolerance=STATION_TOLERANCE_M,
        limit=0.33,
        reuse=reuse,
        update=adjust,
    )
    if routes is not None:
        for attempt, route in zip(
            info["station_attempts"], routes.attempts, strict=True
        ):
            attempt.update(route)
    if legacy:
        residual = PICK_WRIST_XYZ - np.r_[PICK_WALK_XY - left, 0.0]
    else:
        residual = heading(_yaw(planner.pick)).apply(GRIP_OFFSET_TABLE_M)
    grasp, gauge = _registered_grasp(planner, approach, measured, qpos, residual)
    info.update(
        command_translation_xy_m=gauge.tolist(), grip_offset_xyz_m=residual.tolist()
    )
    return approach, grasp, info


def measured_delivery(scene, controller, planner, approach, grasp, *, reuse=None):
    """Keep the loaded corner route. Re-solve the release at the physical box."""
    station = planner.drop[:2] + DROP_OFFSET_XY

    def plan(shift):
        # The carry primitive already turns towards the source-table corner.
        return planner.carry(grasp, shift=CARRY_WALK_XY + shift), 0.0

    carry, measured, qpos, info = search_station(
        scene,
        controller,
        plan,
        station,
        _yaw(planner.drop),
        tolerance=0.035,
        limit=0.33,
        prefix=combine(approach, grasp),
        reuse=reuse,
    )
    place, gauge = solve_at_station(
        planner.ik,
        carry,
        measured,
        qpos,
        planner.initial_qpos,
        partial(planner.place, station_xy=station),
        ankle_height=0.034,
        blend_ticks=15,
    )
    info["command_translation_xy_m"] = gauge.tolist()
    return carry, place, info
