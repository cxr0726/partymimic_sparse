"""Compose a loaded turn and walk between the extracted pick and bin-local place."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .release import LOADED_LIFT_M
from .skill import compose
from .walking import _angle_difference, _walk_leg, _yaw

LOADED_STANCE_WIDTH = 0.30


def pickup_evidence(rows, grasp):
    """Verify a loaded lift occurred and the last five 50 Hz observations stay held."""
    loads = np.stack([r["task_contact"] for r in rows[grasp:]])
    clear = (loads[:, 1] > 0.05) & (loads[:, 2:4] < 0.05).all(axis=1)
    heights = np.array([r["milk"][2] - rows[0]["milk"][2] for r in rows[grasp:]])
    peak = float(heights[clear].max(initial=0))
    # The source transfer may lower the carton after moving it off the table.
    return {
        "passed": bool(peak > LOADED_LIFT_M and len(clear) >= 5 and clear[-5:].all()),
        "max_loaded_lift_m": peak,
        "min_hand_N": float(loads[-5:, 1].min()),
    }


def insert_carry_walk(ref, pick_bin_xy, bin_xy):
    """Keep the demonstrated body-to-bin offset, approaching the new station forwards.

    The reference before the splice is already expanded in the pickup layout.
    A cylindrical A-3 bin admits placing from any yaw. Rotate the place skill
    about the new bin by the same yaw as the loaded turn, preserving the demonstrated
    reach distance and hand attitude relative to the carton.
    """
    transfer = next(p for p in ref.segments if p["name"] == "transfer")
    cut = transfer["end"]
    first = ref.poses[cut]
    center = first[0, :2]
    heading = _yaw(first[0])
    old_offset = Rotation.from_euler("z", -heading).apply(
        np.r_[np.asarray(pick_bin_xy) - center, 0.0]
    )
    to_bin = np.asarray(bin_xy) - center
    radius = np.linalg.norm(to_bin)
    if radius <= abs(old_offset[1]):
        raise ValueError("Bin is too close to reach by a forward carry leg")
    # In the final heading frame, the bin relative to the turn point must be
    # (walking distance + demonstrated forward offset, demonstrated lateral offset).
    forward = np.sqrt(radius**2 - old_offset[1] ** 2)
    distance = forward - old_offset[0]
    if distance <= 0.05:
        raise ValueError("New bin layout needs at least 5 cm of forward carry")
    travel_yaw = np.arctan2(to_bin[1], to_bin[0]) - np.arctan2(old_offset[1], forward)
    turn = _angle_difference(travel_yaw, heading)
    direction = np.array([np.cos(travel_yaw), np.sin(travel_yaw)])
    rotation = Rotation.from_euler("z", turn)
    if abs(turn) < 1e-8:
        turn_poses, turn_support = first[None], np.ones((1, 2), dtype=bool)
    else:
        turn_poses, turn_support = _walk_leg(
            first, np.zeros(2), turn, stance_width=LOADED_STANCE_WIDTH
        )
    walk, walk_support = _walk_leg(
        turn_poses[-1],
        distance * direction,
        0.0,
        stance_width=LOADED_STANCE_WIDTH,
        loaded=True,
    )
    goal = walk[-1, 0, :2]
    translation = goal - rotation.apply(np.r_[center, 0])[:2]
    transform = np.r_[translation, 0.0, rotation.as_quat(scalar_first=True)]
    moved = compose(transform, ref.poses[cut + 1 :])
    # Resume the demonstrated steps relative to the final analytic foot placements.
    for foot in (4, 5):
        moved[:, foot, :3] += walk[-1, foot, :3] - compose(transform, first[foot])[:3]
    added = len(turn_poses) + len(walk) - 2
    start = cut + 1
    end = cut + added
    poses = np.concatenate((ref.poses[:start], turn_poses[1:], walk[1:], moved))
    hand = np.concatenate(
        (
            ref.hand[:start],
            np.repeat(ref.hand[cut:start], added, axis=0),
            ref.hand[start:],
        )
    )
    stance = np.concatenate(
        (ref.stance[:start], turn_support[1:], walk_support[1:], ref.stance[start:])
    )
    segments = [
        {
            **p,
            "start": p["start"] + (added if p["name"] == "place" else 0),
            "end": p["end"] + (added if p["end"] >= cut else 0),
        }
        for p in ref.segments
    ]
    events = {(t if t <= cut else t + added): v for t, v in ref.events.items()}
    return replace(
        ref,
        poses=poses,
        hand=hand,
        stance=stance,
        segments=segments,
        events=events,
        time=np.arange(len(poses)) / 50,
    ), {
        "turn_start": cut,
        "straight_start": cut + len(turn_poses) - 1,
        "arrival_frame": end,
        "place_start": end + 1,
        "goal_xyyaw": [*goal.tolist(), float(travel_yaw)],
        "turn_rad": float(turn),
        "distance_m": float(distance),
    }
