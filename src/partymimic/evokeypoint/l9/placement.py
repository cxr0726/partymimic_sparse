"""Offline refinements from an L-9 physical replay near apple release."""

import numpy as np

from ..ik import rotation
from ..skill import _quintic


def apple_release_offsets(rows, release, side):
    """Move the held apple toward the basket pocket before the scheduled opening.

    The replay measures the apple, not just the wrist reference. The local
    bounds leave room at the basket sides and avoid aiming at the median bar.
    The result is a wrist target correction for a later full open-loop replay.
    """
    span = rows[max(0, release - 7) : release]
    load_key = ("apple_left_N", "apple_right_N")[side]
    held = [row for row in span if row[load_key] > 0.5 and row["basket_on_table"]]
    if len(held) < 4:
        return None

    basket = np.stack([row["basket"] for row in held])
    apple = np.stack([row["apple"][:3] for row in held])
    basis = rotation(basket[:, 3:])
    local = basis.inv().apply(apple - basket[:, :3])
    before = np.median(local[-3:], axis=0)
    # Keep the approach in the same half of the basket and away from the rim.
    pocket_x = np.copysign(np.clip(abs(before[0]), 0.047, 0.066), before[0])
    target = np.array(
        [pocket_x, np.clip(before[1], -0.045, 0.045), np.clip(before[2], 0.092, 0.105)]
    )
    delta = np.clip(target - before, [-0.055, -0.045, -0.026], [0.055, 0.045, 0.017])
    if np.linalg.norm(delta) < 0.004:
        return None

    ticks = np.arange(len(rows) - 1)
    # Begin late in the transfer, reach the offset shortly before opening,
    # then preserve the nominal retraction after the apple is free.
    enter = _quintic(np.clip((ticks - (release - 30)) / 24, 0, 1))
    leave = 1 - _quintic(np.clip((ticks - (release + 7)) / 14, 0, 1))
    offsets = np.zeros((len(ticks), 2, 3))
    offsets[:, side] = (enter * leave)[:, None] * basis[-1].apply(delta)
    return offsets, {
        "release_frame": release,
        "apple_local_before_m": before.tolist(),
        "requested_apple_delta_basket_m": delta.tolist(),
    }


def wrist_phase_ids(length, timing, events, basket_side, apple_side):
    """Phase IDs for teaching wrist motion only within the same manipulation."""
    phases = np.zeros((length, 2), dtype=np.int8)
    phases[timing["manip_start_frame"] : timing["carry_start_frame"], basket_side] = 1
    place_end = min(events["basket_release"] + 15, events["basket_settle"])
    phases[timing["carry_arrival_frame"] + 1 : place_end, basket_side] = 2
    phases[events["basket_settle"] : events["apple_release"] + 16, apple_side] = 3
    return phases


def apple_grasp_offsets(teacher, replay, grasp, side):
    """Match the successful teacher's wrist-to-apple approach, in world axes."""
    body = 2 + side
    window = slice(max(grasp - 7, 0), grasp + 2)

    def relative(rows):
        return np.stack(
            [row["actual"][body, :3] - row["apple"][:3] for row in rows[window]]
        )

    delta = np.median(relative(teacher) - relative(replay), axis=0)
    size = float(np.linalg.norm(delta))
    if size < 0.004:
        return None
    delta *= min(1, 0.085 / size)
    ticks = np.arange(len(replay) - 1)
    rise = _quintic(np.clip((ticks - (grasp - 32)) / 25, 0, 1))
    decay = 1 - _quintic(np.clip((ticks - (grasp + 24)) / 28, 0, 1))
    offsets = np.zeros((len(ticks), 2, 3))
    offsets[:, side] = (rise * decay)[:, None] * delta
    return offsets, delta.tolist()
