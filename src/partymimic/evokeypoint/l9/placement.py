"""Offline refinements of apple grasp and release from an L-9 physical replay."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..scene import HAND_CLOSED, SIDES
from ..skill import _quintic
from ..walking import _angle_difference, _yaw


APPLE_GRASP_CENTERING_METHOD = "apple_relative_approach_v1"
APPLE_GRASP_CONTACT_WINDOW = (5, 31)
APPLE_GRASP_MIN_DEPTH_ERROR_M = 0.008


def apple_grasp_span_geometry(scene, side):
    """Locate the Dex3 grasp cavity and across-finger axis in the wrist frame."""
    model = scene.model
    data = mj.MjData(model)
    data.qpos[scene.hand_q[side]] = 0.5 * HAND_CLOSED[side]
    mj.mj_kinematics(model, data)
    hand = SIDES[side]
    wrist = data.body(f"{hand}_wrist_yaw_link")
    pads = []
    for finger in ("thumb_2", "index_1", "middle_1"):
        body = model.body(f"{hand}_hand_{finger}_link").id
        collision = (model.geom_bodyid == body) & (model.geom_contype != 0)
        pads.append(data.geom_xpos[collision].mean(axis=0))
    thumb, index, middle = pads
    basis = wrist.xmat.reshape(3, 3).T
    center = basis @ (0.5 * thumb + 0.25 * (index + middle) - wrist.xpos)
    direction = basis @ (index - middle)
    return center, direction / np.linalg.norm(direction)


def apple_grasp_planar_error(rows, grasp, side, geometry):
    """Measure apple minus grasp-center error in the hand's tabletop basis."""
    center, local_span = geometry
    samples = rows[max(0, grasp - 6) : grasp]
    wrist = np.stack([row["actual"][2 + side] for row in samples])
    apple = np.stack([row["apple"][:3] for row in samples])
    orientations = rotation(wrist[:, 3:])
    planar_span = orientations.apply(local_span)[:, :2]
    lengths = np.linalg.norm(planar_span, axis=1)
    if np.min(lengths) < 0.5:
        return None
    planar_span /= lengths[:, None]
    planar_depth = np.column_stack((-planar_span[:, 1], planar_span[:, 0]))
    axes = np.stack((planar_span, planar_depth), axis=1)
    delta = apple[:, :2] - wrist[:, :2] - orientations.apply(center)[:, :2]
    return np.median(np.sum(delta[:, None] * axes, axis=-1), axis=0), axes[-1]


def apple_grasp_span_error(rows, grasp, side, geometry):
    """Measure signed apple offset across the hand before the closing command."""
    measured = apple_grasp_planar_error(rows, grasp, side, geometry)
    if measured is None:
        return None
    error, axes = measured
    return float(error[0]), axes[0]


def _apple_wrist_offset(command, rows, grasp, release, earliest, side, xy):
    start = max(earliest, grasp - 38)
    ready = grasp - 8
    leave = min(grasp + 45, release - 8)
    hold = min(grasp + 16, leave - 1)
    if start >= ready or hold < grasp:
        return None, {"reason": "insufficient_pregrasp_window"}

    # The tracker's planar reference can carry a separate origin. Rotate the
    # measured correction into its heading, without using the world XY gap.
    yaw = _angle_difference(_yaw(command[grasp - 1, 0]), _yaw(rows[grasp - 1]["actual"][0]))
    shift = Rotation.from_euler("z", yaw).apply(np.r_[xy, 0.0])
    ticks = np.arange(len(command))
    rise = _quintic(np.clip((ticks - start) / (ready - start), 0.0, 1.0))
    fall = 1 - _quintic(np.clip((ticks - hold) / (leave - hold), 0.0, 1.0))
    offsets = np.zeros((len(command), 2, 3))
    offsets[:, side] = (rise * fall)[:, None] * shift
    return offsets, {"requested_wrist_shift_m": shift.tolist(), "start_frame": start}


def apple_centering_offsets(command, rows, grasp, release, earliest, side, geometry):
    approach = apple_grasp_planar_error(rows, grasp, side, geometry)
    if approach is None:
        return None, {"reason": "span_axis_nearly_vertical"}
    error, axes = approach
    diagnostics = {"initial_lateral_error_m": float(error[0]), "initial_depth_error_m": float(error[1])}
    if abs(error[0]) <= 0.010:
        return None, {**diagnostics, "reason": "already_centered"}
    offset, profile = _apple_wrist_offset(
        command, rows, grasp, release, earliest, side,
        np.clip(0.8 * error[0], -0.022, 0.022) * axes[0],
    )
    return offset, {**diagnostics, **profile}


def apple_centering_depth_offsets(command, rows, grasp, release, earliest, side, geometry):
    measured = apple_grasp_planar_error(rows, grasp, side, geometry)
    if measured is None or abs(measured[0][1]) < APPLE_GRASP_MIN_DEPTH_ERROR_M:
        return None, {}
    error, axes = measured
    depth_m = float(np.clip(0.8 * error[1], -0.016, 0.016))
    offset, profile = _apple_wrist_offset(
        command, rows, grasp, release, earliest, side, depth_m * axes[1],
    )
    return offset, {**profile, "depth_from_m": float(error[1]), "depth_shift_m": depth_m}


class AppleFingerContacts:
    """Count opposed and three-finger contact during early closure."""

    def __init__(self, scene, side, grasp):
        model = scene.model
        self.apple = model.geom_bodyid == model.body("apple").id
        self.finger = np.full(model.ngeom, -1)
        for i, digit in enumerate(("thumb", "index", "middle")):
            bodies = [
                j for j in range(model.nbody)
                if model.body(j).name.startswith(f"{SIDES[side]}_hand_{digit}_")
            ]
            self.finger[np.isin(model.geom_bodyid, bodies)] = i
        self.window = range(*(grasp + offset for offset in APPLE_GRASP_CONTACT_WINDOW))
        self.wrench = np.empty(6)
        self.opposed_ticks = self.three_finger_ticks = 0

    def __call__(self, scene, frame):
        if frame not in self.window:
            return
        load = np.zeros(3)
        for i, contact in enumerate(scene.data.contact):
            a, b = contact.geom1, contact.geom2
            if self.apple[b]:
                a, b = b, a
            if self.apple[a] and self.finger[b] >= 0:
                mj.mj_contactForce(scene.model, scene.data, i, self.wrench)
                load[self.finger[b]] += max(0.0, self.wrench[0])
        thumb, index, middle = load > 0.1
        self.opposed_ticks += int(thumb and (index or middle))
        self.three_finger_ticks += int(thumb and index and middle)

    def report(self):
        return {
            "opposed_ticks": self.opposed_ticks,
            "three_finger_ticks": self.three_finger_ticks,
            "window_ticks": len(self.window),
        }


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
