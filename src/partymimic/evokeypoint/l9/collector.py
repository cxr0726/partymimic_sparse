"""Closed-loop MuJoCo rollout, full scene randomization, and audit for HUMANO L-9.

5-stage modular architecture reusing frozen sparse5.onnx (Sparse5Controller),
HITCH-style turning and J-curve walking (walking.py), WalkingIK (stabilize.py),
and 200 Hz gait/foot audits without modifying any A-3 code:

  Stage 0  : Approach randomized ground basket (HITCH pre-pivot + J-curve walk)
  Stage 1a : Grasp & lift ground basket in double support + calm rise-to-carry
  Stage 1b : Synthesized wide-stance carry walk to randomized table (replaces
             choppy/narrow raw teleop footsteps!)
  Stage 1c : Dock and place basket onto randomized table in double support
  Stage 2  : Pick randomized apple on table & drop into actual settled basket
             pocket with rim-clearing arc and post-release wrist retraction
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import namedtuple
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.motion import CONTROL_DT

from ..controller import Sparse5Controller
from ..foot_audit import SoleMeasurements, write_foot_frames
from ..gait_metrics import foot_alignment, interfoot_force
from ..ik import rotation
from ..skill import _interpolate, _quintic, compose, inverse
from ..stabilize import WalkingIK
from ..walking import (
    _angle_difference,
    _walk_leg,
    _yaw,
    arrival,
    planar_approach,
)
from .demo import TASK, expand_l9_keyframes, extract_l9_skill
from .replay import (
    chunked_navigation_windows,
    integrate_navigation,
    load_online_reference,
    save_online_reference,
    sliding_indices,
    sliding_windows,
)
from .scene import APPLE_HAND_FREE_FORCE_N, L9Scene, apple_center_inside_basket
from .search import FrozenPrefixes, ReplayPrefix as _ReplayPrefix
from .terminal_stance import (
    MAX_ANKLE_TRAVEL_M,
    MIN_FOOT_LOAD_N,
    SETTLE_TAIL_TICKS,
    WRIST_RETRACT_TICKS,
    measure_stance,
    stance_results,
    upright_candidate,
)

FUTURE = 10
HOLD_SUCCESS_TICKS = 10
LIFT_SETTLE_TICKS = 36
SETTLED_DELIVERY_EXTRA_TICKS = 50
SETTLED_DELIVERY_AUDIT_ONLY_TICKS = 70
SETTLED_DELIVERY_WINDOW_TICKS = 15
SETTLED_DELIVERY_MAX_SPEED_MPS = 0.03
SETTLED_DELIVERY_MAX_TRAVEL_M = 0.02
SETTLED_DELIVERY_MAX_CONTACT_GAP_TICKS = 2
# Safer nominal table shift (+15 cm along +X) gives ~25 cm basket-to-table clearance on lift.
DEFAULT_TABLE_OFFSET_XY = (0.15, 0.0)
# Compact L-9 pre-basket handoff (0.24 s bridge + <= 0.06 s Stage 1a lead) removes the
# 1.58 s static dwell that created a Markovian deadlock attractor for VLA policies.
DEFAULT_PRE_BASKET_BRIDGE_TICKS = 12
DEFAULT_STAGE1A_KEEP_LEAD_TICKS = 3
# Leftward table-local +Y shift for left-hand basket placement (ep2/ep0) + clearance gate.
DEFAULT_BASKET_PLACE_Y_SHIFT_M = 0.09
DEFAULT_MIN_BASKET_APPLE_CLEARANCE_M = 0.26
# Deeper apple-grasp Z offset (-8 mm on right-hand bimanual ep2/ep0) for firmer finger wrap.
DEFAULT_APPLE_GRASP_Z_OFFSET_M = -0.008


class BimanualFeasibleReference:
    """Local whole-body damped least-squares feedback supporting both left and right wrists."""

    def __init__(self, ik: WalkingIK, states, poses, initial_qpos):
        self.ik = ik
        self.states = np.asarray(states)
        self.data = mj.MjData(ik.model)
        self.data.qpos[:] = initial_qpos
        if len(poses) != len(states):
            raise ValueError("Expected one nominal configuration per pose")
        maps_left, maps_right = [], []
        for state in states:
            self._forward(state)
            mj.mj_comPos(ik.model, self.data)
            pos, ori = [], []
            for bid in ik.bodies:
                jp = np.empty((3, ik.model.nv))
                jr = np.empty_like(jp)
                mj.mj_jacBody(ik.model, self.data, jp, jr, bid)
                pos.append(jp[:, ik.vidx])
                ori.append(jr[:, ik.vidx])
            rot_w = (2.0, 1.5, 0.8, 0.8, 2.0, 2.0)
            pw_l = (5.0, 0.0, 10.0, 2.0, 22.0, 22.0)
            costs_l = np.vstack(
                [*(j * w for j, w in zip(pos, pw_l)), *(j * w for j, w in zip(ori, rot_w))]
            )
            maps_left.append(
                np.linalg.solve(
                    costs_l.T @ costs_l + 0.01 * np.eye(35), pos[2].T * pw_l[2] ** 2
                )
            )
            pw_r = (5.0, 0.0, 2.0, 10.0, 22.0, 22.0)
            costs_r = np.vstack(
                [*(j * w for j, w in zip(pos, pw_r)), *(j * w for j, w in zip(ori, rot_w))]
            )
            maps_right.append(
                np.linalg.solve(
                    costs_r.T @ costs_r + 0.01 * np.eye(35), pos[3].T * pw_r[3] ** 2
                )
            )
        self.maps = [np.stack(maps_left), np.stack(maps_right)]

    def _forward(self, state):
        ik, d = self.ik, self.data
        d.qpos[ik.root_q : ik.root_q + 7] = state[:7]
        d.qpos[ik.qidx] = state[7:]
        mj.mj_kinematics(ik.model, d)

    def window(
        self,
        indices,
        wrist_offsets_lr,
        navigation_velocity_xy,
        *,
        previous_joints=None,
    ):
        ik = self.ik
        states = self.states[indices].copy()
        delta = np.zeros((len(indices), 35))
        for side in (0, 1):
            off = np.asarray(wrist_offsets_lr[side], dtype=float)
            if np.any(off):
                delta += self.maps[side][indices] @ off
        bound = np.max(abs(delta[:, 6:]), axis=1)
        delta *= np.minimum(1.0, 0.65 / np.maximum(bound, 1e-9))[:, None]
        states[:, :3] += delta[:, :3]
        states[:, :2] += 0.02 * np.arange(len(states))[:, None] * navigation_velocity_xy
        states[:, 3:7] = (
            rotation(states[:, 3:7]) * Rotation.from_rotvec(delta[:, 3:6])
        ).as_quat(scalar_first=True)
        states[:, 7:] = np.clip(states[:, 7:] + delta[:, 6:], *ik.limits.T)
        packet = np.empty((len(indices), 6, 7))
        for i, state in enumerate(states):
            if previous_joints is not None:
                state[7:] = np.clip(
                    state[7:],
                    previous_joints - ik.max_step,
                    previous_joints + ik.max_step,
                )
            previous_joints = state[7:]
            self._forward(state)
            packet[i] = np.c_[self.data.xpos[ik.bodies], self.data.xquat[ik.bodies]]
        return packet, states


def _fk_certificate(scene: L9Scene, windows, witnesses):
    """Verify every emitted packet matches MuJoCo FK of its generalized-coordinate witness."""
    m = scene.model
    d = mj.MjData(m)
    max_pos = 0.0
    max_rot = 0.0
    for win, q in zip(windows, witnesses, strict=True):
        for p, s in zip(win, q, strict=True):
            d.qpos[scene.root_qadr : scene.root_qadr + 7] = s[:7]
            d.qpos[scene.q_indices] = s[7:]
            mj.mj_kinematics(m, d)
            pos_err = float(np.linalg.norm(d.xpos[scene.body_ids] - p[:, :3], axis=1).max())
            r_err = float(
                (rotation(d.xquat[scene.body_ids]) * rotation(p[:, 3:]).inv()).magnitude().max()
            )
            max_pos = max(max_pos, pos_err)
            max_rot = max(max_rot, r_err)
    return {
        "passed": bool(max_pos < 1e-6 and max_rot < 1e-5),
        "max_pos_err_m": max_pos,
        "max_rot_err_rad": max_rot,
        "packets_checked": len(windows),
    }


def _transform_point_se2(xyz, src_anchor, dst_anchor):
    """Rigidly map a 3D world point using the planar SE(2) transform src_anchor -> dst_anchor."""
    dyaw = _angle_difference(_yaw(dst_anchor), _yaw(src_anchor))
    rot = Rotation.from_euler("z", dyaw)
    p = np.asarray(xyz, dtype=float)
    rel = np.array([p[0] - src_anchor[0], p[1] - src_anchor[1], 0.0])
    out = rot.apply(rel)
    return np.array([out[0] + dst_anchor[0], out[1] + dst_anchor[1], p[2]], dtype=float)


def _transform_pose_se2(pose, src_anchor, dst_anchor):
    """Rigidly map one 7D pose [x,y,z,qw,qx,qy,qz] using planar SE(2) src -> dst."""
    dyaw = _angle_difference(_yaw(dst_anchor), _yaw(src_anchor))
    rot = Rotation.from_euler("z", dyaw)
    out = np.asarray(pose, dtype=float).copy()
    out[:3] = _transform_point_se2(out[:3], src_anchor, dst_anchor)
    out[3:7] = (rot * rotation(out[3:7])).as_quat(scalar_first=True)
    return out


def _transform_poses_se2(poses, src_anchor, dst_anchor):
    """Rigidly map an (N, 6, 7) keypoint trajectory using planar SE(2) src -> dst."""
    dyaw = _angle_difference(_yaw(dst_anchor), _yaw(src_anchor))
    rot = Rotation.from_euler("z", dyaw)
    poses = np.asarray(poses, dtype=float)
    out = poses.copy()
    flat_xy = poses[..., :2].reshape(-1, 2) - src_anchor[:2]
    rotated = rot.apply(np.column_stack((flat_xy, np.zeros(len(flat_xy)))))
    out[..., :2] = rotated[:, :2].reshape(poses.shape[:-1] + (2,)) + dst_anchor[:2]
    quats = poses[..., 3:7].reshape(-1, 4)
    out[..., 3:7] = (rot * rotation(quats)).as_quat(scalar_first=True).reshape(
        poses.shape[:-1] + (4,)
    )
    return out


def _sample_random_spawn(rng, base_root, basket_xy):
    """Sample a collision-free randomized robot spawn behind/beside the ground basket."""
    dx = float(rng.uniform(-0.75, -0.25))
    dy = float(rng.uniform(-0.35, 0.35))
    dyaw_deg = float(rng.uniform(-45.0, 45.0))
    cand_xy = np.asarray(base_root[:2], dtype=float) + np.array([dx, dy])
    if np.linalg.norm(cand_xy - basket_xy) < 0.45:
        dx -= 0.25
    return (dx, dy), dyaw_deg


def _sample_random_scene(rng, demo_anchors, table_size):
    """Sample collision-free randomized table, ground basket, apple, and robot spawn."""
    table_dx = float(rng.uniform(0.10, 0.45))
    table_dy = float(rng.uniform(-0.22, 0.22))
    table_yaw_deg = float(rng.uniform(-18.0, 18.0))

    basket_dx = float(rng.uniform(-0.15, 0.10))
    basket_dy = float(rng.uniform(-0.22, 0.22))
    basket_yaw_deg = float(rng.uniform(-22.0, 22.0))

    # Guarantee at least 0.18 m air gap between randomized ground basket and randomized table edge.
    t_pos = np.asarray(demo_anchors["table"][:3], dtype=float) + np.array(
        [table_dx, table_dy, 0.0]
    )
    t_rot = (
        Rotation.from_euler("z", np.deg2rad(table_yaw_deg))
        * rotation(demo_anchors["table"][3:7])
    ).as_matrix()
    b_pos = np.asarray(demo_anchors["basket"][:3], dtype=float) + np.array(
        [basket_dx, basket_dy, 0.0]
    )
    b_local = t_rot.T @ (b_pos - t_pos)
    min_safe_local_x = -(float(table_size[0]) / 2.0 + 0.22 + 0.18)
    if b_local[0] > min_safe_local_x:
        basket_dx -= float(b_local[0] - min_safe_local_x) + 0.05

    # Sample apple offset in table-local frame (stays on right-hand side of tabletop, clear of basket).
    apple_dx = float(rng.uniform(-0.05, 0.09))
    apple_dy = float(rng.uniform(-0.11, 0.05))

    # Sample robot spawn behind the randomized basket.
    robot_dx = float(rng.uniform(-0.70, -0.25))
    robot_dy = float(rng.uniform(-0.32, 0.32))
    robot_yaw_deg = float(rng.uniform(-40.0, 40.0))
    return {
        "table_offset_xy": (table_dx, table_dy),
        "table_yaw_deg": table_yaw_deg,
        "basket_offset_xy": (basket_dx, basket_dy),
        "basket_yaw_deg": basket_yaw_deg,
        "apple_offset_xy": (apple_dx, apple_dy),
        "start_offset_xy": (robot_dx, robot_dy),
        "start_yaw_deg": robot_yaw_deg,
    }


def _apply_wrist_compensation(target, body_idx, error_xyz, grasp_frame, start_frame, end_frame):
    """Smoothly shift one wrist target with zero endpoint slope to fix measured grasp error."""
    err = np.asarray(error_xyz, dtype=float)
    norm = float(np.linalg.norm(err))
    if norm < 1e-6:
        return
    clipped = err * min(1.0, 0.12 / norm)
    corr = -0.8 * clipped
    t = np.arange(len(target))
    a = min(start_frame, grasp_frame - 1)
    b = grasp_frame
    c = min(end_frame, len(target) - 1)
    if b > a:
        sel = (t >= a) & (t <= b)
        u = (t[sel] - a) / (b - a)
        target[sel, body_idx, :3] += _quintic(u)[:, None] * corr
    if c > b:
        sel = (t > b) & (t <= c)
        u = (t[sel] - b) / (c - b)
        target[sel, body_idx, :3] += (1.0 - _quintic(u))[:, None] * corr


_Timeline = namedtuple(
    "_Timeline",
    "target stance hand has_approach has_carry_walk arrival_frame manip_start "
    "carry_start carry_arr b_grasp b_rel a_grasp a_rel basket_settle_frame",
)


def _station_goal(stand, anchor):
    heading = _yaw(anchor)
    offset = Rotation.from_euler("z", heading).apply([*stand["xy"], 0.0])[:2]
    return np.r_[anchor[:2] + offset, heading + stand["yaw"]]


def _adjusted_station(stand, anchor, world_delta):
    if not np.any(world_delta):
        return stand
    local_xy = Rotation.from_euler("z", -_yaw(anchor)).apply([*world_delta, 0.0])[:2]
    return {**stand, "xy": np.asarray(stand["xy"]) + local_xy}


def _bounded_vector(value, limit):
    norm = np.linalg.norm(value)
    return value * min(1.0, limit / max(norm, 1e-12))


def _update_station(shift, error, *, tolerance, limit):
    if np.linalg.norm(error) <= tolerance:
        return shift
    return _bounded_vector(shift - _bounded_vector(1.15 * error, 0.15), limit)


def _bake_wrist(target, body, first, event, last, delta):
    """Apply an event-local, zero-slope offset to the task before solving IK."""
    _apply_wrist_compensation(target, body, -delta / 0.8, event, first, last)


def _wrist_residual(actual, target, body, event):
    """Use the low-frequency contact approach error from the previous pure replay."""
    sample = slice(max(0, event - 6), event + 1)
    return np.median(target[sample, body, :3] - actual[sample, body, :3], axis=0)


def _retime_walk(walk, stance, pace):
    """Retiming modifies swing duration at 50 Hz while preserving support poses."""
    moving = np.flatnonzero(~stance.all(axis=1))
    if pace == 1.0 or not len(moving):
        return walk, stance
    # Keep the stationary entry and terminal double support. Include the
    # frames immediately before the first and after the last swing.
    first = max(0, moving[0] - 1)
    last = min(len(walk) - 1, moving[-1] + 1)
    frames = np.linspace(first, last, max(2, round((last - first) / pace) + 1))
    lo = frames.astype(int)
    hi = np.ceil(frames).astype(int)
    middle = _interpolate(walk[lo], walk[hi], (frames - lo)[:, None, None])
    return (
        np.concatenate((walk[:first], middle, walk[last + 1 :])),
        np.concatenate((stance[:first], stance[lo] & stance[hi], stance[last + 1 :])),
    )


# Bounded, deterministic alternatives when further geometric overstep would
# consume the clearance at the table. The original plan is always tried first.
_DOCK_GAITS = (
    (False, 1.0),
    (True, 1.0),
    (True, 1.19),
    (False, 1.23),
    (True, 0.86),
    (False, 0.88),
)


def _plan_approach_to_station(
    measured_poses, stand, anchor, *, stance_width: float = 0.23, loaded=False, pace=1.0
):
    """Plan a smooth HITCH-pivot + planar_approach to a goal station."""
    current = np.asarray(measured_poses, dtype=float).copy()
    anchor_yaw = _yaw(anchor)
    goal_xy = (
        Rotation.from_euler("z", anchor_yaw).apply([*stand["xy"], 0.0])[:2] + anchor[:2]
    )
    goal_yaw = anchor_yaw + stand["yaw"]
    step = goal_xy - current[0, :2]
    dist = float(np.linalg.norm(step))
    start_yaw = _yaw(current[0])
    if dist < 0.005 and abs(_angle_difference(goal_yaw, start_yaw)) < 0.02:
        return current[None], np.ones((1, 2), dtype=bool), np.r_[goal_xy, goal_yaw]

    poses_parts = [current[None]]
    support_parts = [np.ones((1, 2), dtype=bool)]

    if dist >= 0.25:
        path_yaw = float(np.arctan2(step[1], step[0]))
        pre_turn = float(_angle_difference(path_yaw, start_yaw))
        if abs(pre_turn) > np.deg2rad(35):
            turn_w, turn_s = _walk_leg(
                current,
                np.zeros(2),
                pre_turn,
                stance_width=stance_width,
                approach=True,
                loaded=loaded,
            )
            poses_parts.append(turn_w[1:])
            support_parts.append(turn_s[1:])
            current = turn_w[-1].copy()

    goal = np.r_[goal_xy, goal_yaw]
    if loaded:
        walk, stance = _walk_leg(
            current,
            goal_xy - current[0, :2],
            _angle_difference(goal_yaw, _yaw(current[0])),
            stance_width=stance_width,
            approach=True,
            loaded=True,
        )
    else:
        walk, stance, goal = planar_approach(
            current, stand, anchor, station_width=stance_width
        )
    walk, stance = _retime_walk(walk, stance, pace)
    poses_parts.append(walk[1:])
    support_parts.append(stance[1:])
    return np.concatenate(poses_parts), np.concatenate(support_parts), goal


def _build_lift_to_carry(lift_end_pose, demo_w1_pose, b_hand: int, n_ticks: int = LIFT_SETTLE_TICKS):
    """Smooth double-support rise from post-lift crouch to balanced upright carry pose."""
    start = np.asarray(lift_end_pose, dtype=float).copy()
    pelv_yaw = _yaw(start[0])
    foot_mid_xy = 0.5 * (start[4, :2] + start[5, :2])
    pelv_xy = foot_mid_xy + Rotation.from_euler("z", pelv_yaw).apply([0.02, 0.0, 0.0])[:2]
    pelv_z = max(float(start[0, 2]), 0.788)
    pelv_q = Rotation.from_euler("xyz", [0.0, np.deg2rad(3.0), pelv_yaw]).as_quat(
        scalar_first=True
    )
    carry = start.copy()
    carry[0] = np.r_[pelv_xy, pelv_z, pelv_q]

    inv_w1 = inverse(demo_w1_pose[0])
    torso_loc = compose(inv_w1, demo_w1_pose[1])
    carry[1] = compose(carry[0], torso_loc)

    # Place carrying wrist in a clean side-front corridor (high above table, clear of thighs).
    b_body = 2 + b_hand
    other_body = 2 + (1 - b_hand)
    bw_loc = compose(inv_w1, demo_w1_pose[b_body]).copy()
    bw_loc[0] = float(np.clip(bw_loc[0], 0.18, 0.27))
    if b_hand == 0:
        bw_loc[1] = float(max(bw_loc[1], 0.22))
    else:
        bw_loc[1] = float(min(bw_loc[1], -0.22))
    bw_loc[2] = float(np.clip(bw_loc[2], 0.15, 0.22))
    carry[b_body] = compose(carry[0], bw_loc)

    ow_loc = compose(inv_w1, demo_w1_pose[other_body])
    carry[other_body] = compose(carry[0], ow_loc)
    # Pin feet strictly on the ground (z=0.034, flat roll/pitch) in double support so
    # carry_walk never inherits a slightly lifted demo ankle height (e.g. ep2 z=0.051).
    for fk in (4, 5):
        fyaw = _yaw(start[fk])
        carry[fk, :2] = start[fk, :2]
        carry[fk, 2] = 0.034
        carry[fk, 3:7] = Rotation.from_euler("z", fyaw).as_quat(scalar_first=True)

    u = _quintic(np.linspace(0.0, 1.0, n_ticks + 1))[1:]
    seg = np.empty((n_ticks, 6, 7), dtype=float)
    for i, s in enumerate(u):
        seg[i] = _interpolate(start, carry, float(s))
    return seg, carry


def _trim_stage1a_leading_idle(
    poses,
    hand,
    b_grasp_local: int,
    *,
    speed_thresh: float = 0.05,
    keep_lead_ticks: int | None = DEFAULT_STAGE1A_KEEP_LEAD_TICKS,
):
    """Trim redundant leading static teleop frames from Stage 1a before basket reach."""
    poses = np.asarray(poses, dtype=float)
    hand = np.asarray(hand, dtype=float)
    if keep_lead_ticks is None or keep_lead_ticks < 0 or len(poses) <= 35:
        return poses.copy(), hand.copy(), 0
    spd = 50.0 * np.linalg.norm(np.diff(poses[:, :, :3], axis=0), axis=-1).max(axis=1)
    moving = np.flatnonzero(spd >= speed_thresh)
    if not len(moving):
        return poses.copy(), hand.copy(), 0
    first_move = int(moving[0])
    max_safe = max(0, int(b_grasp_local) - 30)
    hand_changed = np.flatnonzero(np.any(np.abs(hand - hand[0]) > 0.01, axis=1))
    if len(hand_changed):
        max_safe = min(max_safe, max(0, int(hand_changed[0]) - 1))
    trim = max(0, min(first_move - int(keep_lead_ticks), max_safe))
    if trim <= 0:
        return poses.copy(), hand.copy(), 0
    return poses[trim:].copy(), hand[trim:].copy(), int(trim)


def _align_pickup_station(target, arrival, pickup, carry, walk_shift, has_carry):
    """Keep the pickup body in the same station frame as the incoming walk.

    Only the walk was replanned. Its terminal feet stay planted during the
    bridge, so the nominal pickup must not undo that shift relative to them.
    Later, measured landing registration applies to both in the same frame.
    Never translate the incoming command or the object-relative wrists.
    """
    if not np.any(walk_shift):
        return
    t = np.arange(arrival, len(target))
    ramp = _quintic(np.clip((t - arrival) / max(1, pickup - arrival), 0, 1))
    start, duration = (carry, 50) if has_carry else (arrival, 60)
    fade = 1 - _quintic(np.clip((t - start) / duration, 0, 1))
    target[arrival:, :2, :2] += (ramp * fade)[:, None, None] * walk_shift


def _table_handoff_fault(rows, basket_z, side, goal_xy, wrist_targets):
    """Reject an implausible place solve, not an ordinary correctable missed dock."""
    last = rows[-1]
    key = ("basket_left_N", "basket_right_N")[side]
    if last["basket"][2] - basket_z < 0.15 and max(r[key] for r in rows[-10:]) <= 0.5:
        return "basket_not_carried"
    pelvis = last["actual"][0, :3]
    # A generous envelope beyond the ordinary correction steps. Require both
    # gross station error and a distant wrist, so leaning alone does not veto IK.
    if (np.linalg.norm(pelvis[:2] - goal_xy) > 0.45
            and np.linalg.norm(wrist_targets - pelvis, axis=1).max() > 1.0):
        return "unreachable_table"
    return None


def _local_grasp_touch(rows, earliest, grasp):
    """Only a strike inside the editable apple approach/lift may be repaired."""
    hits = [i for i, row in enumerate(rows) if row["robot_table_N"] > 1.0]
    return bool(hits and hits[0] >= _apple_approach_start(earliest, grasp)
                and hits[-1] < grasp + 32)


def _join_approach_to_manip(
    walk_poses,
    walk_stance,
    manip_poses,
    manip_stance,
    *,
    bridge_ticks: int = DEFAULT_PRE_BASKET_BRIDGE_TICKS,
):
    """Insert a compact double-support handoff before Stage 1a without A-3's 1.2 s pause."""
    ticks = int(bridge_ticks)
    if ticks <= 1:
        poses = np.concatenate((walk_poses, manip_poses))
        support = np.concatenate((walk_stance, manip_stance))
        return poses, support, len(walk_poses)
    u = _quintic(np.arange(1, ticks) / ticks)
    bridge = np.stack(
        [_interpolate(walk_poses[-1], manip_poses[0], float(s)) for s in u]
    )
    bridge[:, 4:6] = walk_poses[-1, 4:6]
    poses = np.concatenate((walk_poses, bridge, manip_poses))
    support = np.concatenate(
        (walk_stance, np.ones((ticks - 1, 2), dtype=bool), manip_stance)
    )
    return poses, support, len(walk_poses) + len(bridge)


def _shift_stage1c_basket_place(
    p_table,
    table_rot,
    b_body: int,
    b_rel_in_table: int,
    a_grasp_in_table: int,
    y_shift_m: float,
):
    """Shift Stage 1c basket placement along table-local +Y (leftward, away from apple).

    Keeps the docking stance (`p_table[0, 0]` and feet `4:6`) unchanged so Stage 2
    right-hand apple reachability is preserved even on extreme right-shifted apples,
    while shifting the basket-carrying wrist by the full offset with a gentle,
    zero-at-t0 pelvis/torso lean that decays cleanly before Stage 2 apple grasp.
    """
    poses = np.asarray(p_table, dtype=float).copy()
    if abs(float(y_shift_m)) < 1e-6 or len(poses) == 0:
        return poses
    y_axis = np.asarray(table_rot, dtype=float)[:2, 1]
    t_idx = np.arange(len(poses))
    hold_end = min(len(poses) - 1, max(1, int(b_rel_in_table) + 12))
    decay_target = min(int(a_grasp_in_table) - 20, int(b_rel_in_table) + 52)
    decay_end = min(len(poses) - 1, max(hold_end + 15, decay_target))

    weight = np.zeros(len(poses), dtype=float)
    weight[: hold_end + 1] = 1.0
    if decay_end > hold_end:
        sel = (t_idx > hold_end) & (t_idx <= decay_end)
        u = (t_idx[sel] - hold_end) / (decay_end - hold_end)
        weight[sel] = 1.0 - _quintic(u)

    # Smooth zero-at-t0 lean ramp so dock_stand (computed from p_table[0, 0]) is untouched.
    lean_in_end = min(hold_end, max(1, min(18, int(b_rel_in_table) // 2)))
    lean_weight = weight.copy()
    sel_in = t_idx <= lean_in_end
    lean_weight[sel_in] = _quintic(t_idx[sel_in] / lean_in_end)

    poses[:, b_body, :2] += (weight * float(y_shift_m))[:, None] * y_axis
    body_shift = 0.28 * float(y_shift_m)
    poses[:, 0, :2] += (lean_weight * body_shift)[:, None] * y_axis
    poses[:, 1, :2] += (lean_weight * body_shift)[:, None] * y_axis
    return poses


def _apply_apple_grasp_z_offset(
    p_table,
    a_body: int,
    b_rel_in_table: int,
    a_grasp_in_table: int,
    a_rel_in_table: int,
    z_offset_m: float,
):
    """Apply a smooth vertical offset around Stage 2 apple grasp for deeper finger wrap.

    Ramps in before `a_grasp`, holds across finger closure (`a_grasp - 2 .. a_grasp + 12`),
    and smoothly returns to 0 before transit over the basket rim.
    """
    poses = np.asarray(p_table, dtype=float).copy()
    if abs(float(z_offset_m)) < 1e-6 or len(poses) == 0:
        return poses
    n = len(poses)
    ag = int(np.clip(a_grasp_in_table, 0, n - 1))
    s0 = max(0, min(ag - 1, max(int(b_rel_in_table) + 25, ag - 35)))
    in_end = max(s0 + 1, min(ag, ag - 2))
    hold_end = min(n - 1, ag + 12)
    s1 = min(n - 1, max(hold_end + 1, min(int(a_rel_in_table) - 10, ag + 42)))

    t_idx = np.arange(n)
    w = np.zeros(n, dtype=float)
    sel_in = (t_idx >= s0) & (t_idx <= in_end)
    w[sel_in] = _quintic((t_idx[sel_in] - s0) / max(1, in_end - s0))
    sel_hold = (t_idx > in_end) & (t_idx <= hold_end)
    w[sel_hold] = 1.0
    sel_out = (t_idx > hold_end) & (t_idx <= s1)
    w[sel_out] = 1.0 - _quintic((t_idx[sel_out] - hold_end) / max(1, s1 - hold_end))

    poses[:, a_body, 2] += w * float(z_offset_m)
    poses[:, 0, 2] += w * (0.4 * float(z_offset_m))
    poses[:, 1, 2] += w * (0.4 * float(z_offset_m))
    return poses


def _join_carry_to_place(
    carry_walk,
    carry_stance,
    table_poses,
    table_stance,
    *,
    trim_tail: int = 14,
    pre_blend_ticks: int = 10,
    bridge_ticks: int = 24,
):
    """Fluid carry-walk -> basket-place handoff without pause or foot drag.

    Trims excess static hold at the end of `_walk_leg`, gently starts orienting the
    upper body during final deceleration, and keeps the feet planted at `carry_walk[-1]`
    across the table phase (eliminating planted-foot sliding during basket placement!).
    """
    walk = np.asarray(carry_walk, dtype=float).copy()
    w_stance = np.asarray(carry_stance, dtype=bool).copy()
    if len(walk) > 25:
        diffs = np.max(np.abs(np.diff(walk[:, 4:6, :3], axis=0)), axis=(1, 2))
        static_tail = 0
        for d in diffs[::-1]:
            if d < 1e-6:
                static_tail += 1
            else:
                break
        cut = max(0, min(trim_tail, static_tail - 6))
        if cut > 0:
            walk = walk[:-cut]
            w_stance = w_stance[:-cut]

    # Pin the double-support table phase feet to carry_walk[-1]'s exact landed stance
    # so bridge NEVER commands planted feet to slide or twist across the floor!
    t_poses = np.asarray(table_poses, dtype=float).copy()
    t_stance = np.asarray(table_stance, dtype=bool).copy()
    if t_stance.all():
        t_poses[:, 4:6] = walk[-1, 4:6]

    n_pre = min(pre_blend_ticks, max(0, len(walk) - 10))
    if n_pre >= 4:
        target_end = t_poses[0]
        u_pre = 0.25 * _quintic(np.linspace(0.0, 1.0, n_pre))
        for i, s in enumerate(u_pre):
            idx = len(walk) - n_pre + i
            for k in (1, 2, 3):
                walk[idx, k] = _interpolate(walk[idx, k], target_end[k], float(s))

    bridge = np.empty((bridge_ticks - 1, 6, 7), dtype=float)
    for i in range(1, bridge_ticks):
        s = float(_quintic(i / bridge_ticks))
        bridge[i - 1] = _interpolate(walk[-1], t_poses[0], s)

    poses = np.concatenate((walk, bridge, t_poses))
    support = np.concatenate(
        (w_stance, np.ones((bridge_ticks - 1, 2), dtype=bool), t_stance)
    )
    arr_idx = len(walk) - 1
    table_rel = len(walk) + len(bridge)
    return poses, support, arr_idx, table_rel


def _normalize_table_stage_posture(
    p_table, table_stance, table_hand, table_act, table_size, b_rel_rel, a_grasp_rel, a_hand
):
    """Ensure natural, balanced table posture: fix raw-demo split-lunges and floating idle arms."""
    poses = np.asarray(p_table, dtype=float).copy()
    stance = np.asarray(table_stance, dtype=bool).copy()
    hand = np.asarray(table_hand, dtype=float).copy()
    table_rot = rotation(table_act[3:7]).as_matrix()

    # 1. If the raw demo has an awkward split-lunge at apple_grasp (like ep1's 22 cm foot stagger),
    # replace the asymmetric lunge with a balanced, square double-support stance while keeping
    # both wrists exact in the table world frame!
    ag_idx = int(np.clip(a_grasp_rel, 0, len(poses) - 1))
    lf_loc = table_rot.T @ (poses[ag_idx, 4, :3] - table_act[:3])
    rf_loc = table_rot.T @ (poses[ag_idx, 5, :3] - table_act[:3])
    foot_stagger = abs(float(lf_loc[0] - rf_loc[0]))
    if foot_stagger > 0.08:
        # Place both feet squarely side-by-side at comfortable table reach (>= 18 cm from edge).
        min_edge_x = -(float(table_size[0]) / 2.0 + 0.185)
        sq_x = min(min_edge_x, max(-float(table_size[0]) / 2.0 - 0.22, 0.5 * (lf_loc[0] + rf_loc[0])))
        sq_y = 0.5 * (float(lf_loc[1]) + float(rf_loc[1]))
        half_w = 0.135
        # Keep square yaw aligned with table +X (facing the table squarely!)
        sq_yaw = _yaw(table_act)
        foot_q = Rotation.from_euler("z", sq_yaw).as_quat(scalar_first=True)
        lf_world = table_act[:3] + table_rot @ np.array([sq_x, sq_y + half_w, 0.0])
        rf_world = table_act[:3] + table_rot @ np.array([sq_x, sq_y - half_w, 0.0])
        lf_world[2] = 0.034
        rf_world[2] = 0.034
        pelv_sq_xy = (table_act[:3] + table_rot @ np.array([sq_x + 0.02, sq_y, 0.0]))[:2]

        # Keep pelvis over the square stance with mild natural forward lean toward wrists,
        # while preserving BOTH wrists (2, 3) in exact table coordinates!
        for t in range(len(poses)):
            orig_pelv_xy = poses[t, 0, :2].copy()
            # Pull pelvis smoothly onto the square stance center (plus small demo relative sway)
            new_pelv_xy = pelv_sq_xy + 0.35 * (orig_pelv_xy - poses[0, 0, :2])
            d_xy = new_pelv_xy - orig_pelv_xy
            poses[t, 0, :2] = new_pelv_xy
            poses[t, 1, :2] += d_xy
            # Align pelvis/torso yaw mildly toward table so upper body doesn't twist awkwardly
            orig_rpy = rotation(poses[t, 0, 3:]).as_euler("xyz")
            yaw_diff = _angle_difference(sq_yaw, orig_rpy[2])
            new_yaw = orig_rpy[2] + 0.65 * yaw_diff
            poses[t, 0, 3:] = Rotation.from_euler(
                "xyz", [0.4 * orig_rpy[0], orig_rpy[1], new_yaw]
            ).as_quat(scalar_first=True)
            t_rpy = rotation(poses[t, 1, 3:]).as_euler("xyz")
            poses[t, 1, 3:] = Rotation.from_euler(
                "xyz", [0.4 * t_rpy[0], t_rpy[1], t_rpy[2] + 0.65 * yaw_diff]
            ).as_quat(scalar_first=True)
            poses[t, 4] = np.r_[lf_world, foot_q]
            poses[t, 5] = np.r_[rf_world, foot_q]
        stance[:] = True

        # Also compress dead lunge-shuffling gap between basket release (+30) and apple approach (-65)
        gap_a = min(len(poses) - 1, b_rel_rel + 30)
        gap_b = max(gap_a, a_grasp_rel - 65)
        if gap_b - gap_a > 50:
            n_br = 40
            u_g = _quintic(np.linspace(0.0, 1.0, n_br + 2))[1:-1]
            mid_p = np.stack([_interpolate(poses[gap_a], poses[gap_b], float(s)) for s in u_g])
            mid_s = np.ones((n_br, 2), dtype=bool)
            mid_h = np.zeros((n_br, 2), dtype=float)
            cut_n = (gap_b - gap_a - 1) - n_br
            poses = np.concatenate((poses[: gap_a + 1], mid_p, poses[gap_b:]))
            stance = np.concatenate((stance[: gap_a + 1], mid_s, stance[gap_b:]))
            hand = np.concatenate((hand[: gap_a + 1], mid_h, hand[gap_b:]))
            a_grasp_rel -= cut_n

    # 2. Relax any awkwardly floating idle arm during Stage 2 (e.g., ep1's left arm stuck
    # +24 cm above pelvis while right hand grasps the apple).
    idle_hand = 1 - int(a_hand)
    idle_body = 2 + idle_hand
    s2_start = min(len(poses) - 1, b_rel_rel + 25)
    if s2_start < len(poses) - 10 and np.all(hand[s2_start:, idle_hand] < 0.1):
        side_sign = 1.0 if idle_hand == 0 else -1.0
        # Check if the idle wrist ever floats unnaturally high (> 0.14 m above pelvis)
        loc_zs = [
            float(compose(inverse(poses[t, 0]), poses[t, idle_body])[2])
            for t in range(s2_start, len(poses))
        ]
        if max(loc_zs) > 0.14:
            ramp = _quintic(np.clip(np.arange(len(poses) - s2_start) / 30.0, 0.0, 1.0))
            for i, t in enumerate(range(s2_start, len(poses))):
                w_loc = compose(inverse(poses[t, 0]), poses[t, idle_body]).copy()
                relaxed_xyz = np.array([0.14, side_sign * 0.24, 0.04])
                w_loc[:3] = (1.0 - ramp[i]) * w_loc[:3] + ramp[i] * relaxed_xyz
                poses[t, idle_body] = compose(poses[t, 0], w_loc)

    return poses, stance, hand, a_grasp_rel


def _blend_ik_seam(ik: WalkingIK, q_prev, tail_q, tail_fk, qpos0, n_blend: int = 24):
    """C2-continuous quintic blend in generalized-coordinate space across an IK re-solve seam.

    Eliminates 1-tick step discontinuities in both witness joints and ONNX reference packets
    while preserving exact MuJoCo FK certification on every frame.
    """
    n = min(int(n_blend), len(tail_q))
    if n <= 1 or q_prev is None:
        return tail_fk, tail_q
    out_q = tail_q.copy()
    out_fk = tail_fk.copy()
    d = mj.MjData(ik.model)
    d.qpos[:] = qpos0
    q_prev = np.asarray(q_prev, dtype=float)
    for i in range(n):
        s = float(_quintic(i / n))
        out_q[i, :7] = _interpolate(q_prev[:7], tail_q[i, :7], s)
        out_q[i, 7:] = (1.0 - s) * q_prev[7:] + s * tail_q[i, 7:]
        d.qpos[ik.root_q : ik.root_q + 7] = out_q[i, :7]
        d.qpos[ik.qidx] = out_q[i, 7:]
        mj.mj_kinematics(ik.model, d)
        out_fk[i] = np.c_[d.xpos[ik.bodies], d.xquat[ik.bodies]]
    return out_fk, out_q


def _rigid_leg_translation(pelvis_xy, first, last, extra_xy):
    """Grow the lead over a leg's path length and keep the endpoint offset.

    The same per-frame translation is applied to every body and its free-base
    witness after IK. A time-varying translation changes the inputs to
    Sparse5; the remaining constant is the world XY gauge of the next stage.
    """
    offsets = np.zeros_like(pelvis_xy)
    if last <= first:
        return offsets
    distance = np.linalg.norm(np.diff(pelvis_xy[first : last + 1], axis=0), axis=1)
    path = np.r_[0.0, np.cumsum(distance)]
    if path[-1] < 1e-6:
        return offsets
    offsets[first : last + 1] = (path / path[-1])[:, None] * extra_xy
    offsets[last + 1 :] = extra_xy
    return offsets


def _translate_rigid_fk(poses, witness, offsets):
    poses[:, :, :2] += offsets[:, None, :]
    witness[:, :2] += offsets


def _fk_certificate_1d(scene: L9Scene, cmd_seq, q_seq):
    cert = _fk_certificate(scene, [cmd_seq], [q_seq])
    cert.pop("packets_checked")
    return {**cert, "frames_checked": len(cmd_seq)}


def _raise_apple_lift(ik, qpos0, cmd, witness, grasp, hand_index):
    """Bake a small upward wrist correction after closure into a static reference."""
    lift = slice(grasp, grasp + 32)
    projection = BimanualFeasibleReference(ik, witness[lift], cmd[lift], qpos0)
    cmd, witness = cmd.copy(), witness.copy()
    offsets = np.zeros((2, 3))
    for i in range(1, 31):
        offsets[hand_index, 2] = 0.005 * _quintic(min(1.0, i / 8, (31 - i) / 11))
        poses, states = projection.window([i], offsets, np.zeros(2))
        cmd[grasp + i], witness[grasp + i] = poses[0], states[0]
    return cmd, witness


def _replay_packets(
    scene,
    controller,
    initial_state,
    packets,
    hand,
    *,
    foot_audit=False,
    snapshot_frame=None,
    command_count=None,
    prefix=None,
    stop_frame=None,
    observe_frame=None,
    checkpoints=None,
    arrival_gate=None,
):
    """Replay frozen packets or a chunk decoder against live proprioception.

    A search-only arrival gate can end a frozen trial at the observed state
    before that frame's action. Its last executed packet still sees full future.
    """
    start = 0 if prefix is None else len(prefix.actions)
    if hand is None:
        if stop_frame is not None:
            raise ValueError("Only frozen commands can stop at a replay frame")
        # A suffix decoder starts its chunk clock at zero, but the robot and
        # controller must resume the same physical history as the recorded cut.
        steps = packets
        length = None if command_count is None else start + command_count
    elif prefix is None and stop_frame is None:
        steps, length = zip(packets, hand, strict=True), len(hand)
    else:
        length = len(hand) if stop_frame is None else stop_frame
        if not start <= length <= len(hand) or len(packets) != len(hand):
            raise ValueError("Invalid frozen replay interval")
        steps = zip(packets[start:length], hand[start:length], strict=True)
    if length is None:
        raise ValueError("A decoded replay must declare its control step count")
    if arrival_gate is not None:
        gate_frame, goal, stand = arrival_gate
        if hand is None or not start <= gate_frame < length:
            raise ValueError("An arrival gate must be in the simulated frozen interval")
    forces = np.zeros((length, 4))
    rows, actions, soles = [], [], []
    if prefix is None:
        scene.restore(initial_state)
        controller.reset()
    else:
        if foot_audit or (snapshot_frame is not None and snapshot_frame < start):
            raise ValueError("The saved prefix does not contain the requested observations")
        scene.restore(prefix.scene_state)
        controller.restore(prefix.controller_state)
        rows.extend(prefix.rows)
        actions.extend(prefix.actions)
        forces[:start] = prefix.forces
    wrench = np.empty(6)
    sensor = SoleMeasurements(scene) if foot_audit else None

    def observe_substep(cur_scene, substep):
        forces[frame, substep] = interfoot_force(cur_scene, wrench)

    for frame, (packet, hands) in enumerate(steps, start=start):
        rows.append(_observe(scene))
        if arrival_gate is not None and frame == gate_frame:
            if not arrival(rows[-1]["actual"][0], goal, stand)["passed"]:
                return rows, actions, forces[:frame], soles
        if checkpoints is not None and frame in checkpoints:
            checkpoints[frame] = scene.snapshot(), controller.snapshot()
        if observe_frame is not None:
            observe_frame(scene, frame)
        if frame == snapshot_frame:
            rows[-1]["qpos"] = scene.data.qpos.copy()
        if sensor is not None:
            soles.append(sensor.measure(scene))
        action = controller.act(packet)
        actions.append(action.copy())
        scene.step(action, hands, substep_observer=observe_substep)
    rows.append(_observe(scene))
    if checkpoints is not None and length in checkpoints:
        checkpoints[length] = scene.snapshot(), controller.snapshot()
    if snapshot_frame == length:
        rows[-1]["qpos"] = scene.data.qpos.copy()
    if len(actions) != length:
        raise ValueError("Replay did not consume the declared number of control steps")
    return rows, actions, forces, soles


def _search_packets(
    scene, controller, initial_state, packets, hand, *, cache, stage, prefix=None,
    snapshot_frame=None, stop_frame=None, arrival_gate=None, checkpoints=None, apple_fork=None,
):
    """Resume only frozen search trials. Dedicated rollback checkpoints need a fresh run."""
    remember = cache is not None and checkpoints is None and cache.compatible(scene, controller, initial_state)
    if remember:
        end = len(hand) if stop_frame is None else stop_frame
        limit = min(end, snapshot_frame) if snapshot_frame is not None else end
        if arrival_gate is not None:
            limit = min(limit, arrival_gate[0])
        prefix = cache.match(packets, hand, limit, stage, prefix)
        start = 0 if prefix is None else len(prefix.actions)
        # Sparse intermediate states for differing strides. Exact boundaries
        # avoid redoing the walk to prepare a landing or an apple candidate.
        points = set()
        if stage == "approach":
            points.update((end - controller.future, end))
        elif stage in ("main", "docking"):
            points.update(range(start + 32, end, 32))
            if snapshot_frame is not None:
                points.update((snapshot_frame - controller.future, snapshot_frame))
            if apple_fork is not None:
                points.add(apple_fork)
        checkpoints = {k: None for k in points if start < k <= end}
    replay = _replay_packets(
        scene, controller, initial_state, packets, hand, prefix=prefix, snapshot_frame=snapshot_frame,
        stop_frame=stop_frame, arrival_gate=arrival_gate, checkpoints=checkpoints,
    )
    if remember and checkpoints:
        cache.remember(stage, packets, hand, checkpoints, replay)
    return replay


def _apple_approach_start(earliest, grasp):
    return max(earliest, grasp - 44)


def _observe(scene: L9Scene):
    c = scene.contacts()
    b_ok = scene.basket_on_table(c)
    a_ok = scene.apple_in_basket(c)
    return {
        "actual": scene.keypoints(),
        "apple": np.r_[scene.data.body("apple").xpos, scene.data.body("apple").xquat],
        "basket": np.r_[scene.data.body("basket").xpos, scene.data.body("basket").xquat],
        "foot_ground_N": c["foot_ground_N"],
        "basket_left_N": c["basket_left"],
        "basket_right_N": c["basket_right"],
        "basket_table_N": c["basket_table"],
        "apple_left_N": c["apple_left"],
        "apple_right_N": c["apple_right"],
        "apple_basket_N": c["apple_basket"],
        "apple_basket_contact": c["apple_basket_contact"],
        "robot_table_N": c["robot_table_N"],
        "unexpected_robot_N": c["unexpected_robot_force"],
        "basket_on_table": b_ok,
        "apple_in_basket": a_ok,
    }


def _settled_apple_delivery(rows, baskets, apples, release_frame, *, short_audit=False):
    # Use one more observation than control intervals. Observation f precedes action f.
    count = SETTLED_DELIVERY_WINDOW_TICKS + 1
    first = max(release_frame + 1, len(rows) - count)
    tail = rows[first:]
    if len(tail) < count:
        return {"passed": False, "held": False, "window_observations": len(tail)}

    basket_rot = Rotation.from_quat(baskets[first:, 3:], scalar_first=True)
    local = basket_rot.inv().apply(apples[first:, :3] - baskets[first:, :3])
    hand_free_and_placed = [
        row["basket_on_table"]
        and max(row["apple_left_N"], row["apple_right_N"]) <= APPLE_HAND_FREE_FORCE_N
        for row in tail
    ]
    inside = apple_center_inside_basket(local) & hand_free_and_placed
    held = bool(inside.all())
    midpoint = count // 2
    drift = local[midpoint:].mean(axis=0) - local[:midpoint].mean(axis=0)
    speed = float(np.linalg.norm(drift) / (midpoint * CONTROL_DT))
    # Bound the excursion as well, so a large bounce cannot pass on low net drift.
    travel = float(np.linalg.norm(local[:, None] - local[None, :], axis=-1).max())
    terminal_speed = float(np.linalg.norm(local[-1] - local[-2]) / CONTROL_DT)
    contact = [row["apple_basket_contact"] for row in tail]
    contact_indices = np.flatnonzero([True, *contact, True])
    max_gap = int(np.diff(contact_indices).max()) - 1
    settled = (
        held
        and speed <= SETTLED_DELIVERY_MAX_SPEED_MPS
        and travel <= SETTLED_DELIVERY_MAX_TRAVEL_M
        and max_gap <= SETTLED_DELIVERY_MAX_CONTACT_GAP_TICKS
    )
    # The L-9 success box extends well above the rim. For a short audit require
    # continuous occupancy in the lower half of this basket, even while rolling.
    contained = held and bool(np.all(local[:, 2] <= 0.0))
    return {
        "passed": contained if short_audit else settled,
        "contained": contained,
        "settled": settled,
        "max_local_z_m": float(local[:, 2].max()),
        "held": held,
        "window_observations": len(tail),
        "inside_and_free_observations": int(inside.sum()),
        "contact_observations": int(sum(contact)),
        "longest_contact_gap_ticks": max_gap,
        "terminal_relative_speed_mps": terminal_speed,
        "averaged_relative_speed_mps": speed,
        "window_relative_travel_m": travel,
    }


def _with_delivery_hold(sequence, ticks=SETTLED_DELIVERY_EXTRA_TICKS):
    """Repeat the frozen endpoint without changing the original lookahead windows."""
    return np.concatenate((sequence, np.repeat(sequence[-1:], ticks, axis=0)))


def _evaluate_l9(
    rows,
    arrival_info,
    carry_arrival_info,
    stages,
    basket_init_pos,
    apple_init_pos,
    manip_start: int = 0,
    carry_span: tuple[int, int] = (0, 0),
    *,
    min_basket_apple_clearance_m: float = 0.0,
    apple_release_frame: int | None = None,
    short_delivery_audit: bool = False,
):
    actual = np.stack([r["actual"] for r in rows])
    baskets = np.stack([r["basket"] for r in rows])
    apples = np.stack([r["apple"] for r in rows])
    b_side = stages["basket_hand"]
    a_side = stages["apple_hand"]
    b_hand_key = "basket_left_N" if b_side == 0 else "basket_right_N"
    a_hand_key = "apple_left_N" if a_side == 0 else "apple_right_N"

    b_lift = float(baskets[:, 2].max() - basket_init_pos[2])
    a_lift = float(apples[:, 2].max() - apple_init_pos[2])
    b_peak_N = float(max(r[b_hand_key] for r in rows))
    a_peak_N = float(max(r[a_hand_key] for r in rows))

    pre_end = max(1, min(manip_start + 1, len(baskets)))
    pregrasp_basket_disp = float(
        np.linalg.norm(baskets[:pre_end, :2] - basket_init_pos[:2], axis=1).max()
    )
    pregrasp_apple_disp = float(
        np.linalg.norm(apples[:pre_end, :2] - apple_init_pos[:2], axis=1).max()
    )

    # Measure carry-walk stability: pelvis roll peak and basket-table contact during lift+walk.
    c0, c1 = carry_span
    if c1 > c0:
        carry_rpy = Rotation.from_quat(
            actual[c0 : c1 + 1, 0, 3:], scalar_first=True
        ).as_euler("xyz", degrees=True)
        carry_max_roll_deg = float(np.abs(carry_rpy[:, 0]).max())
        carry_basket_table_N = float(
            max(r["basket_table_N"] for r in rows[manip_start : c1 + 1])
        )
    else:
        carry_max_roll_deg = 0.0
        carry_basket_table_N = 0.0

    # Official HUMANO L-9 sequential hold: basket_on_table phase then 10 consecutive ticks
    # where both basket_on_table and apple_in_basket hold.
    basket_phase = False
    streak = 0
    best_streak = 0
    for r in rows:
        if r["basket_on_table"]:
            basket_phase = True
        if basket_phase and r["basket_on_table"] and r["apple_in_basket"]:
            streak += 1
            best_streak = max(best_streak, streak)
        else:
            streak = 0

    # Measure settled basket-to-apple XY clearance while basket sits on table before apple pickup.
    apple_untouched = (
        np.linalg.norm(apples[:, :3] - apple_init_pos[:3], axis=1) <= 0.02
    )
    settled_pre_pick = [
        i
        for i, r in enumerate(rows)
        if r["basket_on_table"] and bool(apple_untouched[i])
    ]
    if settled_pre_pick:
        use_idx = (
            settled_pre_pick[5:] if len(settled_pre_pick) > 5 else settled_pre_pick
        )
        settled_basket_apple_dist_m = float(
            np.linalg.norm(
                baskets[use_idx, :2] - apples[use_idx, :2], axis=1
            ).min()
        )
    else:
        settled_basket_apple_dist_m = float(
            np.linalg.norm(baskets[-1, :2] - apple_init_pos[:2])
        )

    upright = 1.0 - 2.0 * np.sum(actual[:, 0, 4:6] ** 2, axis=1)
    standing = bool(upright.min() > 0.4 and actual[:, 0, 2].min() > 0.34)
    finite = bool(
        np.isfinite(actual).all()
        and np.isfinite(baskets).all()
        and np.isfinite(apples).all()
    )
    checks = {
        "arrived_at_stance": bool(arrival_info["passed"]),
        "arrived_at_table": bool(carry_arrival_info["passed"]),
        "pregrasp_undisturbed": bool(
            pregrasp_basket_disp <= 0.025 and pregrasp_apple_disp <= 0.025
        ),
        "basket_lifted": bool(b_lift >= 0.15 and b_peak_N > 0.5),
        "basket_on_table": bool(basket_phase and rows[-1]["basket_on_table"]),
        "apple_lifted": bool(a_lift >= 0.04 and a_peak_N > 0.1),
        "apple_in_basket": bool(rows[-1]["apple_in_basket"]),
        "l9_hold_10_ticks": bool(best_streak >= HOLD_SUCCESS_TICKS),
        "standing": standing,
        "finite": finite,
    }
    if min_basket_apple_clearance_m > 0.0:
        checks["basket_apple_clearance"] = bool(
            settled_basket_apple_dist_m >= float(min_basket_apple_clearance_m)
        )
    delivery = {}
    if apple_release_frame is not None:
        settled = (
            _settled_apple_delivery(rows, baskets, apples, apple_release_frame, short_audit=short_delivery_audit)
            if finite else {"passed": False, "held": False}
        )
        delivery = {"legacy_contact_task_passed": all(checks.values()), "settled_delivery": settled}
        checks["apple_in_basket"] = settled["passed"]
        checks.pop("l9_hold_10_ticks")
        checks["settled_delivery_hold"] = settled["held"]
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "pregrasp_basket_disp_m": pregrasp_basket_disp,
        "pregrasp_apple_disp_m": pregrasp_apple_disp,
        "carry_max_roll_deg": carry_max_roll_deg,
        "carry_basket_table_N": carry_basket_table_N,
        "basket_lift_m": b_lift,
        "apple_lift_m": a_lift,
        "basket_hand_peak_N": b_peak_N,
        "apple_hand_peak_N": a_peak_N,
        "settled_basket_apple_dist_m": settled_basket_apple_dist_m,
        "max_success_hold_ticks": int(best_streak),
        "final_basket_xyz": baskets[-1, :3].tolist(),
        "final_apple_xyz": apples[-1, :3].tolist(),
        "min_pelvis_height_m": float(actual[:, 0, 2].min()),
        "peak_robot_table_N": float(max(r["robot_table_N"] for r in rows)),
        **delivery,
    }


def _render_video(scene: L9Scene, actions, hand, initial_state, out_mp4: Path):
    import imageio.v2 as imageio

    scene.restore(initial_state)
    ov = mj.Renderer(scene.model, height=360, width=640)
    eg = mj.Renderer(scene.model, height=360, width=640)
    writer = imageio.get_writer(
        str(out_mp4), fps=50, codec="libx264", quality=7, macro_block_size=1
    )
    try:
        for f, action in enumerate(actions):
            ov.update_scene(scene.data, camera="overview")
            eg.update_scene(scene.data, camera="ego")
            writer.append_data(np.hstack((ov.render(), eg.render())))
            scene.step(action, hand[f])
        ov.update_scene(scene.data, camera="overview")
        eg.update_scene(scene.data, camera="ego")
        writer.append_data(np.hstack((ov.render(), eg.render())))
    finally:
        writer.close()
        ov.close()
        eg.close()


def _audit_vla_roundtrip(
    scene, controller, initial_state, command, hand, evaluate, *, audit_only_ticks=0, prefix=None,
):
    from ..vla_chunk import ACTION_CONTRACT
    from .vla_check import hold_last_vla_step, vla_command_steps

    reports = {}
    for execute in (15, 20):
        metrics = {}
        steps = vla_command_steps(
            command, hand, lambda: scene.keypoints()[0],
            execute=execute, future=controller.future, blend=4, audit=metrics,
        )
        if audit_only_ticks:
            steps = hold_last_vla_step(steps, audit_only_ticks)
        rows, _, forces, _ = _replay_packets(
            scene, controller, initial_state, steps, None, command_count=len(hand) + audit_only_ticks,
            prefix=prefix,
        )
        task = evaluate(rows)
        peak = float(forces.max(initial=0))
        bridge_ok = (
            metrics["max_relative_position_error_m"] <= 1e-6
            and metrics["max_orientation_error_rad"] <= 1e-6
            and metrics["max_hand_error"] <= 1e-6
        )
        reports[f"50_{execute}"] = {
            "passed": bool(task["passed"] and peak <= 1 and bridge_ok),
            "task_passed": bool(task["passed"]),
            "representation_passed": bool(bridge_ok),
            "failed_checks": [name for name, ok in task["checks"].items() if not ok],
            "interfoot_peak_200hz_N": peak,
            "robot_table_peak_50hz_N": task["peak_robot_table_N"],
            "success_hold_ticks": task["max_success_hold_ticks"],
            **metrics,
        }
        if "settled_delivery" in task:
            reports[f"50_{execute}"].update(
                terminal_stance=measure_stance(rows, SETTLED_DELIVERY_EXTRA_TICKS, audit_only_ticks),
                settled_delivery=task["settled_delivery"],
                legacy_contact_passed=bool(task["legacy_contact_task_passed"] and peak <= 1 and bridge_ok),
            )
    return {
        "contract": ACTION_CONTRACT,
        "evaluated": True,
        "passed": all(run["passed"] for run in reports.values()),
        "variants": reports,
    }


class L9CollectionRuntime:
    """Reuse a compiled scene and the selected learner within one collector process."""

    def __init__(self, predictor=None):
        self.predictor = predictor
        self._loaded = None
        self._cpu = None
        self._gpu = None

    def prepare(self, asset_root, anchors, table_size, onnx, *, use_cpu=False):
        key = Path(asset_root).resolve(), tuple(table_size), Path(onnx).resolve()
        if self._loaded is None or key != self._loaded[0]:
            scene = L9Scene(asset_root, anchors, table_size=table_size)
            self._loaded = key, scene
            self._cpu = self._gpu = None
        else:
            _, scene = self._loaded
            scene.set_layout(anchors)
        if use_cpu or self.predictor is None:
            return scene, self.cpu_controller(onnx, scene)
        if self._gpu is None:
            self._gpu = Sparse5Controller(onnx, scene, predictor=self.predictor)
        return scene, self._gpu

    def cpu_controller(self, onnx, scene):
        if self._cpu is None or self._cpu.scene is not scene:
            self._cpu = Sparse5Controller(onnx, scene)
        return self._cpu


def _certify_cpu_reference(
    scene, controller, initial_state, windows, hand, evaluate, strict_table, *, audit_only_ticks=0, observe_frame=None,
):
    """Replay a GPU-generated command on the CPU target with the selected admission gates."""
    started = time.perf_counter()
    first = _replay_packets(scene, controller, initial_state, windows, hand, observe_frame=observe_frame)
    second = _replay_packets(scene, controller, initial_state, windows, hand)
    rows, _, forces, _ = first
    task = evaluate(rows)
    peak = float(forces.max(initial=0.0))
    deterministic = _same_replay(first[:3], second[:3])
    raw = bool(task["passed"] and deterministic and peak <= 1.0)
    recorded_ticks = len(hand) - audit_only_ticks
    vla = _audit_vla_roundtrip(
        scene, controller, initial_state, windows[:recorded_ticks, 0], hand[:recorded_ticks],
        evaluate, audit_only_ticks=audit_only_ticks,
    )
    contacts_ok = not strict_table or (
        task["peak_robot_table_N"] <= 1.0
        and all(variant["robot_table_peak_50hz_N"] <= 1.0 for variant in vla["variants"].values())
    )
    return rows, {
        "passed": raw and vla["passed"] and contacts_ok,
        "raw_passed": raw,
        "deterministic": deterministic,
        "interfoot_peak_200hz_N": peak,
        "strict_table_contacts_passed": contacts_ok,
        "replay": task,
        "vla_replay": vla,
        "wall_time_s": round(time.perf_counter() - started, 3),
    }


def _stance_audit(rows, vla, cpu, audit_only_ticks):
    """Check both the search runtime and the independent deployment replay."""
    def audit(observations, chunks):
        return stance_results(observations, chunks, SETTLED_DELIVERY_EXTRA_TICKS, audit_only_ticks)

    checks = {"search": audit(rows, vla)}
    if cpu is not None:
        checks["cpu"] = audit(cpu[0], cpu[1]["vla_replay"])
    return {"passed": all(check["passed"] for check in checks.values()), **checks}


def _recover_terminal_stance(
    scene, controller, cpu_controller, initial_state, command, witness, hand, evaluate,
    *, release, side, recorded_ticks, measured_feet, vla_check, foot_audit, attempts,
):
    """Only invoked after a terminal stance violation. Revalidate the entire edited command."""
    extra = len(hand) - recorded_ticks
    start = recorded_ticks - SETTLED_DELIVERY_EXTRA_TICKS
    # Free the passive wrist from the grasp. Try smaller openings if the
    # nominal one interferes with the handle or changes the landing.
    for separation in (0.20, 0.10, 0.0):
        trial = {"passive_abduction_rad": separation}
        attempts.append(trial)
        try:
            cmd, q, trial["ik"] = upright_candidate(
                scene, command, witness, release, start, SETTLED_DELIVERY_EXTRA_TICKS,
                side, measured_feet, separation=separation,
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            trial["reason"] = str(error)
            continue
        windows = sliding_windows(cmd, FUTURE)
        replay = _replay_packets(
            scene, controller, initial_state, windows, hand, foot_audit=foot_audit,
        )
        rows, _, forces, _ = replay
        task = evaluate(rows)
        trial["failed_checks"] = [k for k, ok in task["checks"].items() if not ok]
        trial["full"] = measure_stance(rows, SETTLED_DELIVERY_EXTRA_TICKS, extra)
        if (not trial["full"]["passed"] or not task["passed"]
                or forces.max(initial=0) > 1.0 or task["peak_robot_table_N"] > 1.0):
            trial["reason"] = "full_replay"
            continue
        vla = None
        if vla_check:
            vla = _audit_vla_roundtrip(
                scene, controller, initial_state, cmd[:recorded_ticks], hand[:recorded_ticks],
                evaluate, audit_only_ticks=extra,
            )
            if not vla["passed"] or any(
                v["robot_table_peak_50hz_N"] > 1.0 or not v["terminal_stance"]["passed"]
                for v in vla["variants"].values()
            ):
                trial["reason"] = "chunk_replay"
                continue
        repeat = _replay_packets(scene, controller, initial_state, windows, hand)
        if not _same_replay(replay[:3], repeat[:3]):
            trial["reason"] = "nondeterministic"
            continue
        cpu = None
        if cpu_controller is not None:
            cpu = _certify_cpu_reference(
                scene, cpu_controller, initial_state, windows, hand, evaluate, True,
                audit_only_ticks=extra,
            )
            if not cpu[1]["passed"]:
                trial["reason"] = "cpu_certification"
                continue
        check = _stance_audit(rows, vla, cpu, extra)
        if not check["passed"]:
            trial["reason"] = "cpu_stance"
            continue
        trial["reason"] = "selected"
        return cmd, q, windows, replay, task, vla, cpu, check
    return None


_APPLE_DELIVERY_CHECKS = {"apple_in_basket", "l9_hold_10_ticks", "settled_delivery_hold"}


def _apple_delivery_only_failed(task):
    return not task["passed"] and all(
        ok for name, ok in task["checks"].items() if name not in _APPLE_DELIVERY_CHECKS
    )


def _try_apple_stage_rollback(
    scene, controller, cpu_controller, initial_state, ref, replay, checkpoints, evaluate,
    *, grasp, earliest, side, ideal, recorded_hold_ticks, audit_only_ticks, settled_delivery,
    attempts, failure=None, strict_table=False,
):
    from .apple_recovery import apple_checkpoints, apple_stage_fault, retry_apple_stage

    hold_ticks = recorded_hold_ticks + audit_only_ticks
    table_limit = 1.0 if strict_table else max(1.0, 0.02 + max(row["robot_table_N"] for row in replay[0]))
    future = controller.future
    previous = replay[0]
    prior_task = evaluate(previous, ref.release, terminal=False)
    checks = prior_task["checks"]
    fault = failure or apple_stage_fault(
        previous, grasp, ref.release, side,
        delivered=checks["apple_in_basket"] and checks.get("l9_hold_10_ticks", True),
    )
    order = ("grasp", "carry", "release")
    budget = {stage: 0 for stage in order}
    while fault is not None and budget[fault.stage] < 2 and len(attempts) < 4:
        rows, actions, forces, _ = replay
        variant = budget[fault.stage]
        budget[fault.stage] += 1
        check = {
            "stage": fault.stage, "failure_frame": fault.frame,
            "stable_grasp_frame": fault.stable_frame, "variant": variant,
        }
        attempts.append(check)
        available = [frame for frame, state in checkpoints.items() if state is not None]
        if fault.stage == "grasp":
            wanted = max(0, max(earliest, grasp - 38) - future)
            fork = wanted if wanted in available else None
        elif fault.stage == "carry":
            fork = min(
                (f for f in available if fault.stable_frame <= f < fault.frame - future - 4),
                default=None,
            )
        else:
            usable = [f for f in available if fault.stable_frame <= f <= ref.release - future - 12]
            wanted = ref.release - 30 - future
            fork = min(usable, key=lambda f: abs(f - wanted)) if usable else None
        if fork is None:
            check["reason"] = "no_compatible_checkpoint"
            break
        check["rollback_frame"] = fork
        trial = retry_apple_stage(
            scene, ref, rows, fault, checkpoint=fork, grasp=grasp, earliest=earliest,
            side=side, future=future, variant=variant, ideal=ideal,
        )
        if trial is None:
            check["reason"] = "no_reachable_correction"
            continue
        if not (
            np.array_equal(ref.command[:fork + future], trial.command[:fork + future])
            and np.array_equal(ref.hand[:fork], trial.hand[:fork])
        ):
            check["reason"] = "prefix_changed"
            continue

        prefix = _ReplayPrefix(*checkpoints[fork], rows[:fork], actions[:fork], forces[:fork])
        saved = apple_checkpoints(grasp, trial.release, earliest, future)
        saved.update({f: state for f, state in checkpoints.items() if f < fork})
        trial_windows = sliding_windows(trial.command, future)
        run = _replay_packets(
            scene, controller, initial_state, trial_windows, trial.hand, prefix=prefix,
            checkpoints=saved,
        )
        task = evaluate(run[0], trial.release, terminal=False)
        clean = task["peak_robot_table_N"] <= table_limit and run[2].max(initial=0.0) <= 1.0
        check.update(
            replay_ticks=len(trial.command) - fork, release_frame=trial.release,
            failed_checks=[key for key, ok in task["checks"].items() if not ok],
            apple_lift_m=task["apple_lift_m"], peak_robot_table_N=task["peak_robot_table_N"],
        )
        if not clean:
            check["reason"] = "contact"
            continue
        next_fault = None
        if not task["passed"]:
            next_fault = apple_stage_fault(
                run[0], grasp, trial.release, side,
                delivered=task["checks"]["apple_in_basket"] and task["checks"].get("l9_hold_10_ticks", True),
            )
        waiting_for_delivery = (
            settled_delivery and _apple_delivery_only_failed(task)
            and next_fault is not None and next_fault.stage == "release"
        )
        if not task["passed"] and not waiting_for_delivery:
            if next_fault is not None and order.index(next_fault.stage) > order.index(fault.stage):
                check["reason"] = "progressed_to_" + next_fault.stage
                ref, replay, checkpoints, fault = trial, run, saved, next_fault
                # Wrist-only changes keep the target used to measure tracking error.
                ideal = ref.target if next_fault.stage == "release" else ideal
            else:
                check["reason"] = "task"
            continue
        if not _fk_certificate_1d(scene, trial.command, trial.witness)["passed"]:
            check["reason"] = "fk"
            continue

        # The nominal replay already reached its endpoint with identical padded packets.
        # Continue from there for the audit tail, then verify the frozen stream from frame zero.
        held_cmd = _with_delivery_hold(trial.command, hold_ticks) if hold_ticks else trial.command
        held_hand = _with_delivery_hold(trial.hand, hold_ticks) if hold_ticks else trial.hand
        held_windows = sliding_windows(held_cmd, future)
        audit_run = run
        if hold_ticks:
            end = _ReplayPrefix(scene.snapshot(), controller.snapshot(), run[0][:-1], run[1], run[2])
            audit_run = _replay_packets(
                scene, controller, initial_state, held_windows, held_hand, prefix=end,
            )
        terminal = partial(evaluate, release=trial.release, terminal=settled_delivery)
        end_task = terminal(audit_run[0])
        terminal_clean = end_task["peak_robot_table_N"] <= table_limit and audit_run[2].max(initial=0.0) <= 1.0
        if not end_task["passed"] or not terminal_clean:
            check["reason"] = "delivery"
            check["terminal_failed_checks"] = [key for key, ok in end_task["checks"].items() if not ok]
            if fault.stage != "release" and terminal_clean:
                next_fault = apple_stage_fault(
                    run[0], grasp, trial.release, side, delivered=end_task["checks"]["apple_in_basket"],
                )
                if next_fault is not None and next_fault.stage == "release":
                    check["reason"] = "progressed_to_release"
                    ref, replay, checkpoints, fault = trial, run, saved, next_fault
            continue
        recorded = len(trial.command) + recorded_hold_ticks
        vla = _audit_vla_roundtrip(
            scene, controller, initial_state, held_cmd[:recorded], held_hand[:recorded],
            terminal, audit_only_ticks=audit_only_ticks,
        )
        if not vla["passed"] or any(v["robot_table_peak_50hz_N"] > table_limit for v in vla["variants"].values()):
            check["reason"] = "vla_replay"
            continue
        certified = None
        if cpu_controller is not None:
            certified = _certify_cpu_reference(
                scene, cpu_controller, initial_state, held_windows, held_hand, terminal,
                strict_table=strict_table, audit_only_ticks=audit_only_ticks,
            )
            if not certified[1]["passed"] or max(
                [certified[1]["replay"]["peak_robot_table_N"]]
                + [v["robot_table_peak_50hz_N"] for v in certified[1]["vla_replay"]["variants"].values()]
            ) > table_limit:
                check["reason"] = "cpu_certification"
                continue
        check["reason"] = "selected"
        return trial, run, vla, certified
    return None


def _try_centered_apple_grasp(
    scene, controller, cpu_controller, initial_state, command, witness, hand, rows, evaluate,
    *, grasp, release, earliest, side, recorded_hold_ticks, audit_only_ticks, strict_table,
    robust_apple_grasp=False, arrival_checks=(), search_cache=None,
):
    from .apple_approach import (
        apple_probe_states,
        approach_offsets,
        approach_rank,
        best_probe_index,
        grasp_quality,
        improves_approach,
    )
    from .distill import project_wrist_offsets
    from .placement import (
        APPLE_GRASP_CENTERING_METHOD,
        APPLE_GRASP_CONTACT_WINDOW,
        AppleFingerContacts,
        apple_centering_depth_offsets,
        apple_centering_offsets,
        apple_grasp_planar_error,
        apple_grasp_span_geometry,
    )

    # Even the earliest wrist variant cannot alter the state at fork. Its
    # first changed reference is outside every packet executed before fork.
    approach_start = _apple_approach_start(earliest, grasp)
    fork = max(0, approach_start - controller.future)
    missed = [key for key, frame, passed in arrival_checks if frame <= fork and not passed]
    if missed:
        return None, {
            "method": APPLE_GRASP_CENTERING_METHOD,
            "selected": False,
            "reason": "failed_arrival_in_fixed_prefix",
            "failed_checks": missed,
            "prefix_frame": fork,
            "attempts": [],
        }
    geometry = apple_grasp_span_geometry(scene, side)
    offsets, diagnostics = apple_centering_offsets(command, rows, grasp, release, earliest, side, geometry)
    diagnostics.update(method=APPLE_GRASP_CENTERING_METHOD, selected=False)
    depth_only, depth_info = None, {}
    if offsets is None:
        if diagnostics["reason"] != "already_centered":
            return None, diagnostics
        depth_only, depth_info = apple_centering_depth_offsets(
            command, rows, grasp, release, earliest, side, geometry,
        )
        if depth_only is not None:
            diagnostics["start_frame"] = depth_info["start_frame"]

    diagnostics["attempts"] = []
    recorded_ticks = len(hand) + recorded_hold_ticks
    hold_ticks = recorded_hold_ticks + audit_only_ticks
    held_hand = _with_delivery_hold(hand, hold_ticks) if hold_ticks else hand
    base = _with_delivery_hold(command, hold_ticks) if hold_ticks else command
    table_limit = 1.0 if strict_table else max(1.0, 0.02 + max(row["robot_table_N"] for row in rows))
    initial_error = abs(diagnostics["initial_lateral_error_m"])
    # Earlier packets can already see the changed approach. Reuse the prefix
    # only through the last packet whose entire lookahead is unchanged.
    visible = fork + controller.future
    prefix = None
    if fork:
        r, a, f, _ = _search_packets(
            scene, controller, initial_state, sliding_windows(base, controller.future),
            held_hand, stop_frame=fork, cache=search_cache, stage="apple_prefix",
        )
        prefix = _ReplayPrefix(scene.snapshot(), controller.snapshot(), r[:-1], a, f)

    probes = apple_probe_states(scene, prefix.scene_state) if robust_apple_grasp and prefix is not None else []

    def probe_score(windows, check):
        """Secondary ranking only. Never export perturbed states or their actions."""
        if "position_probes" in check:
            return check["position_probes"]["passed"]
        if not probes or not np.array_equal(windows[:visible, 0], base[:visible]):
            return None
        results = []
        for offset, state in probes:
            # Slice already built packets so the final probe action retains its
            # lookahead. Seeds need no delivery padding beyond the opening.
            perturbed, _, forces, _ = _replay_packets(
                scene, controller, initial_state, windows[:release], held_hand[:release],
                prefix=prefix._replace(scene_state=state),
            )
            quality = grasp_quality(perturbed, grasp, release, side, geometry, {})
            clean = (
                forces[fork:].max(initial=0.0) <= 1.0
                and max(r["robot_table_N"] for r in perturbed[fork:]) <= 1.0
            )
            results.append({
                "table_xy_m": offset,
                "passed": bool(clean and quality and quality["retained"]),
                "slip_p90_m": quality["slip_p90_m"] if quality else None,
            })
        score = sum(r["passed"] for r in results)
        check["position_probes"] = {"fork": fork, "passed": score, "trials": results}
        return score

    def replay_grip(held_cmd, windows, *, stop_frame=None):
        contacts = AppleFingerContacts(scene, side, grasp)
        saved = prefix if np.array_equal(held_cmd[:visible], base[:visible]) else None
        replay = _replay_packets(
            scene, controller, initial_state, windows, held_hand, prefix=saved,
            observe_frame=contacts, stop_frame=stop_frame,
        )
        return replay, contacts.report()

    def trial_grip(delta, kind, fraction, depth_correction=None):
        cmd, q_trial = project_wrist_offsets(scene, command, witness, delta)
        return check_grip(cmd, q_trial, kind, fraction, depth_correction)

    def check_grip(cmd, q_trial, kind, fraction, depth_correction=None, *, approach=None):
        held_cmd = _with_delivery_hold(cmd, hold_ticks) if hold_ticks else cmd
        windows = sliding_windows(held_cmd, controller.future)
        replay, grip = replay_grip(held_cmd, windows)
        observations, _, forces, _ = replay
        task = evaluate(observations)
        measured = apple_grasp_planar_error(observations, grasp, side, geometry)
        lateral_error, depth_error = (None, None) if measured is None else measured[0].tolist()
        apple_displacement = float(np.linalg.norm(observations[grasp - 1]["apple"][:3] - rows[grasp - 1]["apple"][:3]))
        check = {
            "mode": kind,
            "fraction": fraction,
            "lateral_error_m": lateral_error,
            "depth_error_m": depth_error,
            "pregrasp_apple_displacement_m": apple_displacement,
            "failed_task_checks": [name for name, passed in task["checks"].items() if not passed],
            "grip": grip,
        }
        if depth_correction is not None:
            check.update(depth_from_m=depth_correction["depth_from_m"], depth_shift_m=depth_correction["depth_shift_m"])
        diagnostics["attempts"].append(check)
        lateral_limit = initial_error - 0.002
        if kind == "depth_only":
            lateral_limit = min(0.012, initial_error + 0.004)
        if approach is not None:
            check["approach"] = approach
            check["quality"] = grasp_quality(observations, grasp, release, side, geometry, grip)
        if not task["passed"] or task["peak_robot_table_N"] > table_limit or forces.max(initial=0.0) > 1.0:
            check["reason"] = "physical_replay"
        elif approach is not None:
            if apple_displacement > 0.008 or max(r["robot_table_N"] for r in observations[approach_start:release]) > 1.0:
                check["reason"] = "pregrasp_contact"
            elif not improves_approach(diagnostics["approach_seed"], check["quality"]):
                check["reason"] = "insufficient_grasp_gain"
            elif not _fk_certificate_1d(scene, cmd, q_trial)["passed"]:
                check["reason"] = "fk"
            else:
                check["reason"] = "raw_pass"
        elif (
            lateral_error is None
            or abs(lateral_error) > lateral_limit
            or apple_displacement > 0.008
            or (depth_correction is not None and abs(depth_error) > abs(depth_correction["depth_from_m"]) - 0.002)
        ):
            check["reason"] = "pregrasp_geometry"
        else:
            check["reason"] = "raw_pass"
        return cmd, q_trial, replay, windows, check

    def certify_single(trial):
        cmd, q_trial, replay, windows, check = trial
        if check["reason"] != "raw_pass":
            return None
        held_cmd = windows[:, 0]
        vla = _audit_vla_roundtrip(
            scene, controller, initial_state, held_cmd[:recorded_ticks], held_hand[:recorded_ticks],
            evaluate, audit_only_ticks=audit_only_ticks,
        )
        if not vla["passed"] or any(v["robot_table_peak_50hz_N"] > table_limit for v in vla["variants"].values()):
            check["reason"] = "vla_replay"
            return None
        certified = None
        if cpu_controller is not None:
            contacts = AppleFingerContacts(scene, side, grasp) if "approach" in check else None
            certified = _certify_cpu_reference(
                scene, cpu_controller, initial_state, windows, held_hand, evaluate, strict_table,
                audit_only_ticks=audit_only_ticks, observe_frame=contacts,
            )
            if not certified[1]["passed"]:
                check["reason"] = "cpu_certification"
                return None
            if contacts is not None:
                cpu_rows, certificate = certified
                quality = grasp_quality(cpu_rows, grasp, release, side, geometry, contacts.report())
                check["cpu_quality"] = quality
                if (
                    not improves_approach(diagnostics["approach_seed"], quality)
                    or max(r["robot_table_N"] for r in cpu_rows[approach_start:release]) > 1.0
                    or certificate["replay"]["peak_robot_table_N"] > table_limit
                    or any(v["robot_table_peak_50hz_N"] > table_limit
                           for v in certificate["vla_replay"]["variants"].values())
                ):
                    check["reason"] = "cpu_grasp_quality"
                    return None
        check["reason"] = "selected"
        diagnostics.pop("reason", None)
        diagnostics.update(
            selected=True, selected_mode=check["mode"], final_lateral_error_m=check["lateral_error_m"],
            final_depth_error_m=check["depth_error_m"],
        )
        return cmd, q_trial, replay, vla, certified

    def refine_approach(seed, q_seed, observed, grip, mode):
        # Spend the extra search budget once, on the first viable 2-D candidate.
        # Rank before the expensive chunk and CPU certificates. On rejection
        # continue the original candidate sequence, including the unchanged seed.
        if "approach_seed" in diagnostics:
            return None
        before = grasp_quality(observed, grasp, release, side, geometry, grip)
        diagnostics.update(approach_seed=before, approach_seed_mode=mode)
        if before is None:
            return None

        def score_seed():
            return probe_score(sliding_windows(seed, controller.future), before)

        centered = before["pre_xy_m"] < 0.008 and before["three_finger_ticks"] >= 11
        if centered and (not probes or score_seed() in (None, len(probes))):
            return None

        def propose(kind, *, preview=None, gentle=False, fraction=1.0):
            proposal = approach_offsets(
                seed, observed, grasp, release, approach_start, side, geometry[0],
                preview=preview, gentle=gentle,
            )
            if proposal is None:
                return None
            shift, tilt, details = proposal
            cmd, q_trial = project_wrist_offsets(
                scene, seed, q_seed, fraction * shift, rotvec_offsets=fraction * tilt,
            )
            return check_grip(cmd, q_trial, kind, fraction, approach=details)

        first = propose("oblique")
        if first is None:
            return None
        candidates = [first]
        quality = first[-1]["quality"]
        if quality is not None and quality["pre_xy_m"] >= 0.002:
            candidates.append(propose("oblique_refined", preview=first[2][0]))
        if not any(c[-1]["reason"] == "raw_pass" for c in candidates):
            candidates.append(propose("gentle", gentle=True))
        eligible = sorted(
            (c for c in candidates if c is not None and c[-1]["reason"] == "raw_pass"),
            key=lambda c: approach_rank(c[-1]["quality"]),
        )
        # Probe the nominal winner first. A perfect score cannot be beaten,
        # and ties preserve the existing nominal ranking. Certification failures
        # still fall through to the remaining candidates and the seed.
        while eligible:
            scores = (probe_score(trial[3], trial[-1]) for trial in eligible)
            best = best_probe_index(scores, len(probes)) if probes else 0
            candidate = eligible.pop(best)
            result = certify_single(candidate)
            if result is not None:
                for other in eligible:
                    other[-1]["reason"] = "lower_rank"
                return result
        # No full approach survived. Only spend another solve if the original
        # fallback actually lost the apple, and require a strict score gain.
        if probes:
            baseline = score_seed()
            if baseline is not None and baseline < len(probes):
                half = propose("oblique_half", fraction=0.5)
                if half is not None and half[-1]["reason"] == "raw_pass":
                    score = probe_score(half[3], half[-1])
                    if score is not None and score > baseline:
                        return certify_single(half)
                    half[-1]["reason"] = "no_perturbation_gain"
        return None

    def certify(trial):
        cmd, q_trial, replay, _, check = trial
        if check["reason"] != "raw_pass":
            return None
        improved = refine_approach(cmd, q_trial, replay[0], check["grip"], check["mode"])
        if improved is not None:
            check["reason"] = "preferred_approach"
            return improved
        return certify_single(trial)

    def try_original(grip=None):
        if "approach_seed" not in diagnostics:
            if grip is None:
                _, grip = replay_grip(
                    base, sliding_windows(base, controller.future),
                    stop_frame=min(grasp + APPLE_GRASP_CONTACT_WINDOW[1], len(base)),
                )
            result = refine_approach(command, witness, rows, grip, "original")
            if result is not None:
                return result, diagnostics
        diagnostics["reason"] = "kept_original_grasp"
        return None, diagnostics

    def combine_with_depth(full_trial):
        _, _, replay, _, _ = full_trial
        depth, info = apple_centering_depth_offsets(
            command, replay[0], grasp, release, earliest, side, geometry,
        )
        if depth is None:
            return None
        return trial_grip(offsets + depth, "lateral_depth", 1.0, info)

    def improves_grip(trial, before):
        after = trial[-1]["grip"]
        return (
            after["three_finger_ticks"] >= before["three_finger_ticks"] + 3
            and after["opposed_ticks"] >= before["opposed_ticks"] - 1
        )

    if offsets is None:
        _, grip = replay_grip(
            base, sliding_windows(base, controller.future),
            stop_frame=min(grasp + APPLE_GRASP_CONTACT_WINDOW[1], len(base)),
        )
        if depth_only is not None and grip["three_finger_ticks"] < 0.4 * grip["window_ticks"]:
            depth = trial_grip(depth_only, "depth_only", 1.0, depth_info)
            if improves_grip(depth, grip):
                result = certify(depth)
                if result is not None:
                    return result, diagnostics
            elif depth[-1]["reason"] == "raw_pass":
                depth[-1]["reason"] = "insufficient_contact_gain"
        return try_original(grip)

    full = trial_grip(offsets, "lateral", 1.0)
    grip = full[-1]["grip"]
    full_raw = full[-1]["reason"] == "raw_pass"
    tried_depth = not full_raw or grip["three_finger_ticks"] < 0.4 * grip["window_ticks"]
    depth = None
    if tried_depth:
        depth = combine_with_depth(full)
        if depth is not None and (not full_raw or improves_grip(depth, grip)):
            result = certify(depth)
            if result is not None:
                if full_raw:
                    full[-1]["reason"] = "preferred_depth_candidate"
                return result, diagnostics
    result = certify(full)
    if result is not None:
        if depth is not None and depth[-1]["reason"] == "raw_pass":
            depth[-1]["reason"] = "insufficient_contact_gain"
        return result, diagnostics
    if not tried_depth:
        depth = combine_with_depth(full)
    if depth is not None:
        result = certify(depth)
        if result is not None:
            return result, diagnostics
    result = certify(trial_grip(0.5 * offsets, "lateral", 0.5))
    if result is not None:
        return result, diagnostics
    return try_original()


def collect_l9(
    skill: dict,
    onnx: Path | str,
    asset_root: Path | str,
    out: Path | str,
    *,
    start_offset_xy=(0.0, 0.0),
    start_yaw_deg: float = 0.0,
    table_offset_xy=DEFAULT_TABLE_OFFSET_XY,
    table_yaw_deg: float = 0.0,
    basket_offset_xy=(0.0, 0.0),
    basket_yaw_deg: float = 0.0,
    apple_offset_xy=(0.0, 0.0),
    seed: int | None = None,
    randomize_scene: bool = False,
    rounds: int | None = None,
    mode: str = "online",
    record_online: bool = False,
    save_reference: bool = False,
    save_rejected_reference: bool = False,
    vla_check: bool = False,
    corrective_dock: bool = False,
    dock_first: bool = False,
    local_recovery: bool = False,
    basket_arrival_tol_m: float | None = None,
    pre_basket_bridge_ticks: int = DEFAULT_PRE_BASKET_BRIDGE_TICKS,
    stage1a_keep_lead_ticks: int | None = DEFAULT_STAGE1A_KEEP_LEAD_TICKS,
    basket_place_y_shift_m: float | None = None,
    min_basket_apple_clearance_m: float = DEFAULT_MIN_BASKET_APPLE_CLEARANCE_M,
    apple_grasp_z_offset_m: float | None = None,
    foot_audit: bool = True,
    video: bool = False,
    runtime: L9CollectionRuntime | None = None,
    use_cpu: bool = False,
    settled_delivery: bool = False,
    terminal_stance_check: bool = True,
    long_delivery_audit: bool = False,
    center_apple_grasp: bool = False,
    robust_apple_grasp: bool = False,
    apple_stage_rollback: bool = False,
):
    """Generate L-9 feedback packets or select a certified open-loop sequence."""
    if mode not in ("online", "plan_a", "plan_a_rigid"):
        raise ValueError(f"Unsupported L-9 collection mode: {mode}")
    if dock_first and mode != "plan_a_rigid":
        raise ValueError("Dock-first selection requires mode=plan_a_rigid")
    if local_recovery and mode != "plan_a":
        raise ValueError("Local recovery requires mode=plan_a")
    if basket_arrival_tol_m is not None and (
        not np.isfinite(basket_arrival_tol_m) or basket_arrival_tol_m <= 0
    ):
        raise ValueError("Basket arrival tolerance must be positive and finite")
    corrective_dock = corrective_dock or dock_first or local_recovery
    if corrective_dock and mode == "online":
        raise ValueError("A corrective dock candidate requires an open-loop Plan A mode")
    if record_online and mode != "online":
        raise ValueError("Online capture requires mode=online")
    open_loop = mode != "online"
    rigid = mode == "plan_a_rigid"
    if settled_delivery and not open_loop:
        raise ValueError("Settled delivery requires a frozen Plan A reference")
    if long_delivery_audit and not settled_delivery:
        raise ValueError("Long delivery audit requires settled delivery")
    short_delivery_audit = settled_delivery and not long_delivery_audit
    if robust_apple_grasp and not center_apple_grasp:
        raise ValueError("Apple perturbation scoring requires apple centering")
    recorded_hold_ticks = SETTLED_DELIVERY_EXTRA_TICKS if settled_delivery else 0
    audit_only_ticks = SETTLED_DELIVERY_AUDIT_ONLY_TICKS if long_delivery_audit else 0
    if center_apple_grasp and (mode != "plan_a" or not vla_check):
        raise ValueError("Apple centering requires Plan A and both VLA replay horizons")
    if apple_stage_rollback and (mode != "plan_a" or not vla_check):
        raise ValueError("Apple stage rollback requires Plan A and both VLA replay horizons")
    if (save_reference or save_rejected_reference) and not open_loop:
        raise ValueError("Training commands require a sliding-window acceptance gate")
    if rounds is None:
        rounds = 6 if mode == "plan_a" else 2
    if rounds < 0:
        raise ValueError("rounds must be nonnegative")
    t_start = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if vla_check and not open_loop:
        raise ValueError("VLA chunk replay requires a frozen 1D Plan A reference")
    if (record_online or save_reference or save_rejected_reference) and any(out.iterdir()):
        raise FileExistsError(
            f"Reference capture requires an empty output directory: {out}"
        )

    initial = skill["initial"]
    demo_anchors = {
        k: np.asarray(v, dtype=float) for k, v in initial["anchors"].items()
    }
    table_size = np.asarray(initial["scene"]["table_size"], dtype=float)
    base_root_demo = np.asarray(initial["root_pose"], dtype=float).copy()

    # Optional seeded randomization (either full scene or robot-spawn-only).
    if seed is not None:
        rng = np.random.default_rng(seed)
        if randomize_scene:
            sampled = _sample_random_scene(rng, demo_anchors, table_size)
            table_offset_xy = sampled["table_offset_xy"]
            table_yaw_deg = sampled["table_yaw_deg"]
            basket_offset_xy = sampled["basket_offset_xy"]
            basket_yaw_deg = sampled["basket_yaw_deg"]
            apple_offset_xy = sampled["apple_offset_xy"]
            start_offset_xy = sampled["start_offset_xy"]
            start_yaw_deg = sampled["start_yaw_deg"]
        elif start_offset_xy == (0.0, 0.0) and start_yaw_deg == 0.0:
            start_offset_xy, start_yaw_deg = _sample_random_spawn(
                rng, base_root_demo, demo_anchors["basket"][:2]
            )

    # Construct randomized scene anchors: table, basket, apple.
    table_act = demo_anchors["table"].copy()
    table_act[:2] += np.asarray(table_offset_xy, dtype=float)
    table_act[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(table_yaw_deg)))
        * rotation(demo_anchors["table"][3:7])
    ).as_quat(scalar_first=True)

    basket_act = demo_anchors["basket"].copy()
    basket_act[:2] += np.asarray(basket_offset_xy, dtype=float)
    basket_act[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(basket_yaw_deg)))
        * rotation(demo_anchors["basket"][3:7])
    ).as_quat(scalar_first=True)

    # Apple follows the randomized table pose + optional table-local XY offset.
    apple_in_table = _transform_pose_se2(
        demo_anchors["apple"], demo_anchors["table"], table_act
    )
    table_rot = rotation(table_act[3:7]).as_matrix()
    apple_act = apple_in_table.copy()
    apple_act[:3] += table_rot @ np.array(
        [float(apple_offset_xy[0]), float(apple_offset_xy[1]), 0.0]
    )
    anchors = {"table": table_act, "basket": basket_act, "apple": apple_act}

    # Express robot spawn relative to the randomized ground basket's nominal pickup pose.
    base_root_in_basket = _transform_pose_se2(
        base_root_demo, demo_anchors["basket"], basket_act
    )
    spawn_root = base_root_in_basket.copy()
    basket_rot = rotation(basket_act[3:7]).as_matrix()
    spawn_root[:2] += (
        basket_rot
        @ np.array([float(start_offset_xy[0]), float(start_offset_xy[1]), 0.0])
    )[:2]
    spawn_root[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(start_yaw_deg)))
        * rotation(base_root_in_basket[3:7])
    ).as_quat(scalar_first=True)

    if runtime is None:
        runtime = L9CollectionRuntime()
    use_cuda = runtime.predictor is not None and not use_cpu
    if use_cuda and (mode != "plan_a" or not vla_check):
        raise ValueError("CUDA collection requires Plan A and both VLA replay horizons")
    scene, controller = runtime.prepare(asset_root, anchors, table_size, onnx, use_cpu=use_cpu)
    scene.reset(
        spawn_root,
        initial["joint_pos"],
        initial["hand"],
        np.zeros(6),
        np.zeros(29),
    )
    initial_state = scene.snapshot()

    stages = dict(skill["stages"])
    b_hand = int(stages["basket_hand"])
    a_hand = int(stages["apple_hand"])
    b_body = 2 + b_hand
    a_body = 2 + a_hand

    def evaluate_task(rows, at_basket, at_table, manip_start, carry_start, carry_arrival, *, apple_release=None):
        return _evaluate_l9(
            rows, at_basket, at_table, stages, anchors["basket"][:3], anchors["apple"][:3],
            manip_start, (carry_start, carry_arrival),
            min_basket_apple_clearance_m=min_basket_apple_clearance_m,
            apple_release_frame=apple_release,
            short_delivery_audit=short_delivery_audit,
        )

    # Stage-1 walk slice boundaries in demo frames.
    w0 = int(stages.get("stage1_walk_start", stages["basket_grasp"] + 70))
    w1 = int(stages.get("stage1_walk_end", stages["basket_release"] - 10))
    demo_b_rel = int(stages["basket_release"])
    place_onset = int(stages.get("place_onset", max(w1, demo_b_rel - 42)))

    # --- Expand manipulation stages from sparse object-frame keyframes (A-3 paradigm!) ---
    if "keyframes" in skill:
        kfs = skill["keyframes"]
        p_lift, h_lift = expand_l9_keyframes(kfs["stage1a_lift"]["items"], basket_act)
        p_s1c, h_s1c = expand_l9_keyframes(kfs["stage1c_place"]["items"], table_act)
        p_s2, h_s2 = expand_l9_keyframes(kfs["stage2_apple"]["items"], table_act)
        # Concatenate Stage 1c and Stage 2 splines (share boundary frame at stage1c_end)
        p_table = np.concatenate((p_s1c, p_s2[1:]))
        t_hand_raw = np.concatenate((h_s1c, h_s2[1:]))
        t_stance_raw = np.ones((len(p_table), 2), dtype=bool)
        carry_ref_pose = np.asarray(stages["carry_ref_pose"], dtype=float)
    else:
        # Backward compatibility for v1 dense JSON files
        demo_poses = np.asarray(skill["poses"], dtype=float)
        demo_hand = np.asarray(skill["hand"], dtype=float)
        demo_stance = np.asarray(skill["stance"], dtype=bool)
        p_lift = _transform_poses_se2(
            demo_poses[: w0 + 1], demo_anchors["basket"], basket_act
        )
        h_lift = demo_hand[: w0 + 1].copy()
        p_table = _transform_poses_se2(
            demo_poses[place_onset:], demo_anchors["table"], table_act
        )
        t_stance_raw = demo_stance[place_onset:].copy()
        t_hand_raw = demo_hand[place_onset:].copy()
        carry_ref_pose = demo_poses[w1]

    # Trim redundant leading idle frames from Stage 1a (e.g. ep2's 36-frame teleop wait).
    p_lift, h_lift, stage1a_lead_trim = _trim_stage1a_leading_idle(
        p_lift,
        h_lift,
        int(stages["basket_grasp"]),
        keep_lead_ticks=stage1a_keep_lead_ticks,
    )
    b_grasp_in_lift = int(stages["basket_grasp"]) - stage1a_lead_trim

    # --- Build Stage 1a: Lift ground basket in double support + calm rise-to-carry ---
    rise_seg, carry_start_pose = _build_lift_to_carry(
        p_lift[-1], carry_ref_pose, b_hand, n_ticks=LIFT_SETTLE_TICKS
    )
    carry_hand_vec = np.zeros(2, dtype=float)
    carry_hand_vec[b_hand] = 1.0
    stage1a_poses = np.concatenate((p_lift, rise_seg))
    stage1a_stance = np.ones((len(stage1a_poses), 2), dtype=bool)
    stage1a_hand = np.concatenate(
        (h_lift, np.repeat(carry_hand_vec[None], len(rise_seg), axis=0))
    )

    # --- Build Stage 1c + Stage 2: Place basket + pick/drop apple in randomized table frame ---
    # Keep ankles >= 15.5 cm clear of the low table's front edge so shins never bump the table.
    ankles_local_x = [
        float((table_rot.T @ (p_table[0, k, :3] - table_act[:3]))[0]) for k in (4, 5)
    ]
    max_ankle_x = max(ankles_local_x)
    min_edge_x = -float(table_size[0]) / 2.0 - 0.155
    if max_ankle_x > min_edge_x:
        backoff = min(0.045, max_ankle_x - min_edge_x)
        backoff_world = table_rot @ np.array([-backoff, 0.0, 0.0])
        for body_k in (0, 1, 4, 5):
            p_table[:, body_k, :2] += backoff_world[:2]

    b_rel_in_table = demo_b_rel - place_onset
    a_grasp_in_table = int(stages["apple_grasp"]) - place_onset
    a_rel_delta = int(stages["apple_release"]) - int(stages["apple_grasp"])

    # Normalize awkward raw-demo split-lunges & floating idle arms (e.g. ep1 Stage 2).
    p_table, t_stance_raw, t_hand_raw, a_grasp_in_table = (
        _normalize_table_stage_posture(
            p_table,
            t_stance_raw,
            t_hand_raw,
            table_act,
            table_size,
            b_rel_in_table,
            a_grasp_in_table,
            a_hand,
        )
    )
    a_rel_in_table = a_grasp_in_table + a_rel_delta

    # Shift left-hand basket placement leftward (+Y in table frame) to keep rim clear of apple.
    resolved_basket_y_shift = (
        float(basket_place_y_shift_m)
        if basket_place_y_shift_m is not None
        else (DEFAULT_BASKET_PLACE_Y_SHIFT_M if b_hand == 0 else 0.0)
    )
    p_table = _shift_stage1c_basket_place(
        p_table,
        table_rot,
        b_body,
        b_rel_in_table,
        a_grasp_in_table,
        resolved_basket_y_shift,
    )
    resolved_apple_z_offset = (
        float(apple_grasp_z_offset_m)
        if apple_grasp_z_offset_m is not None
        else (DEFAULT_APPLE_GRASP_Z_OFFSET_M if b_hand != a_hand else 0.0)
    )
    p_table = _apply_apple_grasp_z_offset(
        p_table,
        a_body,
        b_rel_in_table,
        a_grasp_in_table,
        a_rel_in_table,
        resolved_apple_z_offset,
    )

    # Append calm post-release settling tail with gentle wrist retraction clear of the basket handle.
    tail_poses = np.repeat(p_table[-1:], SETTLE_TAIL_TICKS, axis=0)
    retract_ramp = _quintic(np.clip(np.arange(SETTLE_TAIL_TICKS) / WRIST_RETRACT_TICKS, 0.0, 1.0))
    pelvis_yaw_end = _yaw(p_table[-1, 0])
    retract_world = Rotation.from_euler("z", pelvis_yaw_end).apply(
        np.array([-0.11, 0.0, 0.12])
    )
    for w_idx in (2, 3):
        tail_poses[:, w_idx, :3] += retract_ramp[:, None] * retract_world
    table_manip_poses = np.concatenate((p_table, tail_poses))
    table_manip_hand = np.concatenate(
        (t_hand_raw, np.zeros((SETTLE_TAIL_TICKS, 2), dtype=float))
    )
    table_manip_stance = np.concatenate(
        (t_stance_raw, np.ones((SETTLE_TAIL_TICKS, 2), dtype=bool))
    )

    # --- Build Stage 1b: Synthesized wide-stance carry walk to randomized table ---
    t_yaw = _yaw(table_act)
    dock_xy = Rotation.from_euler("z", -t_yaw).apply(
        np.r_[p_table[0, 0, :2] - table_act[:2], 0.0]
    )[:2]
    dock_stand = {
        "xy": dock_xy.tolist(),
        "yaw": float(_angle_difference(_yaw(p_table[0, 0]), t_yaw)),
        "xy_tol": 0.10,
        "yaw_tol_deg": 12.0,
    }
    stand = initial["stand_in_basket"]
    if basket_arrival_tol_m is not None:
        stand = {**stand, "xy_tol": basket_arrival_tol_m}
    goal0 = _station_goal(stand, basket_act)
    carry_goal = _station_goal(dock_stand, table_act)
    start_pose = scene.keypoints()

    def timeline(approach_shift, carry_shift, gait):
        loaded, pace = _DOCK_GAITS[gait]
        carry_walk, carry_stance, _ = _plan_approach_to_station(
            carry_start_pose,
            _adjusted_station(dock_stand, table_act, carry_shift),
            table_act,
            stance_width=0.24,
            loaded=loaded,
            pace=pace,
        )
        has_carry_walk = len(carry_walk) > 1
        if has_carry_walk:
            (
                carry_and_table_poses,
                carry_and_table_stance,
                carry_arr_in_seg,
                table_manip_rel,
            ) = _join_carry_to_place(
                carry_walk, carry_stance, table_manip_poses, table_manip_stance
            )
            carry_and_table_hand = np.concatenate(
                (
                    np.repeat(carry_hand_vec[None], table_manip_rel, axis=0),
                    table_manip_hand,
                )
            )
        else:
            carry_and_table_poses = table_manip_poses
            carry_and_table_stance = table_manip_stance
            carry_and_table_hand = table_manip_hand
            carry_arr_in_seg = 0
            table_manip_rel = 0

        # Stitch Stage 1a -> Stage 1b/1c/2 (carry_walk[0] == carry_start_pose == stage1a_poses[-1]).
        full_manip_poses = np.concatenate((stage1a_poses, carry_and_table_poses[1:]))
        full_manip_stance = np.concatenate((stage1a_stance, carry_and_table_stance[1:]))
        full_manip_hand = np.concatenate((stage1a_hand, carry_and_table_hand[1:]))
        carry_start_rel = len(stage1a_poses) - 1
        carry_arr_rel = carry_start_rel + carry_arr_in_seg
        table_start_rel = carry_start_rel + table_manip_rel

        # --- Build Stage 0: Approach randomized ground basket ---
        walk0_poses, walk0_stance, _ = _plan_approach_to_station(
            start_pose,
            _adjusted_station(stand, basket_act, approach_shift),
            basket_act,
            stance_width=0.23,
        )
        has_approach = len(walk0_poses) > 1
        if has_approach:
            target, stance, manip_start = _join_approach_to_manip(
                walk0_poses,
                walk0_stance,
                full_manip_poses,
                full_manip_stance,
                bridge_ticks=pre_basket_bridge_ticks,
            )
            hand = np.concatenate(
                (np.repeat(h_lift[:1], manip_start, axis=0), full_manip_hand)
            )
            arrival_frame = len(walk0_poses) - 1
        else:
            target = full_manip_poses.copy()
            stance = full_manip_stance.copy()
            hand = full_manip_hand.copy()
            manip_start = 0
            arrival_frame = 0

        carry_start = manip_start + carry_start_rel
        if mode == "plan_a" and has_approach:
            _align_pickup_station(
                target, arrival_frame, manip_start, carry_start, approach_shift, has_carry_walk,
            )
        carry_arr = manip_start + carry_arr_rel
        table_start = manip_start + table_start_rel
        b_grasp = manip_start + b_grasp_in_lift
        b_rel = table_start + b_rel_in_table
        a_grasp = table_start + a_grasp_in_table
        a_rel = table_start + a_rel_in_table
        basket_settle_frame = min(a_grasp - 15, b_rel + 28)

        return _Timeline(
            target,
            stance,
            hand,
            has_approach,
            has_carry_walk,
            arrival_frame,
            manip_start,
            carry_start,
            carry_arr,
            b_grasp,
            b_rel,
            a_grasp,
            a_rel,
            basket_settle_frame,
        )

    nominal = timeline(np.zeros(2), np.zeros(2), 0)
    (
        target,
        stance,
        hand,
        has_approach,
        has_carry_walk,
        arrival_frame,
        manip_start,
        carry_start,
        carry_arr,
        b_grasp,
        b_rel,
        a_grasp,
        a_rel,
        basket_settle_frame,
    ) = nominal

    demo_apple_world = _transform_point_se2(
        demo_anchors["apple"][:3], demo_anchors["table"], table_act
    )
    demo_apple_placed_world = _transform_point_se2(
        stages["apple_demo_placed_xyz"], demo_anchors["table"], table_act
    )

    ik = WalkingIK(scene.model, anchor_liftoff=mode == "plan_a")
    qpos0 = scene.data.qpos.copy()

    best_result = None
    best_score = None
    dock_seed = None
    dock_seed_score = None
    recovery_seeds = []
    basket_seed = None
    basket_recovery = None
    basket_selected = False
    legacy_exhausted = False
    legacy_dock_tried = False
    attempt_logs = []
    working_target = target.copy()
    stations_xy = np.zeros((2, 2))
    wrist_delta = np.zeros((4, 3))
    dock_gait = 0
    trials_on_gait = 0
    last_geometry = None
    # The nominal ankles clear the front edge by design. Do not optimize a
    # reference landing entirely into the table's front edge.
    nominal_front_x = max(
        (table_rot.T @ (p_table[0, foot, :3] - table_act[:3]))[0] for foot in (4, 5)
    )
    dock_forward_limit = max(0.0, -table_size[0] / 2 - 0.045 - nominal_front_x)

    if rigid:
        # The fractional default is the legacy feedforward variant. Bound
        # the first proposal too, so long layouts cannot bypass retry caps.
        if has_approach:
            stations_xy[0] = _bounded_vector(
                0.25 * (goal0[:2] - target[0, 0, :2]), 0.70
            )
        if has_carry_walk:
            stations_xy[1] = _bounded_vector(
                0.35 * (carry_goal[:2] - target[carry_start, 0, :2]), 0.75
            )
    reg_cap_1, reg_cap_2 = (0.080, 0.100) if rigid else (0.055, 0.070)
    cached_base_ik = None
    cached_prefix = None

    corrective_audits = []
    corrective_diagnostics = None
    early_seed = None
    early_result = None
    early_dock = None
    docking_vla = None
    legacy_raw_fallback = None
    docking_prefixes = {}
    search_cache = FrozenPrefixes(scene, controller, initial_state) if local_recovery else None
    repaired_grasp = None
    placement_retry = False
    rollback_attempts = []
    rollback_vla = rollback_cpu = rollback_baseline = None

    def repair_touch(cmd, witness, hands, observed, evaluate, grasp, release, earliest):
        """Try the existing optimizer before discarding a locally repairable contact."""
        if not center_apple_grasp or not _local_grasp_touch(observed, earliest, grasp):
            return None, None
        repaired, info = _try_centered_apple_grasp(
            scene, controller, runtime.cpu_controller(onnx, scene) if use_cuda else None,
            initial_state, cmd, witness, hands, observed, evaluate,
            grasp=grasp, release=release, earliest=earliest, side=a_hand,
            recorded_hold_ticks=recorded_hold_ticks, audit_only_ticks=audit_only_ticks,
            strict_table=True, robust_apple_grasp=robust_apple_grasp, search_cache=search_cache,
        )
        info["before_table_peak_N"] = max(r["robot_table_N"] for r in observed)
        return repaired, info

    def run_measured_docking(
        seed, *, run_vla=False, source_attempt=None,
        gain=1.0, max_shift=0.16, clearance=0.095, fresh_operation=False,
    ):
        nonlocal repaired_grasp
        from .docking import try_fresh_measured_docking, try_measured_docking

        (
            _,
            _,
            _,
            seed_rows,
            _,
            seed_windows,
            seed_witness,
            seed_target,
            seed_apple_shift,
            seed_basket_shift,
            seed_nav,
            seed_teacher_indices,
            seed_timeline,
            seed_stations,
            seed_wrists,
            seed_gait,
        ) = seed
        source = _Timeline(*seed_timeline)
        seed_command = seed_windows[:, 0]
        fork_frame = max(0, source.carry_arr - FUTURE)
        visible_prefix = fork_frame + FUTURE
        prefix_key = seed_command[:visible_prefix].tobytes(), source.hand[:fork_frame].tobytes()
        frames = {
            "carry_arrival_frame": source.carry_arr,
            "basket_release_frame": source.b_rel,
            "apple_grasp_frame": source.a_grasp,
            "apple_release_frame": source.a_rel,
            "basket_settle_frame": source.basket_settle_frame,
        }

        def evaluate_docking(result, d, *, release=None):
            arr = arrival(result[source.arrival_frame]["actual"][0], goal0, stand)
            dock = arrival(result[d]["actual"][0], carry_goal, dock_stand)
            task = evaluate_task(
                result, arr, dock, source.manip_start, source.carry_start, d, apple_release=release,
            )
            return task, arr, dock

        def replay_docking(
            cmd, hands, *, snapshot_frame=None, stop_frame=None, arrival_gate=None, apple_fork=None,
        ):
            prefix = None
            # The latest packet in the prefix saw index fork_frame - 1 + FUTURE.
            # Compare all those references and the executed hand commands.
            if (
                fork_frame and (stop_frame is None or stop_frame >= fork_frame)
                and prefix_key == (cmd[:visible_prefix].tobytes(), hands[:fork_frame].tobytes())
            ):
                if prefix_key not in docking_prefixes:
                    rows, actions, forces, _ = _search_packets(
                        scene, controller, initial_state, seed_windows, source.hand,
                        stop_frame=fork_frame, cache=search_cache, stage="docking_prefix",
                    )
                    docking_prefixes[prefix_key] = _ReplayPrefix(
                        scene.snapshot(), controller.snapshot(), rows[:-1], actions, forces,
                    )
                prefix = docking_prefixes[prefix_key]
            return _search_packets(
                scene, controller, initial_state, sliding_windows(cmd, FUTURE), hands,
                prefix=prefix, snapshot_frame=snapshot_frame, stop_frame=stop_frame,
                arrival_gate=arrival_gate, cache=search_cache, stage="docking", apple_fork=apple_fork,
            )

        def audit_docking(cmd, witness, hand, frames):
            # Both docking solvers abandon this landing on a miss. Only the
            # successful landings can use the suffix for wrist refinement.
            frame = frames["carry_arrival_frame"]
            gate = (frame, carry_goal, dock_stand) if mode == "plan_a" else None
            fork = _apple_approach_start(frames["basket_settle_frame"], frames["apple_grasp_frame"]) - FUTURE
            result, motors, forces, _ = replay_docking(cmd, hand, arrival_gate=gate, apple_fork=fork)
            candidate_audit = {}
            if source_attempt is not None:
                candidate_audit.update(
                    source_attempt=source_attempt,
                    step_gain=gain,
                    step_limit_m=max_shift,
                    planned_ankle_clearance_m=clearance,
                )
            if fresh_operation:
                candidate_audit["fresh_table_operation"] = True
            corrective_audits.append(candidate_audit)
            peak = float(forces.max(initial=0))
            if len(motors) < len(hand):
                candidate_audit.update(
                    passed=False,
                    table_arrival=arrival(result[-1]["actual"][0], carry_goal, dock_stand),
                    failed_checks=["arrived_at_table"],
                    stopped_at_frame=frame,
                    skipped_control_ticks=len(hand) - frame,
                    prefix_interfoot_peak_N=peak,
                    prefix_robot_table_peak_N=max(row["robot_table_N"] for row in result),
                )
                return None
            task, arr, dock = evaluate_docking(result, frame)
            fk = _fk_certificate_1d(scene, cmd, witness)
            repair = None
            if task["passed"] and fk["passed"] and peak <= 1.0 and task["peak_robot_table_N"] > 1.0:
                release = frames["apple_release_frame"]
                def evaluate_repair(observations):
                    return evaluate_docking(
                        observations, frame, release=release if settled_delivery else None,
                    )[0]

                fixed, info = repair_touch(
                    cmd, witness, hand, result, evaluate_repair,
                    frames["apple_grasp_frame"], release, frames["basket_settle_frame"],
                )
                if info is not None:
                    candidate_audit.update(
                        grasp_touch_repair=info["selected"], before_table_peak_N=info["before_table_peak_N"],
                    )
                if fixed is not None:
                    repair = fixed, info
                    replay = fixed[2]
                    result, motors = replay[0][:len(hand) + 1], replay[1][:len(hand)]
                    peak = float(replay[2].max(initial=0))
                    task, arr, dock = evaluate_docking(
                        replay[0], frame, release=release if settled_delivery else None,
                    )
                    fk = _fk_certificate_1d(scene, fixed[0], fixed[1])
            candidate_audit.update(
                passed=bool(task["passed"] and fk["passed"] and peak <= 1.0 and task["peak_robot_table_N"] <= 1.0),
                table_arrival=dock,
                failed_checks=[name for name, ok in task["checks"].items() if not ok],
                interfoot_peak_N=peak,
                peak_robot_table_N=task["peak_robot_table_N"],
                fk_passed=fk["passed"],
            )
            return {
                "rows": result,
                "actions": motors,
                "repair": repair,
                "task": task,
                "arrival": dock,
                "approach_arrival": arr,
                "interfoot_peak_N": peak,
                "fk_passed": fk["passed"],
            }

        def measure_docking(cmd, hands, frame, *, through_frame=None):
            rows, _, forces, _ = replay_docking(
                cmd, hands, snapshot_frame=frame,
                stop_frame=frame if through_frame is None else through_frame,
            )
            clean = forces[:frame].max(initial=0) <= 1.0 and max(
                row["robot_table_N"] for row in rows[:frame + 1]
            ) <= 1.0
            return rows, clean

        arrived = seed_rows[source.carry_arr]
        solve_dock = try_measured_docking
        operation_args = {
            "join_to_place": _join_carry_to_place,
            "arrived_pose": arrived["actual"],
            "arrived_qpos": arrived["qpos"],
        }
        if fresh_operation:
            solve_dock = try_fresh_measured_docking
            operation_args = {
                "dock_stand": dock_stand,
                "operation": table_manip_poses,
                "operation_stance": table_manip_stance,
                "operation_hand": table_manip_hand,
                "operation_start": source.b_rel - b_rel_in_table,
                "future": FUTURE,
                "measure": measure_docking,
                "apple_world": demo_apple_world,
                "apple_drop_world": demo_apple_placed_world,
            }
        adjusted = solve_dock(
            ik=ik,
            qpos0=qpos0,
            cmd=seed_command,
            witness=seed_witness,
            target=seed_target,
            stance=source.stance,
            hand=source.hand,
            frames=frames,
            dock_goal=carry_goal,
            table=table_act,
            table_size=table_size,
            basket_body=b_body,
            apple_body=a_body,
            blend_seam=_blend_ik_seam,
            audit_candidate=audit_docking,
            gain=gain,
            max_shift=max_shift,
            clearance=clearance,
            apple_stage_rollback=apple_stage_rollback,
            **operation_args,
        )
        if adjusted is not None:
            shifted = adjusted.frames
            if adjusted.audit.get("repair") is not None:
                repaired_grasp = adjusted.audit["repair"]
                adjusted.cmd, adjusted.witness, _, vla, _ = repaired_grasp[0]
            elif run_vla:
                def evaluate_roundtrip(rows):
                    return evaluate_docking(rows, shifted["carry_arrival_frame"])[0]

                vla = _audit_vla_roundtrip(
                    scene, controller, initial_state, adjusted.cmd, adjusted.hand, evaluate_roundtrip
                )
            else:
                vla = None
            new_timing = source._replace(
                target=adjusted.target,
                stance=adjusted.stance,
                hand=adjusted.hand,
                carry_arr=shifted["carry_arrival_frame"],
                b_rel=shifted["basket_release_frame"],
                a_grasp=shifted["apple_grasp_frame"],
                a_rel=shifted["apple_release_frame"],
                basket_settle_frame=shifted["basket_settle_frame"],
            )
            result = adjusted.audit
            result_tuple = (
                result["task"],
                result["approach_arrival"],
                result["arrival"],
                result["rows"],
                result["actions"],
                sliding_windows(adjusted.cmd, FUTURE),
                adjusted.witness,
                adjusted.target,
                np.asarray(adjusted.diagnostics.get("apple_retarget_shift_xy_m", seed_apple_shift)),
                np.asarray(adjusted.diagnostics.get("basket_retarget_shift_xy_m", seed_basket_shift)),
                seed_nav,
                seed_teacher_indices,
                new_timing,
                seed_stations,
                seed_wrists,
                seed_gait,
            )
            if source_attempt is not None:
                adjusted.diagnostics.update(
                    source_attempt=source_attempt,
                    step_gain=gain,
                    step_limit_m=max_shift,
                    planned_ankle_clearance_m=clearance,
                    source_table_xy_error_m=seed[2]["xy_error_m"],
                )
            return result_tuple, adjusted.diagnostics, vla
        return None

    def confirm_legacy_docking(seed):
        nonlocal legacy_raw_fallback
        replacement = run_measured_docking(seed, run_vla=local_recovery and vla_check)
        if replacement is not None:
            vla = replacement[2]
            if vla is not None and not (
                vla["passed"]
                and all(run["robot_table_peak_50hz_N"] <= 1.0 for run in vla["variants"].values())
            ):
                corrective_audits[-1]["vla_passed"] = False
                legacy_raw_fallback = replacement
                return None
        return replacement

    def ik_frame_count(start, *checkpoints, blend=0):
        if mode != "plan_a":
            return None
        following = min(
            (frame for frame in checkpoints if frame is not None and frame >= start),
            default=n_frames,
        )
        # Just before the next replan the controller still sees FUTURE old poses.
        # Keep the original seam duration even when those phases overlap.
        return min(n_frames, max(following + FUTURE, start + blend)) - start

    def evaluate_apple_trial(observations, release, *, terminal):
        return evaluate_task(
            observations,
            arrival(observations[arrival_frame]["actual"][0], goal0, stand),
            arrival(observations[carry_arr]["actual"][0], carry_goal, dock_stand),
            manip_start, carry_start, carry_arr, apple_release=release if terminal else None,
        )

    for attempt in range(rounds + 1 + int(local_recovery)):
        recover_basket = attempt > rounds
        if recover_basket:
            if dock_seed is not None:
                legacy_dock_tried = True
                replacement = confirm_legacy_docking(dock_seed)
                if replacement is not None:
                    best_result, corrective_diagnostics, docking_vla = replacement
                    break
            if basket_seed is None:
                break
            basket_source_attempt, stations_xy, wrist_delta, dock_gait = basket_seed
            last_geometry = None
        elif legacy_exhausted:
            continue
        scene.restore(initial_state)
        controller.reset()
        if mode == "plan_a":
            geometry = stations_xy.tobytes(), wrist_delta.tobytes(), dock_gait
            if geometry != last_geometry:
                built = timeline(*stations_xy, dock_gait)
                (
                    target,
                    stance,
                    hand,
                    has_approach,
                    has_carry_walk,
                    arrival_frame,
                    manip_start,
                    carry_start,
                    carry_arr,
                    b_grasp,
                    b_rel,
                    a_grasp,
                    a_rel,
                    basket_settle_frame,
                ) = built
                working_target = target.copy()
                _bake_wrist(
                    working_target,
                    b_body,
                    manip_start + 15,
                    b_grasp,
                    carry_start,
                    wrist_delta[0],
                )
                _bake_wrist(
                    working_target, b_body, carry_arr, b_rel, b_rel + 12, wrist_delta[1]
                )
                _bake_wrist(
                    working_target,
                    a_body,
                    basket_settle_frame + 5,
                    a_grasp,
                    a_rel,
                    wrist_delta[2],
                )
                _bake_wrist(
                    working_target,
                    a_body,
                    a_grasp + 10,
                    a_rel,
                    a_rel + 18,
                    wrist_delta[3],
                )
                cached_base_ik = None
                last_geometry = geometry
        iter_target = working_target.copy()
        n_frames = len(iter_target)
        if mode == "plan_a":
            count = ik_frame_count(
                0, arrival_frame if has_approach else None,
                carry_arr if has_carry_walk else None, basket_settle_frame,
            )
            # Reuse the first segment across downstream changes. With both
            # feet down at the cutoff, IK cannot depend on a later touchdown.
            key = None
            if stance[count - 1].all():
                key = iter_target[:count].tobytes(), stance[:count].tobytes()
            if key is not None and cached_prefix is not None and key == cached_prefix[0]:
                base_ik = cached_prefix[1]
            else:
                base_ik = ik.solve(iter_target, stance, qpos0, frame_count=count)
                if key is not None:
                    cached_prefix = key, base_ik
        else:
            if cached_base_ik is None:
                cached_base_ik = ik.solve(iter_target, stance, qpos0)
            base_ik = cached_base_ik
        feasible, ik_state = (array.copy() for array in base_ik)
        command_offsets = None
        if rigid:
            command_offsets = _rigid_leg_translation(
                feasible[:, 0, :2], 0, arrival_frame, stations_xy[0]
            )
            command_offsets += _rigid_leg_translation(
                feasible[:, 0, :2], carry_start, carry_arr, stations_xy[1]
            )
            _translate_rigid_fk(feasible, ik_state, command_offsets)
        projection = (
            None
            if open_loop
            else BimanualFeasibleReference(ik, ik_state, feasible, qpos0)
        )

        rows = []
        actions = []
        windows = []
        witnesses = []
        nav_log = []
        teacher_index_log = []
        wrist_fb = [np.zeros(3), np.zeros(3)]
        handoff0_done = False
        carry_handoff_done = False
        stage2_retargeted = False
        table_fault = None
        apple_shift_xy = np.zeros(2)
        basket_shift_xy = np.zeros(2)

        f = 0
        if search_cache is not None and has_approach and 0 < arrival_frame < min(carry_arr, basket_settle_frame):
            # The first measured replan happens at arrival_frame. Freeze only
            # the incoming packets, including their original pre-IK lookahead.
            # Always execute the handoff itself below, even on an exact hit.
            f = arrival_frame
            indices = sliding_indices(len(feasible), FUTURE)[:f]
            incoming = feasible[indices]
            rows, actions, _, _ = _search_packets(
                scene, controller, initial_state, incoming, hand[:f],
                cache=search_cache, stage="approach",
            )
            rows.pop()  # The loop observes the handoff once in its usual place.
            windows, witnesses = list(incoming), list(ik_state[indices])
        while f < n_frames:
            row = _observe(scene)
            rows.append(row)

            if recover_basket and basket_recovery is None and f == arrival_frame:
                measured = row["actual"]
                at_basket = arrival(measured[0], goal0, stand)
                basket_recovery = {
                    "source_attempt": basket_source_attempt,
                    "attempt": attempt,
                    "start_frame": f,
                    "source_arrival": at_basket,
                    "foot_ground_N": row["foot_ground_N"].tolist(),
                }
                if (
                    not at_basket["passed"]
                    and np.min(row["foot_ground_N"]) >= 20.0
                    and np.linalg.norm(row["basket"][:2] - basket_act[:2]) <= 0.015
                ):
                    correction = _bounded_vector(goal0[:2] - measured[0, :2], 0.16)
                    turn = float(np.clip(
                        _angle_difference(goal0[2], _yaw(measured[0])), -0.25, 0.25
                    ))
                    walk, support = _walk_leg(
                        measured, correction, turn, stance_width=0.23, approach=True
                    )
                    # A bounded corrective step may end at a different station
                    # from the original walk. Move only the unissued body
                    # targets after the new landing, never the walking prefix.
                    station_change = walk[-1, 0, :2] - iter_target[f, 0, :2]
                    added = len(walk) - 1
                    iter_target = np.concatenate((iter_target[:f], walk, iter_target[f + 1 :]))
                    target = np.concatenate((target[:f], walk, target[f + 1 :]))
                    stance = np.concatenate((stance[:f], support, stance[f + 1 :]))
                    hand = np.concatenate((
                        hand[:f], np.repeat(hand[f : f + 1], len(walk), axis=0), hand[f + 1 :]
                    ))
                    arrival_frame += added
                    manip_start += added
                    carry_start += added
                    carry_arr += added
                    b_grasp += added
                    b_rel += added
                    a_grasp += added
                    a_rel += added
                    basket_settle_frame += added
                    n_frames += added
                    if np.linalg.norm(station_change) > 1e-6:
                        for poses in (target, iter_target):
                            _align_pickup_station(
                                poses, arrival_frame, arrival_frame + 1, carry_start,
                                station_change, has_carry_walk,
                            )
                    q_prev = witnesses[-1][0].copy()
                    tail_fk, tail_q = ik.solve(
                        iter_target[f:], stance[f:], scene.data.qpos.copy(),
                        frame_count=ik_frame_count(
                            f, arrival_frame if has_approach else None,
                            carry_arr if has_carry_walk else None, basket_settle_frame,
                            blend=16,
                        ),
                    )
                    # Preserve the command origin at the splice. The new physical
                    # step is in the scene frame and has no accumulating lead.
                    gauge = q_prev[:2] - tail_q[0, :2]
                    q_prev[:2] -= gauge
                    tail_fk, tail_q = _blend_ik_seam(
                        ik, q_prev, tail_q, tail_fk, qpos0, n_blend=16
                    )
                    command_offsets = np.broadcast_to(gauge, (n_frames, 2))
                    _translate_rigid_fk(tail_fk, tail_q, command_offsets[f:f + len(tail_q)])
                    feasible = np.concatenate((feasible[:f], tail_fk))
                    ik_state = np.concatenate((ik_state[:f], tail_q))
                    basket_recovery.update(
                        frames_added=added,
                        physical_step_delta_xy_m=correction.tolist(),
                        command_seam_translation_xy_m=gauge.tolist(),
                    )

            # Place the supported pickup in scene coordinates. A fixed command
            # origin preserves the preceding foot position across the seam.
            if has_approach and not handoff0_done and f == arrival_frame:
                handoff0_done = True
                actual_pose = row["actual"]
                anchor_pickup = mode == "plan_a"
                if anchor_pickup:
                    landed_feet = actual_pose[4:6].copy()
                    delta_xy = (landed_feet[:, :2] - iter_target[f, 4:6, :2]).mean(axis=0)
                    landed_feet[:, 2] = 0.034
                    landed_feet[:, 3:7] = Rotation.from_euler(
                        "z", np.array([_yaw(foot) for foot in landed_feet])[:, None]
                    ).as_quat(scalar_first=True)
                    planted_end = carry_start + 1 if has_carry_walk else n_frames
                    iter_target[f:planted_end, 4:6] = landed_feet
                else:
                    delta_xy = actual_pose[0, :2] - iter_target[f, 0, :2]
                dnorm = float(np.linalg.norm(delta_xy))
                if anchor_pickup or dnorm > 0.005:
                    if not anchor_pickup:
                        delta_xy = delta_xy * min(1.0, reg_cap_1 / dnorm)
                    t_rem = np.arange(f, n_frames)
                    weight = np.ones(len(t_rem), dtype=float)
                    if has_carry_walk:
                        decay_end = min(n_frames - 1, carry_start + 50)
                        sel_d = t_rem >= carry_start
                        u_d = np.clip(
                            (t_rem[sel_d] - carry_start)
                            / max(1, decay_end - carry_start),
                            0.0,
                            1.0,
                        )
                        weight[sel_d] = 1.0 - _quintic(u_d)
                    else:
                        u_d = np.clip((t_rem - f) / 60.0, 0.0, 1.0)
                        weight = 1.0 - _quintic(u_d)
                    shift = weight[:, None] * delta_xy
                    for k in ((0, 1) if anchor_pickup else (0, 1, 4, 5)):
                        iter_target[f:, k, :2] += shift
                    q_prev = witnesses[-1][0].copy() if witnesses else None
                    if anchor_pickup or q_prev is None:
                        q_seed = scene.data.qpos.copy()
                    else:
                        q_seed = qpos0.copy()
                        if command_offsets is not None:
                            q_prev[:2] -= command_offsets[f - 1]
                        q_seed[ik.root_q : ik.root_q + 7] = q_prev[:7]
                        q_seed[ik.qidx] = q_prev[7:]
                    seam_blend = min(20, max(10, manip_start - arrival_frame))
                    tail_fk, tail_q = ik.solve(
                        iter_target[f:], stance[f:], q_seed,
                        frame_count=ik_frame_count(
                            f, carry_arr if has_carry_walk else None, basket_settle_frame,
                            blend=seam_blend,
                        ),
                    )
                    if anchor_pickup and q_prev is not None:
                        prev_midpoint = windows[-1][0, 4:6, :2].mean(axis=0)
                        gauge = prev_midpoint - tail_fk[0, 4:6, :2].mean(axis=0)
                        q_prev[:2] -= gauge
                        command_offsets = np.broadcast_to(gauge, (n_frames, 2))
                    tail_fk, tail_q = _blend_ik_seam(
                        ik, q_prev, tail_q, tail_fk, qpos0, n_blend=seam_blend
                    )
                    if rigid:
                        # No frame after arrival was emitted. Recompute only
                        # the subsequent leg's ramp from the new nominal IK.
                        command_offsets[f:] = command_offsets[f] + _rigid_leg_translation(
                            tail_fk[:, 0, :2],
                            carry_start - f,
                            carry_arr - f,
                            stations_xy[1],
                        )
                    if command_offsets is not None:
                        _translate_rigid_fk(tail_fk, tail_q, command_offsets[f:f + len(tail_q)])
                    feasible = np.concatenate((feasible[:f], tail_fk))
                    ik_state = np.concatenate((ik_state[:f], tail_q))
                    if projection is not None:
                        projection = BimanualFeasibleReference(
                            ik, ik_state, feasible, qpos0
                        )

            # Re-solve the operation over the measured stance. In Plan A the
            # physical stance and the preceding commands can be in different XY
            # coordinates. Register that offset once, outside the joint blend.
            if has_carry_walk and not carry_handoff_done and f == carry_arr:
                carry_handoff_done = True
                actual_pose = row["actual"]
                align_stance = mode == "plan_a"
                if align_stance:
                    table_fault = _table_handoff_fault(
                        rows, basket_act[2], b_hand, carry_goal[:2], iter_target[f, 2:4, :3],
                    )
                    if table_fault:
                        # Never solve the table motion around a fallen / empty
                        # robot. Retain the original lookahead for prefix replay.
                        break
                    delta_xy = (actual_pose[4:6, :2] - iter_target[f, 4:6, :2]).mean(axis=0)
                else:
                    delta_xy = actual_pose[0, :2] - iter_target[f, 0, :2]
                dnorm = float(np.linalg.norm(delta_xy))
                if dnorm > 0.005:
                    if not align_stance:
                        delta_xy = delta_xy * min(1.0, reg_cap_2 / dnorm)
                    iter_target[f:, 0, :2] += delta_xy
                    iter_target[f:, 1, :2] += delta_xy
                for fk in (4, 5):
                    landed_f = actual_pose[fk].copy()
                    landed_f[2] = 0.034
                    landed_f[3:7] = Rotation.from_euler("z", _yaw(landed_f)).as_quat(
                        scalar_first=True
                    )
                    iter_target[f:, fk] = landed_f
                q_prev = witnesses[-1][0].copy() if witnesses else None
                q_seed = qpos0.copy()
                if align_stance or q_prev is None:
                    q_seed = scene.data.qpos.copy()
                else:
                    if command_offsets is not None:
                        q_prev[:2] -= command_offsets[f - 1]
                    q_seed[ik.root_q : ik.root_q + 7] = q_prev[:7]
                    q_seed[ik.qidx] = q_prev[7:]
                tail_fk, tail_q = ik.solve(
                    iter_target[f:], stance[f:], q_seed,
                    frame_count=ik_frame_count(f, basket_settle_frame, blend=24),
                )
                if align_stance and q_prev is not None:
                    prev_midpoint = windows[-1][0, 4:6, :2].mean(axis=0)
                    gauge = prev_midpoint - tail_fk[0, 4:6, :2].mean(axis=0)
                    q_prev[:2] -= gauge
                    command_offsets = np.broadcast_to(gauge, (n_frames, 2))
                tail_fk, tail_q = _blend_ik_seam(
                    ik, q_prev, tail_q, tail_fk, qpos0, n_blend=24
                )
                if command_offsets is not None:
                    _translate_rigid_fk(tail_fk, tail_q, command_offsets[f:f + len(tail_q)])
                feasible = np.concatenate((feasible[:f], tail_fk))
                ik_state = np.concatenate((ik_state[:f], tail_q))
                if projection is not None:
                    projection = BimanualFeasibleReference(
                        ik, ik_state, feasible, qpos0
                    )

            # Inter-stage dynamic retargeting: after basket settles on randomized table,
            # retarget Stage-2 apple grasp to ACTUAL randomized apple XY AND drop to ACTUAL
            # settled basket's robot-facing open pocket (with rim-clearing vertical lift).
            if not stage2_retargeted and f == basket_settle_frame:
                stage2_retargeted = True
                actual_apos = row["apple"][:3]
                actual_bpos = row["basket"][:3]
                actual_brot = rotation(row["basket"][3:]).as_matrix()

                raw_a_shift = actual_apos[:2] - demo_apple_world[:2]
                a_norm = float(np.linalg.norm(raw_a_shift))
                apple_shift_xy = (
                    raw_a_shift * min(1.0, 0.18 / a_norm)
                    if a_norm > 1e-6
                    else np.zeros(2)
                )

                if actual_bpos[2] > scene.table_top_z:
                    robot_in_basket = actual_brot.T @ (
                        row["actual"][0, :3] - actual_bpos
                    )
                    pocket_sign = -1.0 if robot_in_basket[0] < 0.0 else 1.0
                    pocket_world = actual_bpos + actual_brot @ np.array(
                        [pocket_sign * 0.085, 0.0, 0.0]
                    )
                    raw_b_shift = pocket_world[:2] - demo_apple_placed_world[:2]
                    b_norm = float(np.linalg.norm(raw_b_shift))
                    basket_shift_xy = (
                        raw_b_shift * min(1.0, 0.22 / b_norm)
                        if b_norm > 1e-6
                        else np.zeros(2)
                    )
                else:
                    b_norm = 0.0
                    basket_shift_xy = np.zeros(2)

                t_idx = np.arange(n_frames)
                g_in_start = f
                g_in_end = max(g_in_start + 1, a_grasp - 10)
                t_start_f = min(a_grasp + 12, a_rel - 5)
                t_end_f = max(t_start_f + 1, a_rel)

                # Build smooth piecewise XY shift profile: 0 -> apple_shift -> basket_shift.
                xy_profile = np.zeros((n_frames, 2), dtype=float)
                sel_in = (t_idx >= g_in_start) & (t_idx <= g_in_end)
                u_in = (t_idx[sel_in] - g_in_start) / (g_in_end - g_in_start)
                xy_profile[sel_in] = _quintic(u_in)[:, None] * apple_shift_xy
                sel_hold = (t_idx > g_in_end) & (t_idx < t_start_f)
                xy_profile[sel_hold] = apple_shift_xy
                sel_tr = (t_idx >= t_start_f) & (t_idx <= t_end_f)
                u_tr = (t_idx[sel_tr] - t_start_f) / (t_end_f - t_start_f)
                w_tr = _quintic(u_tr)[:, None]
                xy_profile[sel_tr] = (
                    1.0 - w_tr
                ) * apple_shift_xy + w_tr * basket_shift_xy
                xy_profile[t_idx > t_end_f] = basket_shift_xy

                iter_target[f:, a_body, :2] += xy_profile[f:]

                # Gentle pelvis/torso lean whenever apple or basket target shifted significantly.
                lean_profile = np.zeros((n_frames, 2), dtype=float)
                for idx_t in range(f, n_frames):
                    p_norm = float(np.linalg.norm(xy_profile[idx_t]))
                    if p_norm > 0.05:
                        lean_scale = min(0.35, 0.065 / p_norm)
                        lean_profile[idx_t] = xy_profile[idx_t] * lean_scale
                iter_target[f:, 0, :2] += lean_profile[f:]
                iter_target[f:, 1, :2] += lean_profile[f:]

                # Rim-clearing vertical lift during apple transit over basket wall.
                if actual_bpos[2] > scene.table_top_z:
                    rim_clear_z = float(actual_bpos[2] + 0.245)
                    transit_peak = float(iter_target[sel_tr, a_body, 2].max())
                    z_boost = float(
                        np.clip(rim_clear_z - transit_peak + 0.05, 0.0, 0.085)
                    )
                    if z_boost > 0.005:
                        bell = np.sin(np.pi * np.clip(u_tr, 0.0, 1.0)) ** 1.2
                        end_lift = 0.025 * _quintic(u_tr)
                        iter_target[sel_tr, a_body, 2] += z_boost * bell + end_lift
                        iter_target[t_idx > t_end_f, a_body, 2] += 0.025

                q_prev = witnesses[-1][0].copy() if witnesses else None
                q_seed = qpos0.copy()
                if q_prev is not None:
                    if command_offsets is not None:
                        q_prev[:2] -= command_offsets[f - 1]
                    q_seed[ik.root_q : ik.root_q + 7] = q_prev[:7]
                    q_seed[ik.qidx] = q_prev[7:]
                else:
                    q_seed = scene.data.qpos.copy()
                tail_fk, tail_q = ik.solve(iter_target[f:], stance[f:], q_seed)
                tail_fk, tail_q = _blend_ik_seam(
                    ik, q_prev, tail_q, tail_fk, qpos0, n_blend=16
                )
                if command_offsets is not None:
                    _translate_rigid_fk(tail_fk, tail_q, command_offsets[f:])
                feasible = np.concatenate((feasible[:f], tail_fk))
                ik_state = np.concatenate((ik_state[:f], tail_q))
                if open_loop:
                    # The last measured retarget is frozen. Only the independent
                    # 1D replay below supplies the task and acceptance rows.
                    break
                if projection is not None:
                    projection = BimanualFeasibleReference(
                        ik, ik_state, feasible, qpos0
                    )

            # Determine active walking vs standing manipulation mode.
            in_approach = has_approach and f <= arrival_frame
            in_carry_walk = has_carry_walk and carry_start <= f <= carry_arr
            walking = in_approach or in_carry_walk
            if open_loop:
                # Pure 1D sliding window: never clamp lookahead mid-episode.
                end = n_frames - 1
            elif in_approach:
                end = arrival_frame
            elif in_carry_walk and f < carry_arr - 8:
                # Only clamp lookahead during stepping; release the clamp on final deceleration
                # so the controller flows seamlessly straight into lowering the basket!
                end = carry_arr
            else:
                end = n_frames - 1
            indices = np.minimum(f + np.arange(FUTURE + 1), end)

            if open_loop:
                # RoboHome-style pure open-loop reference: no hidden per-tick lookahead feedback.
                window = feasible[indices].copy()
                joint_window = ik_state[indices].copy()
            else:
                base_error = feasible[f, 0, :3] - row["actual"][0, :3]
                if in_carry_walk:
                    nav_vel = np.clip(2.8 * base_error[:2], -0.28, 0.28)
                else:
                    nav_vel = np.clip(2.0 * base_error[:2], -0.22, 0.22)
                w_offsets = [np.zeros(3), np.zeros(3)]

                if not walking:
                    # Stage 1a (ground basket grasp/lift) & Stage 1c (table basket place)
                    in_s1_manip = (manip_start <= f < carry_start) or (
                        carry_arr < f <= b_rel + 10
                    )
                    if in_s1_manip:
                        err = iter_target[f, b_body, :3] - row["actual"][b_body, :3]
                        wrist_fb[b_hand] = 0.82 * wrist_fb[b_hand] + 0.18 * err
                        if f < carry_start:
                            ramp = float(
                                np.clip((f - manip_start) / 25.0, 0.0, 1.0)
                                * np.clip((carry_start - f) / 15.0, 0.0, 1.0)
                            )
                            w_offsets[b_hand] = np.clip(
                                ramp * (wrist_fb[b_hand] + 0.4 * base_error),
                                -0.14,
                                0.14,
                            )
                        else:
                            # Gentle wrist tracking during Stage 1c lowering so it never fights CoM balance.
                            ramp = float(
                                np.clip((f - carry_arr) / 35.0, 0.0, 1.0)
                                * np.clip((b_rel + 15 - f) / 20.0, 0.0, 1.0)
                            )
                            w_offsets[b_hand] = np.clip(
                                0.55 * ramp * (wrist_fb[b_hand] + 0.25 * base_error),
                                -0.10,
                                0.10,
                            )
                    else:
                        wrist_fb[b_hand] *= 0.8

                    # Stage 2: apple grasp & drop into basket
                    if basket_settle_frame <= f <= a_rel + 15:
                        err = iter_target[f, a_body, :3] - row["actual"][a_body, :3]
                        wrist_fb[a_hand] = 0.82 * wrist_fb[a_hand] + 0.18 * err
                        ramp = float(
                            np.clip((f - basket_settle_frame) / 25.0, 0.0, 1.0)
                            * np.clip((a_rel + 20 - f) / 20.0, 0.0, 1.0)
                        )
                        w_offsets[a_hand] = np.clip(
                            ramp * (wrist_fb[a_hand] + 0.4 * base_error), -0.14, 0.14
                        )
                    else:
                        wrist_fb[a_hand] *= 0.8
                else:
                    wrist_fb[0] *= 0.8
                    wrist_fb[1] *= 0.8

                if record_online:
                    nav_log.append(nav_vel.copy())
                    teacher_index_log.append(indices.copy())
                window, joint_window = projection.window(
                    indices,
                    w_offsets,
                    nav_vel,
                    previous_joints=witnesses[-1][0, 7:] if witnesses else None,
                )
            windows.append(window)
            witnesses.append(joint_window)
            action = controller.act(window)
            actions.append(action.copy())
            scene.step(action, hand[f])
            f += 1

        checkpoints = None
        if open_loop:
            # Acceptance rows come from the pure 1D sliding-window replay (VLA deployment path).
            if f:
                feasible[:f] = np.asarray(windows)[:, 0]
                ik_state[:f] = np.asarray(witnesses)[:, 0]
            cmd_seq, q_seq = feasible, ik_state
            windows = sliding_windows(cmd_seq, FUTURE)
            witnesses = q_seq
            if table_fault:
                # Frozen replay is still required for the next station or
                # wrist update. No padded failed suffix can enter selection.
                windows = windows[:carry_arr]
            if not table_fault and apple_stage_rollback and not rollback_attempts and not recover_basket:
                from .apple_recovery import apple_checkpoints

                checkpoints = apple_checkpoints(a_grasp, a_rel, basket_settle_frame, FUTURE)
            rows, actions, candidate_forces, _ = _search_packets(
                scene,
                controller,
                initial_state,
                windows,
                hand[:len(windows)],
                cache=search_cache,
                stage="main",
                apple_fork=_apple_approach_start(basket_settle_frame, a_grasp) - FUTURE,
                snapshot_frame=carry_arr if corrective_dock else None,
                checkpoints=checkpoints,
            )
            candidate_peak = float(candidate_forces.max(initial=0.0))
            candidate_fk = _fk_certificate_1d(scene, cmd_seq, q_seq) if not table_fault else {"passed": False}
        else:
            rows.append(_observe(scene))
        arr_info = arrival(rows[arrival_frame]["actual"][0], goal0, stand)
        if local_recovery and has_approach and arrival_frame > 0:
            if recover_basket and basket_recovery is not None:
                basket_recovery["replayed_arrival"] = arr_info
            elif basket_seed is None and not arr_info["passed"] and (
                np.min(rows[arrival_frame]["foot_ground_N"]) >= 20.0
                and candidate_forces[:arrival_frame].max(initial=0) <= 1.0
            ):
                basket_seed = attempt, stations_xy.copy(), wrist_delta.copy(), dock_gait
        carry_arr_info = arrival(rows[carry_arr]["actual"][0], carry_goal, dock_stand)
        audit = evaluate_task(
            rows, arr_info, carry_arr_info, manip_start, carry_start, carry_arr,
        )
        candidate_passed = audit["passed"] and not table_fault
        if open_loop:
            candidate_passed &= candidate_peak <= 1.0 and candidate_fk["passed"]
        touch_repair = None
        if center_apple_grasp and candidate_passed and audit["peak_robot_table_N"] > 1.0:
            evaluate_repair = partial(evaluate_apple_trial, release=a_rel, terminal=settled_delivery)
            repaired, touch_repair = repair_touch(
                cmd_seq, q_seq, hand, rows, evaluate_repair, a_grasp, a_rel, basket_settle_frame,
            )
            if repaired is not None:
                repaired_grasp = repaired, touch_repair
                cmd_seq, witnesses, fixed, docking_vla, _ = repaired
                windows = sliding_windows(cmd_seq, FUTURE)
                rows, actions = fixed[0][:len(hand) + 1], fixed[1][:len(hand)]
                audit = evaluate_repair(fixed[0])
                candidate_forces = fixed[2][:len(hand)]
                candidate_peak = float(fixed[2].max(initial=0))
                candidate_fk = _fk_certificate_1d(scene, cmd_seq, witnesses)
                candidate_passed = audit["passed"] and candidate_peak <= 1.0 and candidate_fk["passed"]
            elif touch_repair is not None:
                candidate_passed = False
        if recover_basket:
            candidate_passed &= audit["peak_robot_table_N"] <= 1.0
            if touch_repair is not None and touch_repair["selected"]:
                basket_recovery["vla_passed"] = True
            elif candidate_passed and vla_check:
                def evaluate_basket_recovery(observations):
                    return evaluate_task(
                        observations,
                        arrival(observations[arrival_frame]["actual"][0], goal0, stand),
                        arrival(observations[carry_arr]["actual"][0], carry_goal, dock_stand),
                        manip_start, carry_start, carry_arr,
                    )

                vla = _audit_vla_roundtrip(
                    scene, controller, initial_state, cmd_seq, hand, evaluate_basket_recovery
                )
                candidate_passed = vla["passed"] and all(
                    run["robot_table_peak_50hz_N"] <= 1.0 for run in vla["variants"].values()
                )
                basket_recovery["vla_passed"] = candidate_passed
                if candidate_passed:
                    docking_vla = vla
        b_err = rows[b_grasp]["actual"][b_body, :3] - iter_target[b_grasp, b_body, :3]
        a_err = None if table_fault else rows[a_grasp]["actual"][a_body, :3] - iter_target[a_grasp, a_body, :3]
        attempt_logs.append(
            {
                "attempt": attempt,
                "passed": bool(candidate_passed),
                "failed_checks": [k for k, ok in audit["checks"].items() if not ok],
                "basket_grasp_err_m": float(np.linalg.norm(b_err)),
                "apple_grasp_err_m": None if a_err is None else float(np.linalg.norm(a_err)),
                "apple_retarget_shift_xy_m": apple_shift_xy.tolist(),
                "basket_retarget_shift_xy_m": basket_shift_xy.tolist(),
            }
        )
        if open_loop:
            attempt_logs[-1].update(
                task_passed=audit["passed"],
                table_handoff_stop=table_fault,
                coordinated_place_retry=placement_retry,
                grasp_touch_repair=None if touch_repair is None else touch_repair["selected"],
                foot_peak_N=candidate_peak,
                fk_passed=candidate_fk["passed"],
            )
        if rigid:
            attempt_logs[-1].update(
                rigid_lead_xy_m=stations_xy.tolist(),
                approach_xy_error_m=arr_info["xy_error_m"],
                carry_xy_error_m=carry_arr_info["xy_error_m"],
            )
        elif open_loop:
            attempt_logs[-1].update(
                replanned_stations_xy_m=stations_xy.tolist(),
                dock_gait={
                    "loaded": _DOCK_GAITS[dock_gait][0],
                    "pace": _DOCK_GAITS[dock_gait][1],
                },
                wrist_correction_xyz_m=wrist_delta.tolist(),
                approach_xy_error_m=arr_info["xy_error_m"],
                carry_xy_error_m=carry_arr_info["xy_error_m"],
            )
        if checkpoints is not None and not candidate_passed and candidate_fk["passed"]:
            from .apple_recovery import AppleReference

            checks = audit["checks"]
            prefix_ok = all(checks[name] for name in (
                "arrived_at_stance", "arrived_at_table", "basket_lifted", "basket_on_table",
                "pregrasp_undisturbed", "standing", "finite",
            )) and checks.get("basket_apple_clearance", True)
            if prefix_ok and candidate_peak <= 1.0 and not (
                checks["apple_lifted"] and checks["apple_in_basket"] and checks["l9_hold_10_ticks"]
            ):
                ref = AppleReference(cmd_seq, q_seq, iter_target, stance, hand, a_rel)
                result = _try_apple_stage_rollback(
                    scene, controller, runtime.cpu_controller(onnx, scene) if use_cuda else None,
                    initial_state, ref, (rows, actions, candidate_forces, []), checkpoints,
                    evaluate_apple_trial, grasp=a_grasp, earliest=basket_settle_frame, side=a_hand,
                    ideal=iter_target - (working_target - target),
                    recorded_hold_ticks=recorded_hold_ticks, audit_only_ticks=audit_only_ticks,
                    settled_delivery=settled_delivery, attempts=rollback_attempts,
                    strict_table=basket_arrival_tol_m == 0.10,
                )
                if result is not None:
                    rollback_baseline = ref, rows, a_grasp
                    patched, replay, rollback_vla, rollback_cpu = result
                    rows, actions, candidate_forces, _ = replay
                    windows = sliding_windows(patched.command, FUTURE)
                    witnesses = patched.witness
                    iter_target, stance, hand, a_rel = patched.target, patched.stance, patched.hand, patched.release
                    audit = evaluate_apple_trial(rows, a_rel, terminal=False)
                    candidate_passed = True
                    attempt_logs[-1]["apple_stage_rollback_selected"] = True
        timing = (
            target,
            stance,
            hand,
            has_approach,
            has_carry_walk,
            arrival_frame,
            manip_start,
            carry_start,
            carry_arr,
            b_grasp,
            b_rel,
            a_grasp,
            a_rel,
            basket_settle_frame,
        )
        cand = (
            audit,
            arr_info,
            carry_arr_info,
            rows,
            actions,
            windows,
            witnesses,
            iter_target,
            apple_shift_xy,
            basket_shift_xy,
            nav_log,
            teacher_index_log,
            timing,
            stations_xy.copy(),
            wrist_delta.copy(),
            dock_gait,
        )
        score = (
            int(candidate_passed),
            sum(int(v) for v in audit["checks"].values()),
            audit["max_success_hold_ticks"],
        )
        checks = audit["checks"]
        if (
            corrective_dock
            and not table_fault
            and not recover_basket
            and has_carry_walk
            and (
                checks["arrived_at_stance"]
                and checks["basket_lifted"]
                and not checks["arrived_at_table"]
                and checks["standing"]
            )
        ):
            if rigid:
                # Reuse only a planted, contact-free prefix. Its prior
                # manipulation suffix will be solved and audited again.
                support = float(np.min(rows[carry_arr]["foot_ground_N"]))
                prefix_contact = max(row["robot_table_N"] for row in rows[: carry_arr + 1])
                docking_score = (
                    support >= 20.0 and prefix_contact <= 1.0,
                    score[1],
                    -carry_arr_info["xy_error_m"],
                    score[2],
                )
            else:
                # Prefer the best early starting point, before larger gait changes.
                docking_score = (True, attempt < 2, *score)
            if docking_score[0] and (dock_seed is None or docking_score > dock_seed_score):
                dock_seed, dock_seed_score = cand, docking_score
        if (
            local_recovery and has_carry_walk and not table_fault
            and checks["arrived_at_stance"] and checks["basket_lifted"]
            and np.min(rows[carry_arr]["foot_ground_N"]) >= 20.0
            and max(row["robot_table_N"] for row in rows[: carry_arr + 1]) <= 1.0
            and candidate_forces[:carry_arr].max(initial=0) <= 1.0
        ):
            recovery_seeds.append((carry_arr_info["xy_error_m"], attempt, cand))
        if not table_fault and (not recover_basket or candidate_passed or best_result is None) and (
            best_result is None or score > best_score
        ):
            best_result = cand
            best_score = score
        if recover_basket and candidate_passed:
            basket_selected = True
        if dock_first and early_seed is None and dock_seed is cand:
            early_seed = cand
            early_result = run_measured_docking(early_seed, run_vla=vla_check)
            early_dock = {
                "attempt": attempt,
                "source_table_arrival": carry_arr_info,
                "physical_passed": early_result is not None,
                "vla_replay": early_result[2] if early_result is not None else None,
                "selected": False,
            }
            if early_result is not None:
                new_result, diagnostics, vla = early_result
                if vla is None or (
                    vla["passed"]
                    and all(run["robot_table_peak_50hz_N"] <= 1.0 for run in vla["variants"].values())
                ):
                    early_dock["selected"] = True
                    best_result, corrective_diagnostics, docking_vla = (
                        new_result, diagnostics, vla
                    )
                    break
        if candidate_passed or attempt == rounds:
            if candidate_passed or not local_recovery:
                break
            continue
        if recover_basket:
            break
        if rigid:
            previous_approach_update = np.zeros(2)
            if has_approach:
                error = rows[arrival_frame]["actual"][0, :2] - goal0[:2]
                if not arr_info["passed"] or np.linalg.norm(error) > 0.045:
                    lead = _bounded_vector(stations_xy[0] - 2.1 * error, 0.70)
                    previous_approach_update = lead - stations_xy[0]
                    stations_xy[0] = lead
            if has_carry_walk:
                error = rows[carry_arr]["actual"][0, :2] - carry_goal[:2]
                error = error + 0.45 * previous_approach_update
                if not carry_arr_info["passed"] or np.linalg.norm(error) > 0.055:
                    stations_xy[1] = _bounded_vector(stations_xy[1] - 2.1 * error, 0.75)
            if arr_info["passed"] and not (
                checks["basket_lifted"] and checks["basket_on_table"]
            ):
                _apply_wrist_compensation(
                    working_target,
                    b_body,
                    b_err,
                    b_grasp,
                    manip_start + 15,
                    carry_start,
                )
                cached_base_ik = None
            if carry_arr_info["passed"] and not (
                checks["apple_lifted"] and checks["apple_in_basket"]
            ):
                _apply_wrist_compensation(
                    working_target,
                    a_body,
                    a_err,
                    a_grasp,
                    basket_settle_frame + 5,
                    a_rel,
                )
                cached_base_ik = None
            continue
        if open_loop:
            # A valid pickup and a valid dock need not both move to resolve
            # a placement conflict. First try the coordinated table-frame
            # reach on unshifted templates. Preserve the stance for one more
            # grasp refinement, then return to ordinary station search.
            placed = (
                not table_fault and arr_info["passed"] and carry_arr_info["passed"]
                and checks["basket_on_table"] and checks["basket_lifted"]
            )
            if (
                local_recovery and attempt == 0 and placed
                and not checks.get("basket_apple_clearance", True)
                and basket_place_y_shift_m is None and not resolved_basket_y_shift
            ):
                settled = rows[basket_settle_frame]
                away = (settled["basket"][:3] - settled["apple"][:3]) @ table_rot[:, 1]
                resolved_basket_y_shift = float(np.copysign(0.085, away))
                table_manip_poses = _shift_stage1c_basket_place(
                    table_manip_poses, table_rot, b_body, b_rel_in_table,
                    a_grasp_in_table, resolved_basket_y_shift,
                )
                placement_retry = True
                last_geometry = None
                continue
            keep_stance = placement_retry and attempt == 1 and placed
            if has_approach and not keep_stance:
                error = rows[arrival_frame]["actual"][0, :2] - goal0[:2]
                stations_xy[0] = _update_station(
                    stations_xy[0], error, tolerance=0.045, limit=0.33
                )
            if has_carry_walk and not keep_stance:
                error = rows[carry_arr]["actual"][0, :2] - carry_goal[:2]
                stations_xy[1] = _update_station(
                    stations_xy[1], error, tolerance=0.055, limit=0.34
                )
                # Limit forward overshoot in the table frame. Lateral correction
                # can still move the station along the table frontage.
                forward = table_rot[:2, 0]
                excess = stations_xy[1] @ forward - dock_forward_limit
                stations_xy[1] -= max(0.0, excess) * forward

            checks = audit["checks"]
            actual = np.stack([row["actual"] for row in rows[:-1]])
            # Recover the retargeted task with the previous baked offset removed.
            ideal = iter_target - (working_target - target)
            events = (
                (b_body, b_grasp),
                (b_body, b_rel),
                (a_body, a_grasp),
                (a_body, a_rel),
            )
            ready_for_apple = not table_fault and carry_arr_info["passed"] and checks["basket_on_table"]
            needs_grasp = not checks["apple_lifted"]
            needs_release = checks["apple_lifted"] and not checks["apple_in_basket"]
            if apple_stage_rollback and ready_for_apple and (needs_grasp or needs_release):
                from .apple_recovery import apple_stage_fault

                fault = apple_stage_fault(rows, a_grasp, a_rel, a_hand)
                needs_grasp = fault is not None and fault.stage in ("grasp", "carry")
                needs_release = fault is not None and fault.stage == "release"
            clearance_failed = (
                not table_fault and carry_arr_info["passed"]
                and checks["basket_on_table"]
                and not checks.get("basket_apple_clearance", True)
            )
            refine = (
                arr_info["passed"]
                and checks["pregrasp_undisturbed"]
                and not checks["basket_lifted"],
                not table_fault and carry_arr_info["passed"]
                and checks["basket_lifted"]
                and not checks["basket_on_table"],
                ready_for_apple and needs_grasp,
                ready_for_apple and needs_release,
            )
            for idx, (body, event) in enumerate(events):
                if refine[idx]:
                    residual = _wrist_residual(actual, ideal, body, event)
                    correction = _bounded_vector(0.55 * residual, 0.035)
                    wrist_delta[idx] = _bounded_vector(
                        wrist_delta[idx] + correction, 0.085
                    )
            if clearance_failed and not refine[1]:
                # Nudge basket release leftward (+table Y) to open clearance from apple.
                nudge = np.array([table_rot[0, 1], table_rot[1, 1], 0.0]) * 0.035
                wrist_delta[1] = _bounded_vector(wrist_delta[1] + nudge, 0.085)
            trials_on_gait += 1
            stalled = geometry == (
                stations_xy.tobytes(),
                wrist_delta.tobytes(),
                dock_gait,
            )
            carry_blocked = has_carry_walk and (
                not carry_arr_info["passed"]
                or (checks["basket_lifted"] and not checks["basket_on_table"])
            )
            if stalled or (
                carry_blocked and trials_on_gait >= (2 if dock_gait == 0 else 1)
            ):
                if has_carry_walk and dock_gait + 1 < len(_DOCK_GAITS):
                    dock_gait += 1
                    trials_on_gait = 0
                elif stalled:
                    if not local_recovery:
                        break
                    legacy_exhausted = True
            continue
        if (
            not audit["checks"]["basket_lifted"]
            or not audit["checks"]["basket_on_table"]
        ):
            _apply_wrist_compensation(
                working_target, b_body, b_err, b_grasp, manip_start + 15, carry_start
            )
            cached_base_ik = None
        if (
            not audit["checks"]["apple_lifted"]
            or not audit["checks"]["apple_in_basket"]
        ):
            _apply_wrist_compensation(
                working_target, a_body, a_err, a_grasp, basket_settle_frame + 5, a_rel
            )
            cached_base_ik = None

    if best_result is None:
        # No complete trajectory exists. In particular, do not publish an
        # artificially padded reference or a successful horizon for a prefix.
        from .placement import APPLE_GRASP_CENTERING_METHOD

        report = {
            "task": TASK, "mode": mode, "accepted": False, "attempts": attempt_logs,
            "settled_delivery": settled_delivery, "short_delivery_audit": short_delivery_audit,
            "delivery_hold_ticks": recorded_hold_ticks, "delivery_audit_only_ticks": audit_only_ticks,
            "center_apple_grasp": center_apple_grasp, "robust_apple_grasp": robust_apple_grasp,
            "apple_grasp_centering": {"method": APPLE_GRASP_CENTERING_METHOD, "selected": False},
            "apple_stage_rollback": {"enabled": apple_stage_rollback, "attempts": []},
            "terminal_stance": {"enabled": settled_delivery and terminal_stance_check, "evaluated": False},
            "arrival": arr_info, "carry_arrival": carry_arr_info,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "replay": {"passed": False, "checks": {"complete_handoff": False}},
            "vla_replay": {"evaluated": False, "passed": False, "variants": {}},
            "search_backend": "torch_cuda_fp32" if use_cuda else "onnx_cpu",
        }
        (out / "report.json").write_text(json.dumps(report, indent=2))
        return report

    if (
        not legacy_dock_tried and dock_seed is not None
        and not best_score[0] and corrective_diagnostics is None
    ):
        replacement = early_result if dock_seed is early_seed else confirm_legacy_docking(dock_seed)
        if replacement is not None:
            best_result, corrective_diagnostics, docking_vla = replacement

    if recovery_seeds and not best_score[0] and corrective_diagnostics is None:
        # Keep the clean nominal prefix as well as the nearest landed stances.
        first, *remaining_seeds = recovery_seeds
        if basket_recovery is not None and "frames_added" in basket_recovery:
            # The basket repair found a new carry prefix without moving either station.
            if recovery_seeds[-1][1] == basket_recovery["attempt"]:
                first = recovery_seeds[-1]
                remaining_seeds = recovery_seeds[:-1]
        shortlist = [first, *sorted(remaining_seeds)[:3]]
        for gain, max_shift, clearance in (
            (1.0, 0.16, 0.095),
            (1.25, 0.20, 0.075),
            (1.4, 0.22, 0.065),
        ):
            for _, source_attempt, source_candidate in shortlist:
                if source_candidate is dock_seed and gain == 1.0:
                    continue
                replacement = run_measured_docking(
                    source_candidate, run_vla=vla_check, source_attempt=source_attempt,
                    gain=gain, max_shift=max_shift, clearance=clearance,
                )
                if replacement is None:
                    continue
                new_result, diagnostics, vla = replacement
                if vla is not None and not (
                    vla["passed"]
                    and all(run["robot_table_peak_50hz_N"] <= 1.0 for run in vla["variants"].values())
                ):
                    corrective_audits[-1]["vla_passed"] = False
                    continue
                best_result, corrective_diagnostics, docking_vla = new_result, diagnostics, vla
                basket_selected = basket_recovery is not None and source_attempt == basket_recovery["attempt"]
                break
            if corrective_diagnostics is not None:
                break

        # If the shorter correction could not certify, try again from the
        # original accepted prefix geometry with a fresh operation after landing.
        if mode == "plan_a" and corrective_diagnostics is None:
            for _, source_attempt, source_candidate in shortlist[:2]:
                replacement = run_measured_docking(
                    source_candidate, run_vla=vla_check, source_attempt=source_attempt,
                    gain=1.25, max_shift=0.20, clearance=0.075, fresh_operation=True,
                )
                if replacement is None:
                    continue
                new_result, diagnostics, vla = replacement
                if vla is not None and not (
                    vla["passed"]
                    and all(run["robot_table_peak_50hz_N"] <= 1.0 for run in vla["variants"].values())
                ):
                    corrective_audits[-1]["vla_passed"] = False
                    continue
                best_result, corrective_diagnostics, docking_vla = new_result, diagnostics, vla
                basket_selected = basket_recovery is not None and source_attempt == basket_recovery["attempt"]
                break

    if corrective_diagnostics is None and legacy_raw_fallback is not None and not best_score[0]:
        best_result, corrective_diagnostics, docking_vla = legacy_raw_fallback

    (
        audit,
        arr_info,
        carry_arr_info,
        rows,
        actions,
        windows,
        witnesses,
        final_target,
        apple_shift_xy,
        basket_shift_xy,
        final_nav_log,
        teacher_index_log,
        timing,
        selected_stations,
        selected_wrists,
        selected_dock_gait,
    ) = best_result
    (
        target,
        stance,
        hand,
        has_approach,
        has_carry_walk,
        arrival_frame,
        manip_start,
        carry_start,
        carry_arr,
        b_grasp,
        b_rel,
        a_grasp,
        a_rel,
        basket_settle_frame,
    ) = timing

    def evaluate_roundtrip(observations, *, apple_release=None):
        return evaluate_task(
            observations,
            arrival(observations[arrival_frame]["actual"][0], goal0, stand),
            arrival(observations[carry_arr]["actual"][0], carry_goal, dock_stand),
            manip_start, carry_start, carry_arr, apple_release=apple_release,
        )

    lift_clearance_selected = False
    if mode == "plan_a" and local_recovery and audit["passed"] and a_grasp + 32 <= len(hand):
        table_contact = np.array([row["robot_table_N"] > 1.0 for row in rows])
        if table_contact[a_grasp + 1 : a_grasp + 32].any() and not (
            table_contact[: a_grasp + 1].any() or table_contact[a_grasp + 32 :].any()
        ):
            cmd_lift, witness_lift = _raise_apple_lift(
                ik, qpos0, windows[:, 0], witnesses, a_grasp, a_hand,
            )
            lift_windows = sliding_windows(cmd_lift, FUTURE)
            lift_rows, lift_actions, lift_forces, _ = _replay_packets(
                scene, controller, initial_state, lift_windows, hand,
            )
            lift_task = evaluate_roundtrip(lift_rows)
            lift_clean = (
                lift_task["passed"] and lift_task["peak_robot_table_N"] <= 1.0
                and lift_forces.max(initial=0) <= 1.0
                and _fk_certificate_1d(scene, cmd_lift, witness_lift)["passed"]
            )
            lift_vla = None
            if lift_clean and vla_check:
                lift_vla = _audit_vla_roundtrip(
                    scene, controller, initial_state, cmd_lift, hand, evaluate_roundtrip,
                )
                lift_clean = lift_vla["passed"] and all(
                    run["robot_table_peak_50hz_N"] <= 1.0 for run in lift_vla["variants"].values()
                )
            if lift_clean:
                windows, witnesses = lift_windows, witness_lift
                rows, actions = lift_rows, lift_actions
                docking_vla = lift_vla
                rollback_vla = rollback_cpu = None
                lift_clearance_selected = True

    # Final independent replay from the initial snapshot.
    selected_ticks = len(hand)
    recorded_ticks = selected_ticks + recorded_hold_ticks
    release_for_admission = a_rel if settled_delivery else None
    evaluate_admission = partial(evaluate_roundtrip, apple_release=release_for_admission)
    strict_table = (
        corrective_diagnostics is not None or basket_selected or lift_clearance_selected
        or basket_arrival_tol_m == 0.10
        or (center_apple_grasp and _local_grasp_touch(rows, basket_settle_frame, a_grasp))
    )
    centering = None
    centered_replay = centered_vla = centered_cpu = None
    terminal_checkpoints = None
    if open_loop:
        # Rebuild windows from the selected static sequence, including the endpoint padding.
        command = np.asarray(windows)[:, 0]
        if repaired_grasp is not None and np.array_equal(command, repaired_grasp[0][0]):
            centered, centering = repaired_grasp
            command, witnesses, centered_replay, centered_vla, centered_cpu = centered
            strict_table = True
        elif center_apple_grasp:
            centered, centering = _try_centered_apple_grasp(
                scene, controller, runtime.cpu_controller(onnx, scene) if use_cuda else None,
                initial_state, command, witnesses, hand, rows, evaluate_admission,
                grasp=a_grasp, release=a_rel, earliest=basket_settle_frame, side=a_hand,
                recorded_hold_ticks=recorded_hold_ticks, audit_only_ticks=audit_only_ticks,
                strict_table=strict_table, robust_apple_grasp=robust_apple_grasp,
                search_cache=search_cache,
                arrival_checks=(
                    ("arrived_at_stance", arrival_frame, arr_info["passed"]),
                    ("arrived_at_table", carry_arr, carry_arr_info["passed"]),
                ) if mode == "plan_a" else (),
            )
            if centered is not None:
                command, witnesses, centered_replay, centered_vla, centered_cpu = centered
                rows = centered_replay[0][:selected_ticks + 1]
                actions = centered_replay[1][:selected_ticks]
        if settled_delivery:
            # Keep planning and candidate selection independent of the admission tail.
            hold_ticks = recorded_hold_ticks + audit_only_ticks
            command = _with_delivery_hold(command, hold_ticks)
            hand = _with_delivery_hold(hand, hold_ticks)
            witnesses = _with_delivery_hold(witnesses, hold_ticks)
            if foot_audit:
                final_target = _with_delivery_hold(final_target)
                stance = _with_delivery_hold(stance)
            docking_vla = None
            if apple_stage_rollback and rollback_baseline is None and len(rollback_attempts) < 4:
                from .apple_recovery import apple_checkpoints

                terminal_checkpoints = apple_checkpoints(a_grasp, a_rel, basket_settle_frame, FUTURE)
        windows = sliding_windows(command, FUTURE)
    replay_rows, replay_actions, foot_forces, sole_measurements = _replay_packets(
        scene, controller, initial_state, windows, hand, foot_audit=foot_audit,
        checkpoints=terminal_checkpoints,
    )
    if terminal_checkpoints is not None:
        from .apple_recovery import AppleReference, apple_stage_fault

        terminal_audit = evaluate_admission(replay_rows)
        baseline_rows = replay_rows[:selected_ticks + 1]
        fault = None
        if _apple_delivery_only_failed(terminal_audit) and foot_forces.max(initial=0.0) <= 1.0:
            fault = apple_stage_fault(baseline_rows, a_grasp, a_rel, a_hand)
        if fault is not None and fault.stage == "release":
            ref = AppleReference(
                command[:selected_ticks], witnesses[:selected_ticks], final_target[:selected_ticks],
                stance[:selected_ticks], hand[:selected_ticks], a_rel,
            )
            result = _try_apple_stage_rollback(
                scene, controller, runtime.cpu_controller(onnx, scene) if use_cuda else None,
                initial_state, ref, (baseline_rows, replay_actions[:selected_ticks], foot_forces[:selected_ticks], []),
                terminal_checkpoints, evaluate_apple_trial, grasp=a_grasp, earliest=basket_settle_frame,
                side=a_hand, ideal=ref.target, recorded_hold_ticks=recorded_hold_ticks,
                audit_only_ticks=audit_only_ticks, settled_delivery=True, attempts=rollback_attempts,
                failure=fault, strict_table=strict_table,
            )
            if result is not None:
                rollback_baseline = ref, baseline_rows, a_grasp
                patched, (rows, actions, _, _), rollback_vla, rollback_cpu = result
                a_rel = patched.release
                release_for_admission = a_rel
                evaluate_admission = partial(evaluate_roundtrip, apple_release=a_rel)
                selected_ticks = len(patched.command)
                recorded_ticks = selected_ticks + recorded_hold_ticks
                command = _with_delivery_hold(patched.command, hold_ticks)
                witnesses = _with_delivery_hold(patched.witness, hold_ticks)
                hand = _with_delivery_hold(patched.hand, hold_ticks)
                if foot_audit:
                    final_target = _with_delivery_hold(patched.target)
                    stance = _with_delivery_hold(patched.stance)
                windows = sliding_windows(command, FUTURE)
                centered_replay = centered_vla = centered_cpu = None
                replay_rows, replay_actions, foot_forces, sole_measurements = _replay_packets(
                    scene, controller, initial_state, windows, hand, foot_audit=foot_audit,
                )
    compared_rows = replay_rows[:selected_ticks + 1] if settled_delivery else replay_rows
    compared_actions = replay_actions[:selected_ticks] if settled_delivery else replay_actions
    max_action_err = float(np.max(abs(np.asarray(compared_actions) - actions)))
    max_pose_diff = float(
        np.max(
            [
                np.max(abs(a["actual"] - b["actual"]))
                for a, b in zip(rows, compared_rows, strict=True)
            ]
        )
    )
    deterministic = bool(max_action_err == 0.0 and max_pose_diff == 0.0)
    if settled_delivery and deterministic:
        # The appended interval also needs an independent repeat for determinism.
        repeat = centered_replay if centered_replay is not None else _replay_packets(
            scene, controller, initial_state, windows, hand,
        )
        deterministic = _same_replay((replay_rows, replay_actions, foot_forces), repeat[:3])
    replay_arr = arrival(replay_rows[arrival_frame]["actual"][0], goal0, stand)
    replay_carry_arr = arrival(
        replay_rows[carry_arr]["actual"][0], carry_goal, dock_stand
    )
    replay_audit = evaluate_task(
        replay_rows, replay_arr, replay_carry_arr, manip_start, carry_start, carry_arr,
        apple_release=release_for_admission,
    )
    selected_vla = centered_vla or rollback_vla or docking_vla
    selected_cpu = centered_cpu or rollback_cpu
    stance_gate = {
        "enabled": bool(mode == "plan_a" and settled_delivery and terminal_stance_check),
        "max_ankle_travel_m": MAX_ANKLE_TRAVEL_M,
        "min_foot_load_N": MIN_FOOT_LOAD_N,
        "evaluated": False, "triggered": False, "selected": False, "attempts": [],
    }
    if (stance_gate["enabled"] and deterministic and replay_audit["passed"]
            and foot_forces.max(initial=0.0) <= 1.0):
        # Reuse the admission replays, including any already-certified grasp.
        # Candidate selection upstream must not silently discard a repairable tail.
        if vla_check and selected_vla is None:
            selected_vla = _audit_vla_roundtrip(
                scene, controller, initial_state, command[:recorded_ticks], hand[:recorded_ticks],
                evaluate_admission, audit_only_ticks=audit_only_ticks,
            )
        cpu_controller = runtime.cpu_controller(onnx, scene) if use_cuda else None
        if use_cuda and selected_cpu is None:
            selected_cpu = _certify_cpu_reference(
                scene, cpu_controller, initial_state, windows, hand, evaluate_admission,
                strict_table, audit_only_ticks=audit_only_ticks,
            )
        check = _stance_audit(replay_rows, selected_vla, selected_cpu, audit_only_ticks)
        stance_gate.update(evaluated=True, triggered=not check["passed"], final=check)
        if not check["passed"]:
            stance_gate["before"] = check
            observed = selected_cpu[0] if selected_cpu is not None else replay_rows
            replacement = _recover_terminal_stance(
                scene, controller, cpu_controller, initial_state, command, witnesses,
                hand, evaluate_admission, release=a_rel, side=a_hand, recorded_ticks=recorded_ticks,
                measured_feet=observed[a_rel]["actual"][4:], vla_check=vla_check,
                foot_audit=foot_audit, attempts=stance_gate["attempts"],
            )
            if replacement is not None:
                if save_rejected_reference:
                    # Diagnostic only. Never publish the unstable sequence as training data.
                    name = "terminal_stance_baseline_1d.npz"
                    _write_reference(
                        out / name, command[:recorded_ticks], witnesses[:recorded_ticks],
                        hand[:recorded_ticks], observed[:recorded_ticks + 1],
                        {"vla_chunk_replay_passed": False},
                    )
                    stance_gate["baseline"] = name
                (command, witnesses, windows, replay, replay_audit, selected_vla,
                 selected_cpu, check) = replacement
                replay_rows, replay_actions, foot_forces, sole_measurements = replay
                stance_gate.update(selected=True, final=check)
                if foot_audit:
                    final_target[a_rel + 1:] = command[a_rel + 1:recorded_ticks]
                    stance[a_rel + 1:] = True
        replay_audit["checks"]["terminal_stance"] = check["passed"]
        replay_audit["passed"] &= check["passed"]
    if open_loop:
        cmd_1d = np.asarray(windows)[:, 0]
        q_1d = witnesses
        fk_cert = _fk_certificate_1d(scene, cmd_1d, q_1d)
        sliding = {
            "mode": mode,
            "pure_1d_open_loop": True,
            "fk_certificate_1d": fk_cert,
            "gate_passed": bool(
                replay_audit["passed"]
                and deterministic
                and fk_cert["passed"]
                and float(foot_forces.max(initial=0.0)) <= 1.0
            ),
        }
        if rigid:
            source_gauge = selected_stations.sum(axis=0).tolist()
            terminal_gauge = source_gauge
            if corrective_diagnostics is not None:
                terminal_gauge = corrective_diagnostics["command_seam_translation_xy_m"]
            sliding["rigid_lead"] = {
                "approach_world_xy_m": selected_stations[0].tolist(),
                "carry_world_xy_m": selected_stations[1].tolist(),
                "terminal_world_xy_gauge_m": terminal_gauge,
            }
            if corrective_diagnostics is not None:
                sliding["rigid_lead"].update(
                    source_terminal_world_xy_gauge_m=source_gauge,
                    replaced_from_frame=corrective_diagnostics["start_frame"],
                )
        else:
            sliding.update(
                replanned_stations_xy_m=selected_stations.tolist(),
                baked_wrist_correction_xyz_m=selected_wrists.tolist(),
                dock_gait={
                    "loaded": _DOCK_GAITS[selected_dock_gait][0],
                    "pace": _DOCK_GAITS[selected_dock_gait][1],
                },
            )
        if lift_clearance_selected:
            sliding["apple_lift_wrist_clearance_m"] = 0.005
        if corrective_dock:
            if search_cache is not None:
                sliding["reused_search_ticks"] = dict(search_cache.reused)
            sliding["measured_docking"] = {
                "used": corrective_diagnostics is not None,
                "selected": corrective_diagnostics,
                "candidates": corrective_audits,
            }
            if dock_first:
                sliding["measured_docking"]["early_trial"] = early_dock
            if local_recovery:
                sliding["measured_docking"]["local_recovery"] = {
                    "eligible_source_attempts": [attempt for _, attempt, _ in recovery_seeds],
                    "selected": basket_selected or (
                        corrective_diagnostics is not None and "source_attempt" in corrective_diagnostics
                    ),
                    "basket_step": basket_recovery,
                }
                if basket_recovery is not None:
                    basket_recovery["selected"] = basket_selected
    else:
        fk_cert = _fk_certificate(scene, windows, witnesses)
        sliding = None
    actual_arr = np.stack([r["actual"] for r in replay_rows])
    ground_arr = np.stack([r["foot_ground_N"] for r in replay_rows])
    spans = {}
    if has_approach:
        spans["approach"] = (0, arrival_frame)
    spans["stage1_lift"] = (manip_start, carry_start)
    if has_carry_walk:
        spans["stage1_carry_walk"] = (carry_start, carry_arr)
    spans["stage1_place"] = (carry_arr, b_rel + 25)
    spans["stage2_apple"] = (b_rel + 25, len(replay_actions))

    fa_report = {
        name: foot_alignment(
            actual_arr, ground_arr, foot_forces, a, min(b, len(replay_actions))
        )
        for name, (a, b) in spans.items()
        if b > a
    }
    if foot_audit:
        write_foot_frames(
            out / "foot_frames.csv.gz",
            final_target,
            stance,
            windows[:recorded_ticks],
            replay_rows[:recorded_ticks + 1],
            foot_forces[:recorded_ticks],
            sole_measurements[:recorded_ticks],
            spans,
            len(final_target),
        )

    if video:
        _render_video(scene, replay_actions[:recorded_ticks], hand[:recorded_ticks], initial_state, out / "replay.mp4")

    accepted = bool(
        replay_audit["passed"]
        and deterministic
        and fk_cert["passed"]
        and float(foot_forces.max(initial=0.0)) <= 1.0
    )
    if sliding is not None:
        accepted = bool(accepted and sliding["gate_passed"])
        if strict_table and replay_audit["peak_robot_table_N"] > 1.0:
            accepted = sliding["gate_passed"] = False
            replay_audit["checks"]["table_contact"] = False
            replay_audit["passed"] = False
    report = {
        "task": TASK,
        "mode": mode,
        "settled_delivery": settled_delivery,
        "short_delivery_audit": short_delivery_audit,
        "terminal_stance": stance_gate,
        "delivery_hold_ticks": recorded_hold_ticks,
        "delivery_audit_only_ticks": audit_only_ticks,
        "center_apple_grasp": center_apple_grasp,
        "robust_apple_grasp": robust_apple_grasp,
        "apple_grasp_centering": centering,
        "apple_stage_rollback": {
            "enabled": apple_stage_rollback,
            "attempts": rollback_attempts,
        },
        "sliding_window": sliding,
        "episode_index": skill["provenance"]["episode_index"],
        "instruction": skill["provenance"]["instruction"],
        "accepted": accepted,
        "deterministic": deterministic,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "randomization": {
            "seed": seed,
            "randomize_scene": bool(randomize_scene),
            "start_offset_xy_m": list(map(float, start_offset_xy)),
            "start_yaw_deg": float(start_yaw_deg),
            "table_offset_xy_m": list(map(float, table_offset_xy)),
            "table_yaw_deg": float(table_yaw_deg),
            "basket_offset_xy_m": list(map(float, basket_offset_xy)),
            "basket_yaw_deg": float(basket_yaw_deg),
            "apple_offset_xy_m": list(map(float, apple_offset_xy)),
        },
        "spawn": {
            "seed": seed,
            "start_offset_xy_m": list(map(float, start_offset_xy)),
            "start_yaw_deg": float(start_yaw_deg),
            "spawn_root_pose": spawn_root.tolist(),
            "has_approach": has_approach,
            "arrival_frame": arrival_frame,
            "manip_start_frame": manip_start,
            "carry_start_frame": carry_start,
            "carry_arrival_frame": carry_arr,
        },
        "arrival": replay_arr,
        "carry_arrival": replay_carry_arr,
        "stages": {
            "basket_hand": "left" if b_hand == 0 else "right",
            "apple_hand": "left" if a_hand == 0 else "right",
            "pre_basket_bridge_ticks": int(pre_basket_bridge_ticks),
            "stage1a_lead_trim_ticks": int(stage1a_lead_trim),
            "basket_place_y_shift_m": float(resolved_basket_y_shift),
            "min_basket_apple_clearance_m": float(min_basket_apple_clearance_m),
            "apple_grasp_z_offset_m": float(resolved_apple_z_offset),
            "basket_grasp_frame": b_grasp,
            "carry_start_frame": carry_start,
            "carry_arrival_frame": carry_arr,
            "basket_release_frame": b_rel,
            "apple_grasp_frame": a_grasp,
            "apple_release_frame": a_rel,
            "apple_retarget_shift_xy_m": apple_shift_xy.tolist(),
            "basket_retarget_shift_xy_m": basket_shift_xy.tolist(),
        },
        "attempts": attempt_logs,
        "replay": replay_audit,
        "replay_max_abs": {
            "pose": max_pose_diff,
            "action": max_action_err,
        },
        "interfoot_peak_200hz_N": float(foot_forces.max(initial=0.0)),
        "foot_alignment": fa_report,
        "reference_certificate": fk_cert,
    }
    if accepted and record_online:
        metadata = {
            "task": TASK,
            "episode_index": report["episode_index"],
            "onnx_sha256": _onnx_sha256(onnx),
            "randomization": report["randomization"],
            "anchors": {name: pose.tolist() for name, pose in anchors.items()},
            "table_size": table_size.tolist(),
            "initial_state": initial_state.tolist(),
            "goal": list(map(float, goal0)),
            "dock_goal": list(map(float, carry_goal)),
            "stand": stand,
            "dock_stand": dock_stand,
            "stages": {"basket_hand": b_hand, "apple_hand": a_hand},
            "timing": report["spawn"],
            "events": {
                "basket_grasp": b_grasp,
                "basket_release": b_rel,
                "basket_settle": basket_settle_frame,
                "apple_grasp": a_grasp,
                "apple_release": a_rel,
            },
        }
        save_online_reference(
            out / "online_reference.npz",
            np.asarray(windows)[:, 0],
            np.asarray(witnesses)[:, 0],
            np.asarray(final_nav_log),
            hand,
            metadata,
            teacher_windows=np.asarray(windows),
            teacher_indices=np.asarray(teacher_index_log),
        )
        report["online_archive"] = "online_reference.npz"
    vla_summary = None
    if vla_check:
        vla_summary = {"evaluated": False, "passed": False, "variants": {}}
        if accepted and selected_vla is not None:
            vla_summary = selected_vla
        elif accepted:
            vla_summary = _audit_vla_roundtrip(
                scene, controller, initial_state, cmd_1d[:recorded_ticks], hand[:recorded_ticks],
                evaluate_admission, audit_only_ticks=audit_only_ticks,
            )
        if strict_table:
            for variant in vla_summary["variants"].values():
                if variant["robot_table_peak_50hz_N"] > 1.0:
                    variant["passed"] = vla_summary["passed"] = False
                    variant["failed_checks"].append("table_contact")
        report["vla_replay"] = vla_summary
    archive_rows, archive_vla = replay_rows, vla_summary
    archive_passed = accepted and (vla_summary is None or vla_summary["passed"])
    if use_cuda:
        report["search_backend"] = "torch_cuda_fp32"
        report["cpu_certification"] = {"passed": False, "evaluated": False}
        if accepted:
            if selected_cpu is not None:
                archive_rows, certification = selected_cpu
            else:
                archive_rows, certification = _certify_cpu_reference(
                    scene, runtime.cpu_controller(onnx, scene), initial_state,
                    windows, hand, evaluate_admission, strict_table, audit_only_ticks=audit_only_ticks,
                )
            certification["evaluated"] = True
            gpu_xy = np.stack([row["actual"][0, :2] for row in replay_rows])
            cpu_xy = np.stack([row["actual"][0, :2] for row in archive_rows])
            certification["max_gpu_cpu_pelvis_gap_m"] = float(
                np.linalg.norm(gpu_xy - cpu_xy, axis=-1).max()
            )
            report["cpu_certification"] = certification
            archive_vla = certification["vla_replay"]
        archive_passed = bool(archive_passed and report["cpu_certification"]["passed"])
    if archive_passed and save_reference:
        _save_accepted_reference(
            out, cmd_1d[:recorded_ticks], q_1d[:recorded_ticks], hand[:recorded_ticks],
            archive_rows[:recorded_ticks + 1], vla_summary=archive_vla,
        )
        report["reference_1d"] = "reference_1d.npz"
    if save_rejected_reference and not archive_passed and deterministic and fk_cert["passed"]:
        path = out / "rejected_reference_1d.npz"
        _write_reference(path, cmd_1d, q_1d, hand, replay_rows, {
            "vla_chunk_replay_passed": False,
        })
        report["rejected_reference_1d"] = path.name
        report["rejected_reference_includes_audit_only_ticks"] = bool(audit_only_ticks)
    if save_rejected_reference and rollback_baseline is not None:
        baseline, baseline_rows, baseline_grasp = rollback_baseline
        name = "apple_stage_baseline_1d.npz"
        _write_reference(out / name, baseline.command, baseline.witness, baseline.hand, baseline_rows, {})
        report["apple_stage_rollback"]["baseline"] = {
            "reference": name, "grasp_frame": baseline_grasp, "release_frame": baseline.release,
        }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def _onnx_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_accepted_reference(out, cmd, witness, hand, rows, *, vla_summary=None):
    validation = {} if vla_summary is None else {
        "vla_action_contract": vla_summary["contract"],
        "vla_chunk_replay_passed": vla_summary["passed"],
    }
    _write_reference(out / "reference_1d.npz", cmd, witness, hand, rows, validation)


def _write_reference(path, cmd, witness, hand, rows, validation):
    np.savez_compressed(
        path,
        cmd_ref_kp_pose_w=cmd,
        cmd_hand=hand,
        fk_witness=witness,
        obs_meas_pelvis_pose_w=np.stack([row["actual"][0] for row in rows[:-1]]),
        control_hz=50,
        **validation,
    )


def _collect_with_basket_fallback(run, out):
    """Try a wider basket station only after the standard trajectory fails."""
    report = run(out)
    radius = report["arrival"]["xy_tolerance_m"]
    fallback_radius = 0.10
    borders = [
        attempt["attempt"]
        for attempt in report["attempts"]
        if "arrived_at_stance" in attempt["failed_checks"]
        and radius < attempt.get("approach_xy_error_m", 0.0) <= fallback_radius
    ]
    fallback = {
        "attempted": False,
        "selected": False,
        "default_radius_m": radius,
        "fallback_radius_m": fallback_radius,
        "border_attempts": borders,
    }
    if (
        not (report["vla_replay"]["passed"] and report.get("cpu_certification", {}).get("passed", True))
        and borders
    ):
        fallback["attempted"] = True
        with TemporaryDirectory(prefix=".basket_fallback_", dir=out) as directory:
            candidate_dir = Path(directory)
            candidate = run(candidate_dir, basket_arrival_tol_m=fallback_radius)
            replay = candidate["vla_replay"]
            fallback["raw_passed"] = candidate["accepted"]
            fallback["dual_passed"] = replay["passed"]
            fallback["failed_checks"] = [
                name for name, passed in candidate["replay"]["checks"].items() if not passed
            ]
            if (
                candidate["accepted"] and replay["passed"]
                and candidate.get("cpu_certification", {}).get("passed", True)
                and candidate["replay"]["peak_robot_table_N"] <= 1.0
                and all(run["robot_table_peak_50hz_N"] <= 1.0 for run in replay["variants"].values())
            ):
                primary_dir = out / "basket_08_attempt"
                primary_dir.mkdir()
                candidate_files = list(candidate_dir.iterdir())
                primary_names = {path.name for path in candidate_files}
                primary_names.update(
                    report[key] for key in ("reference_1d", "rejected_reference_1d") if key in report
                )
                for name in sorted(primary_names):
                    if (out / name).is_file():
                        (out / name).replace(primary_dir / name)
                for path in candidate_files:
                    path.replace(out / path.name)
                fallback["selected"] = True
                fallback["primary_report"] = "basket_08_attempt/report.json"
                report = candidate
            else:
                candidate_report = {
                    key: value for key, value in candidate.items()
                    if key not in ("reference_1d", "rejected_reference_1d")
                }
                (out / "basket_10_report.json").write_text(json.dumps(candidate_report, indent=2))
                fallback["candidate_report"] = "basket_10_report.json"
    report["basket_arrival_fallback"] = fallback
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def _same_replay(first, repeat):
    rows, actions, forces = first
    other_rows, other_actions, other_forces = repeat
    return (
        np.array_equal(actions, other_actions)
        and np.array_equal(forces, other_forces)
        and all(
            np.array_equal(left[key], right[key])
            for left, right in zip(rows, other_rows, strict=True)
            for key in ("actual", "apple", "basket")
        )
    )


def _wrist_replay_candidate(scene, audit, kind, cmd, witness, diagnostics):
    fk = _fk_certificate_1d(scene, cmd, witness)
    record, rows, actions, forces = audit(sliding_windows(cmd, FUTURE), fk)
    record.update(
        method=kind,
        fk_certificate=fk,
        diagnostics=diagnostics,
        final_10_apple_in_basket=sum(r["apple_in_basket"] for r in rows[-10:]),
    )
    return record, rows, actions, forces, cmd, witness


def _refine_archive_wrist(scene, archive, audit, baseline):
    from .distill import distill_wrist_reference, project_wrist_offsets
    from .placement import apple_release_offsets, wrist_phase_ids

    cmd, witness = baseline[-2:]
    info = archive.metadata
    variants = []
    events = info.get("events")
    if events is not None and archive.teacher_windows is not None:
        phases = wrist_phase_ids(
            len(cmd),
            info["timing"],
            events,
            info["stages"]["basket_hand"],
            info["stages"]["apple_hand"],
        )
        projected, joints, diagnostics = distill_wrist_reference(
            scene,
            cmd,
            witness,
            archive.teacher_windows,
            archive.teacher_indices,
            phases,
        )
        variants.append(
            _wrist_replay_candidate(
                scene, audit, "teacher_wrist_consensus", projected, joints, diagnostics
            )
        )
    if baseline[0]["passed"] or any(item[0]["passed"] for item in variants):
        return variants

    # Target the observed pre-release apple pose only after successful walking,
    # basket placement and apple lift. Try the measured correction on a frozen
    # candidate and retain the original B1 trajectory if the predicate fails.
    parents = [baseline, *variants]
    release = None if events is None else events["apple_release"]
    side = info["stages"]["apple_hand"]
    if release is None:
        grip = archive.hand[:, side] >= 0.5
        openings = np.flatnonzero(grip[:-1] & ~grip[1:]) + 1
        if not len(openings):
            return variants
        release = int(openings[-1])
    for parent in parents:
        record, rows, _, _, parent_cmd, parent_witness = parent
        checks = record["replay"]["checks"]
        if not all(
            checks[k]
            for k in (
                "arrived_at_stance",
                "arrived_at_table",
                "basket_on_table",
                "apple_lifted",
            )
        ):
            continue
        correction = apple_release_offsets(rows, release, side)
        if correction is None:
            continue
        offsets, diagnostics = correction
        for gain in (1.0, 0.65, 1.3):
            poses, joints = project_wrist_offsets(
                scene, parent_cmd, parent_witness, offsets * gain
            )
            item = _wrist_replay_candidate(
                scene,
                audit,
                "apple_release_wrist",
                poses,
                joints,
                {**diagnostics, "gain": gain, "parent": record.get("method", "b1_raw")},
            )
            variants.append(item)
            if item[0]["passed"]:
                return variants
    return variants


def _refine_archive_dock(scene, archive, audit, baseline, read_teacher):
    """Evaluate a bounded stage velocity residual before correcting the grasp."""
    from .distill import project_wrist_offsets
    from .placement import apple_grasp_offsets, apple_release_offsets

    base_record, base_rows, _, _, base_cmd, base_witness = baseline
    checks = base_record["replay"]["checks"]
    events = archive.metadata.get("events")
    if (
        archive.teacher_windows is None
        or events is None
        or checks["arrived_at_table"]
        or not (
            checks["arrived_at_stance"]
            and checks["basket_lifted"]
            and checks["standing"]
        )
    ):
        return []

    info = archive.metadata
    a, b = (info["timing"][key] for key in ("carry_start_frame", "carry_arrival_frame"))
    if b - a < FUTURE:
        return []
    err = np.asarray(info["dock_goal"][:2]) - base_rows[b]["actual"][0, :2]
    progress = _quintic(np.clip((np.arange(len(base_cmd)) - a) / (b - a), 0, 1))
    side = info["stages"]["apple_hand"]
    variants = []
    teacher = None
    for gain in (1.4, 2.1, 1.8):
        terminal = _bounded_vector(err * gain, 0.30)
        shift = terminal * progress[:, None]
        cmd = base_cmd.copy()
        q = base_witness.copy()
        cmd[:, :, :2] += shift[:, None, :]
        q[:, :2] += shift
        diagnostic = {
            "arrival_error_xy_m": err.tolist(),
            "integrated_delta_xy_m": terminal.tolist(),
        }
        candidate = _wrist_replay_candidate(
            scene, audit, "dock_velocity", cmd, q, diagnostic
        )
        variants.append(candidate)
        record, rows = candidate[:2]
        if record["passed"]:
            return variants
        achieved = record["replay"]["checks"]
        if not (achieved["arrived_at_table"] and achieved["basket_on_table"]):
            continue
        if teacher is None:
            teacher = read_teacher()
        if achieved["apple_lifted"]:
            offsets = None
            scales = (1.0,)
        else:
            grasp = apple_grasp_offsets(teacher, rows, events["apple_grasp"], side)
            if grasp is None:
                continue
            offsets, delta = grasp
            diagnostic = {**diagnostic, "apple_grasp_delta_w_m": delta}
            scales = (1.0, 0.65, 1.3)
        for scale in scales:
            poses, joints = cmd, q
            if offsets is not None:
                poses, joints = project_wrist_offsets(
                    scene, poses, joints, offsets * scale
                )
            detail = {**diagnostic, "wrist_gain": scale}
            trial = _wrist_replay_candidate(
                scene, audit, "dock_and_apple_wrist", poses, joints, detail
            )
            variants.append(trial)
            if trial[0]["passed"]:
                return variants
            if trial[0]["replay"]["checks"]["apple_lifted"]:
                release = apple_release_offsets(trial[1], events["apple_release"], side)
                if release is None:
                    continue
                poses, joints = project_wrist_offsets(scene, poses, joints, release[0])
                trial = _wrist_replay_candidate(
                    scene,
                    audit,
                    "dock_and_apple_wrist",
                    poses,
                    joints,
                    {**detail, "release": release[1]},
                )
                variants.append(trial)
                if trial[0]["passed"]:
                    return variants
    return variants


def replay_l9_archive(
    archive_path,
    onnx,
    asset_root,
    out,
    *,
    video=False,
    save_reference=False,
    refine_wrist=False,
    refine_dock=False,
):
    """Reconstruct the archived online commands without running the online collector."""
    started = time.perf_counter()
    archive = load_online_reference(archive_path)
    info = archive.metadata
    if info["task"] != TASK or info["onnx_sha256"] != _onnx_sha256(onnx):
        raise ValueError("The L-9 archive and replay model must match")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    anchors = {name: np.asarray(pose) for name, pose in info["anchors"].items()}
    scene = L9Scene(asset_root, anchors, table_size=info["table_size"])
    controller = Sparse5Controller(onnx, scene)
    initial_state = np.asarray(info["initial_state"], dtype=float)
    if (
        initial_state.shape != scene.snapshot().shape
        or not np.isfinite(initial_state).all()
    ):
        raise ValueError("The archived initial state does not match the scene model")
    timing = info["timing"]
    a, c, d, m = (
        timing[key]
        for key in (
            "arrival_frame",
            "carry_start_frame",
            "carry_arrival_frame",
            "manip_start_frame",
        )
    )
    hand = archive.hand
    if not 0 <= a <= m <= c <= d < len(hand):
        raise ValueError("Invalid L-9 stage timing in the online archive")

    def audit(packets, cert):
        rows, actions, forces, _ = _replay_packets(
            scene, controller, initial_state, packets, hand
        )
        at_basket = arrival(rows[a]["actual"][0], info["goal"], info["stand"])
        at_table = arrival(rows[d]["actual"][0], info["dock_goal"], info["dock_stand"])
        task = _evaluate_l9(
            rows,
            at_basket,
            at_table,
            info["stages"],
            anchors["basket"][:3],
            anchors["apple"][:3],
            m,
            (c, d),
        )
        peak = float(forces.max(initial=0.0))
        result = {
            "passed": bool(task["passed"] and peak <= 1.0 and cert["passed"]),
            "failed_checks": [key for key, ok in task["checks"].items() if not ok],
            "replay": task,
            "arrival": at_basket,
            "carry_arrival": at_table,
            "interfoot_peak_200hz_N": peak,
        }
        return result, rows, actions, forces

    cmd, witness, offset = integrate_navigation(
        archive.cmd0, archive.witness0, archive.nav_vel
    )
    fk = _fk_certificate_1d(scene, cmd, witness)
    packets = sliding_windows(cmd, FUTURE)
    b1, rows, actions, forces = audit(packets, fk)
    replay_rows, replay_actions, replay_forces, _ = _replay_packets(
        scene, controller, initial_state, packets, hand
    )
    deterministic = _same_replay(
        (rows, actions, forces), (replay_rows, replay_actions, replay_forces)
    )
    b1["passed"] = bool(b1["passed"] and deterministic)
    selected = b1
    selected_method = "b1_raw"
    wrist_variants = []
    if refine_wrist:
        baseline = b1, rows, actions, forces, cmd, witness
        wrist_variants = _refine_archive_wrist(scene, archive, audit, baseline)
        if (
            refine_dock
            and not b1["passed"]
            and not any(c[0]["passed"] for c in wrist_variants)
        ):

            def read_teacher():
                return _replay_packets(
                    scene, controller, initial_state, archive.teacher_windows, hand
                )[0]

            wrist_variants.extend(
                _refine_archive_dock(scene, archive, audit, baseline, read_teacher)
            )
        if not b1["passed"]:
            for (
                record,
                cand_rows,
                cand_act,
                cand_forces,
                poses,
                joints,
            ) in wrist_variants:
                if not record["passed"]:
                    continue
                replay = _replay_packets(
                    scene,
                    controller,
                    initial_state,
                    sliding_windows(poses, FUTURE),
                    hand,
                )
                record["deterministic"] = _same_replay(
                    (cand_rows, cand_act, cand_forces), replay[:3]
                )
                record["passed"] = record["passed"] and record["deterministic"]
                if record["passed"]:
                    selected, selected_method = record, record["method"]
                    deterministic = record["deterministic"]
                    fk = record["fk_certificate"]
                    cmd, witness, rows, actions = poses, joints, cand_rows, cand_act
                    break
    b0, _, _, _ = audit(
        sliding_windows(archive.cmd0, FUTURE),
        _fk_certificate_1d(scene, archive.cmd0, archive.witness0),
    )
    chunk_packets, chunk_witnesses = chunked_navigation_windows(
        archive.cmd0,
        archive.witness0,
        archive.nav_vel,
        horizon=50,
        execute=15,
        future=FUTURE,
    )
    chunk_fk = _fk_certificate(scene, chunk_packets, chunk_witnesses)
    b2, _, _, _ = audit(chunk_packets, chunk_fk)
    if video:
        _render_video(scene, actions, hand, initial_state, out / "replay_b1_1d.mp4")
    report = {
        "task": TASK,
        "episode_index": info["episode_index"],
        "mode": "plan_b",
        "accepted": selected["passed"],
        "deterministic": bool(deterministic),
        "elapsed_s": round(time.perf_counter() - started, 2),
        "randomization": info["randomization"],
        "reference_certificate": fk,
        "replay": selected["replay"],
        "arrival": selected["arrival"],
        "carry_arrival": selected["carry_arrival"],
        "interfoot_peak_200hz_N": selected["interfoot_peak_200hz_N"],
        "sliding_window": {
            "mode": "plan_b",
            "gate_passed": selected["passed"],
            "archive": str(Path(archive_path).resolve()),
            "integrated_nav_total_xy_m": offset[-1].tolist(),
            "integrated_nav_peak_norm_m": float(np.linalg.norm(offset, axis=1).max()),
            "b0_current_frame_only": b0,
            "b1_full_episode_1d": b1,
            "b2_chunked_local_integral": {
                **b2,
                "chunk_horizon": 50,
                "chunk_exec": 15,
                "reference_certificate": chunk_fk,
            },
        },
    }
    if refine_wrist:
        report["sliding_window"]["selected_method"] = selected_method
        report["sliding_window"]["wrist_candidates"] = [
            item[0] for item in wrist_variants
        ]
    if report["accepted"] and save_reference:
        _save_accepted_reference(out, cmd, witness, hand, rows)
        report["reference_1d"] = "reference_1d.npz"
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def load_l9_skill(data_root, episode):
    data_root = Path(data_root)
    skill_path = data_root / "skills" / f"episode_{episode:06d}.json"
    if skill_path.is_file():
        return json.loads(skill_path.read_text())
    parquet = (
        data_root / f"train/long/{TASK}/data/chunk-000/episode_{episode:06d}.parquet"
    )
    return extract_l9_skill(parquet, skill_path)


def main():
    parser = argparse.ArgumentParser(
        description="Collect or replay a HUMANO L-9 rollout."
    )
    parser.add_argument("--episode", type=int, default=2, choices=(0, 1, 2))
    parser.add_argument("--data-root", type=Path, default=Path("data/humano_l9"))
    parser.add_argument(
        "--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-offset-xy", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--start-yaw-deg", type=float, default=0.0)
    parser.add_argument(
        "--table-offset-xy", type=float, nargs=2, default=DEFAULT_TABLE_OFFSET_XY
    )
    parser.add_argument("--table-yaw-deg", type=float, default=0.0)
    parser.add_argument("--basket-offset-xy", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--basket-yaw-deg", type=float, default=0.0)
    parser.add_argument("--apple-offset-xy", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--randomize-scene",
        action="store_true",
        help="Randomize robot spawn + table + ground basket + apple jointly using --seed.",
    )
    parser.add_argument(
        "--vla-check", action="store_true",
        help="Physically replay accepted Plan A references through the float32 VLA action codec.",
    )
    parser.add_argument(
        "--settled-delivery", action="store_true",
        help="Append 50 recorded ticks and require sustained, hand-free containment in the basket.",
    )
    parser.add_argument(
        "--no-terminal-stance-check", dest="terminal_stance_check", action="store_false",
        help="Disable Plan A terminal stance admission and recovery with --settled-delivery.",
    )
    parser.add_argument(
        "--center-apple-grasp", action="store_true",
        help="Test Dex3 planar centering and apple-relative approach candidates before closure.",
    )
    parser.add_argument(
        "--long-delivery-audit", action="store_true",
        help="Restore 70 extra ticks and the legacy speed, excursion and contact-gap checks. Requires --settled-delivery.",
    )
    parser.add_argument(
        "--robust-apple-grasp", action="store_true",
        help="Rank wrist candidates by grip retention after local apple position perturbations. Requires --center-apple-grasp.",
    )
    parser.add_argument(
        "--apple-stage-rollback", action="store_true",
        help="Retry a failed apple stage from a saved simulation and tracker state.",
    )
    parser.add_argument("--rounds", type=int)
    parser.add_argument(
        "--corrective-dock",
        action="store_true",
        help="After either Plan A fails to arrive, test a correction from the measured stance.",
    )
    parser.add_argument(
        "--dock-first",
        action="store_true",
        help="In rigid Plan A, try measured docking at the first eligible miss before increasing the lead.",
    )
    parser.add_argument(
        "--local-recovery", action="store_true",
        help="Try additional short measured corrections when historical Plan A fails.",
    )
    parser.add_argument(
        "--basket-arrival-tol-m", type=float,
        help="Override the XY radius for arrival at the basket station (default 0.08 m).",
    )
    parser.add_argument(
        "--pre-basket-bridge-ticks",
        type=int,
        default=DEFAULT_PRE_BASKET_BRIDGE_TICKS,
        help="Double-support handoff bridge ticks before Stage 1a (default 12 = 0.24 s).",
    )
    parser.add_argument(
        "--stage1a-keep-lead-ticks",
        type=int,
        default=DEFAULT_STAGE1A_KEEP_LEAD_TICKS,
        help="Leading idle ticks retained before first Stage 1a motion (default 3 = 0.06 s; <0 disables).",
    )
    parser.add_argument(
        "--basket-place-y-shift-m",
        type=float,
        default=None,
        help="Override leftward (+table Y) basket placement shift in meters (default +0.09 for left hand, 0 for right).",
    )
    parser.add_argument(
        "--min-basket-apple-clearance-m",
        type=float,
        default=DEFAULT_MIN_BASKET_APPLE_CLEARANCE_M,
        help="Minimum settled basket-to-apple XY clearance before apple pick (default 0.26 m; 0 disables).",
    )
    parser.add_argument(
        "--apple-grasp-z-offset-m",
        type=float,
        default=None,
        help="Override vertical Z offset around Stage 2 apple grasp in meters (default -0.008 for bimanual ep2/ep0, 0 for single-hand).",
    )
    parser.add_argument(
        "--mode",
        choices=("online", "plan_a", "plan_a_rigid", "plan_b"),
        default="online",
        help="online: live-feedback packets; plan_a: footstep replan; "
        "plan_a_rigid: rigid feedforward; plan_b: archived nav_vel integral.",
    )
    parser.add_argument(
        "--record-online",
        action="store_true",
        help="Save the accepted online rollout alongside its navigation velocities.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Replay an accepted online_reference.npz with plan_b.",
    )
    parser.add_argument(
        "--save-reference",
        action="store_true",
        help="Write the 1D command sequence only if its replay passes.",
    )
    parser.add_argument(
        "--save-rejected-reference", action="store_true",
        help="Save deterministic, FK-verified rejected Plan A rollouts for diagnostics.",
    )
    parser.add_argument(
        "--refine-wrist",
        action="store_true",
        help="Test offline wrist candidates on a Plan B archive.",
    )
    parser.add_argument(
        "--refine-dock",
        action="store_true",
        help="Also test a measured docking and grasp adjustment if B1 and wrist refinement fail.",
    )
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--foot-audit", action="store_true")
    args = parser.parse_args()

    if args.refine_dock and not args.refine_wrist:
        parser.error("--refine-dock requires --refine-wrist")
    if args.dock_first and args.mode != "plan_a_rigid":
        parser.error("--dock-first requires --mode plan_a_rigid")
    if args.local_recovery and args.mode != "plan_a":
        parser.error("--local-recovery requires --mode plan_a")
    if args.save_rejected_reference and args.mode not in ("plan_a", "plan_a_rigid"):
        parser.error("--save-rejected-reference requires a Plan A mode")
    if args.long_delivery_audit and not args.settled_delivery:
        parser.error("--long-delivery-audit requires --settled-delivery")
    if args.robust_apple_grasp and not args.center_apple_grasp:
        parser.error("--robust-apple-grasp requires --center-apple-grasp")
    if args.settled_delivery and args.mode not in ("plan_a", "plan_a_rigid"):
        parser.error("--settled-delivery requires a Plan A mode")
    if args.center_apple_grasp and (args.mode != "plan_a" or not args.vla_check):
        parser.error("--center-apple-grasp requires --mode plan_a --vla-check")
    if args.apple_stage_rollback and (args.mode != "plan_a" or not args.vla_check):
        parser.error("--apple-stage-rollback requires --mode plan_a --vla-check")
    if args.mode == "plan_b":
        if args.basket_arrival_tol_m is not None:
            parser.error("--basket-arrival-tol-m requires a newly generated rollout")
        if args.archive is None or args.record_online or args.corrective_dock or args.vla_check:
            parser.error(
                "plan_b requires --archive from an accepted online --record-online run"
            )
        report = replay_l9_archive(
            args.archive,
            args.onnx,
            args.data_root,
            args.out,
            video=args.video,
            save_reference=args.save_reference,
            refine_wrist=args.refine_wrist,
            refine_dock=args.refine_dock,
        )
        sliding = report["sliding_window"]
        print(
            f"L-9 B selected={sliding.get('selected_method', 'b1_raw')} "
            f"acc={report['accepted']} det={report['deterministic']} "
            f"fail={[key for key, ok in report['replay']['checks'].items() if not ok]}"
        )
        raise SystemExit(0 if report["accepted"] else 2)
    if args.archive is not None or args.refine_wrist:
        parser.error("--archive and --refine-wrist require --mode plan_b")

    skill = load_l9_skill(args.data_root, args.episode)
    run = partial(
        collect_l9,
        skill,
        args.onnx,
        args.data_root,
        start_offset_xy=tuple(args.start_offset_xy),
        start_yaw_deg=args.start_yaw_deg,
        table_offset_xy=tuple(args.table_offset_xy),
        table_yaw_deg=args.table_yaw_deg,
        basket_offset_xy=tuple(args.basket_offset_xy),
        basket_yaw_deg=args.basket_yaw_deg,
        apple_offset_xy=tuple(args.apple_offset_xy),
        seed=args.seed,
        randomize_scene=args.randomize_scene,
        rounds=args.rounds,
        mode=args.mode,
        record_online=args.record_online,
        save_reference=args.save_reference,
        save_rejected_reference=args.save_rejected_reference,
        vla_check=args.vla_check,
        settled_delivery=args.settled_delivery,
        terminal_stance_check=args.terminal_stance_check,
        long_delivery_audit=args.long_delivery_audit,
        center_apple_grasp=args.center_apple_grasp,
        robust_apple_grasp=args.robust_apple_grasp,
        apple_stage_rollback=args.apple_stage_rollback,
        corrective_dock=args.corrective_dock,
        dock_first=args.dock_first,
        local_recovery=args.local_recovery,
        basket_arrival_tol_m=args.basket_arrival_tol_m,
        pre_basket_bridge_ticks=args.pre_basket_bridge_ticks,
        stage1a_keep_lead_ticks=args.stage1a_keep_lead_ticks,
        basket_place_y_shift_m=args.basket_place_y_shift_m,
        min_basket_apple_clearance_m=args.min_basket_apple_clearance_m,
        apple_grasp_z_offset_m=args.apple_grasp_z_offset_m,
        foot_audit=args.foot_audit,
        video=args.video,
    )
    if args.local_recovery and args.vla_check and args.basket_arrival_tol_m is None:
        rep = _collect_with_basket_fallback(run, args.out)
    else:
        rep = run(args.out)
    r = rep["replay"]
    if r["checks"].get("complete_handoff") is False:
        print(f"L-9 ep={args.episode} no complete table handoff after {len(rep['attempts'])} attempts")
        raise SystemExit(2)
    cw = rep["foot_alignment"].get("stage1_carry_walk", {})
    print(
        f"L-9 ep={args.episode} acc={rep['accepted']} det={rep['deterministic']} "
        f"fk={rep['reference_certificate']['passed']} iF={rep['interfoot_peak_200hz_N']:.1f}N "
        f"roll={r['carry_max_roll_deg']:.1f}d sep={cw.get('min_lateral_ankle_spacing_m', 0):.3f}m "
        f"bTbl={r['carry_basket_table_N']:.1f}N rTbl={r['peak_robot_table_N']:.1f}N "
        f"hold={r['max_success_hold_ticks']} t={rep['elapsed_s']:.1f}s "
        f"fail={[k for k, v in r['checks'].items() if not v]}"
    )
    if args.mode in ("plan_a", "plan_a_rigid") and not rep["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
