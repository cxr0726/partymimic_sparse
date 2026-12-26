"""Reusable flat-ground station search and whole-body IK handoff for Sparse5.

The physical start is immutable. Every candidate is an offline preview. Only
a fresh, continuous replay with the real lookahead can certify an episode.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .l9.replay import sliding_windows
from .skill import _interpolate, _quintic
from .stabilize import WalkingIK
from .walking import _angle_difference, _yaw


@dataclass
class Segment:
    cmd: np.ndarray
    q: np.ndarray
    hand: np.ndarray


def combine(*parts):
    return Segment(
        np.concatenate([s.cmd for s in parts]),
        np.concatenate([s.q for s in parts]),
        np.concatenate([s.hand for s in parts]),
    )


def bounded_vector(value, limit):
    norm = np.linalg.norm(value)
    return value * min(1.0, limit / max(norm, 1e-12))


def update_station(shift, error, *, tolerance, limit, gain=1.15):
    if np.linalg.norm(error) <= tolerance:
        return shift
    return bounded_vector(shift - bounded_vector(gain * error, 0.15), limit)


def retime_walk(walk, stance, pace):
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


def blend_ik_seam(ik: WalkingIK, q_prev, tail_q, tail_fk, qpos0, n_blend: int = 24):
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


def translate_rigid_fk(poses, witness, offsets):
    poses[:, :, :2] += offsets[:, None, :]
    witness[:, :2] += offsets


def level_feet(keypoints, *, ankle_height=None):
    """Copy the six poses, keeping each foot's XY, yaw and optionally height."""
    targets = np.array(keypoints, dtype=float, copy=True)
    for foot in targets[4:6]:
        if ankle_height is not None:
            foot[2] = ankle_height
        foot[3:] = Rotation.from_euler("z", _yaw(foot)).as_quat(scalar_first=True)
    return targets


def solve_at_station(
    ik, incoming, measured, qpos, initial_qpos, solve, *, ankle_height, blend_ticks
):
    """Start task IK at measured joints, then register its FK to the incoming command.

    solve(seed) returns a new Segment in physical scene coordinates. The constant
    translation changes the command frame only. Never translate the scene.
    """
    targets = level_feet(measured, ankle_height=ankle_height)
    robot = np.r_[qpos[ik.root_q : ik.root_q + 7], qpos[ik.qidx]]
    seed = Segment(targets[None], robot[None], incoming.hand[-1:].copy())
    suffix = solve(seed)
    gauge = incoming.cmd[-1, 4:, :2].mean(0) - suffix.cmd[0, 4:, :2].mean(0)
    previous = incoming.q[-1].copy()
    previous[:2] -= gauge
    suffix.cmd, suffix.q = blend_ik_seam(
        ik, previous, suffix.q, suffix.cmd, initial_qpos, n_blend=blend_ticks
    )
    translate_rigid_fk(suffix.cmd, suffix.q, np.broadcast_to(gauge, (len(suffix.q), 2)))
    return suffix, gauge


class StationPrefix:
    """Carry a selected approach checkpoint to the next station in this search."""

    def __init__(self, scene, controller):
        self.scene, self.controller = scene, controller
        self.initial = scene.snapshot()
        self.saved = None

    def remember(self, segment, state):
        # A step i consumes cmd[i:i + future + 1] but only hand[i].
        end = max(0, len(segment.cmd) - self.controller.future)
        if end:
            self.saved = segment.cmd.copy(), segment.hand[:end].copy(), state

    def resume(self, scene, controller, initial, prefix):
        if (
            self.saved is None
            or scene is not self.scene
            or controller is not self.controller
        ):
            return 0
        cmd, hand, state = self.saved
        if (
            not np.array_equal(initial, self.initial)
            or len(cmd) - len(hand) != controller.future
            or not np.array_equal(cmd, prefix.cmd[: len(cmd)])
            or not np.array_equal(hand, prefix.hand[: len(hand)])
        ):
            return 0
        scene.restore(state[0])
        controller.restore(state[1])
        return len(hand)


def _preview(scene, controller, segment, *, tail=0, start=0, save=False):
    """Run all but tail commands. Only the provisional end uses repeat padding."""
    windows = sliding_windows(segment.cmd, controller.future)
    checkpoint = None
    for i in range(start, len(segment.cmd) - tail):
        if save and i == len(segment.cmd) - controller.future:
            checkpoint = scene.snapshot(), controller.snapshot()
        scene.step(controller.act(windows[i]), segment.hand[i])
    if save and controller.future == 0:
        checkpoint = scene.snapshot(), controller.snapshot()
    return checkpoint


def search_station(
    scene,
    controller,
    plan,
    goal_xy,
    goal_yaw,
    *,
    tolerance,
    limit,
    max_updates=3,
    prefix=None,
    reuse=None,
    update=update_station,
):
    """Preview plan(shift) -> (Segment, turn) and keep the closest measured landing.

    The caller supplies the physical goal separately from any command lead.
    A fixed prefix (e.g. walking to the first table and picking up an object)
    can be shared only up to the last window independent of the new suffix.
    """
    if max_updates < 0 or tolerance < 0 or limit < 0:
        raise ValueError("Expected nonnegative station search bounds")
    initial = scene.snapshot()
    shift = np.zeros(2)
    attempts = []
    best = None
    checkpoint = None
    reused = 0
    try:
        if prefix is not None:
            controller.reset()
            tail = min(len(prefix.cmd), controller.future)
            if reuse is not None:
                reused = reuse.resume(scene, controller, initial, prefix)
            _preview(scene, controller, prefix, tail=tail, start=reused)
            checkpoint = scene.snapshot(), controller.snapshot()
            start = len(prefix.cmd) - tail
            prefix = Segment(prefix.cmd[start:], prefix.q[start:], prefix.hand[start:])
        for index in range(max_updates + 1):
            if checkpoint is None:
                scene.restore(initial)
                controller.reset()
            else:
                scene.restore(checkpoint[0])
                controller.restore(checkpoint[1])
            walk, turn = plan(shift)
            saved = _preview(
                scene,
                controller,
                combine(prefix, walk) if prefix is not None else walk,
                save=reuse is not None and prefix is None,
            )
            measured = scene.keypoints().copy()
            error = measured[0, :2] - goal_xy
            distance = float(np.linalg.norm(error))
            if not np.isfinite(distance):
                raise FloatingPointError("Nonfinite station measurement")
            attempts.append(
                {
                    "shift_xy_m": shift.tolist(),
                    "preturn_rad": float(turn),
                    "arrival_error_xy_m": error.tolist(),
                    "yaw_error_rad": float(
                        _angle_difference(_yaw(measured[0]), goal_yaw)
                    ),
                }
            )
            if best is None or distance < best[0]:
                best = distance, index, walk, measured, scene.data.qpos.copy()
                if saved is not None:
                    reuse.remember(walk, saved)
            updated = update(shift, error, tolerance=tolerance, limit=limit)
            if np.array_equal(updated, shift):
                break
            shift = updated
    finally:
        scene.restore(initial)
        controller.reset()
    _, selected, walk, measured, qpos = best
    return (
        walk,
        measured,
        qpos,
        {
            "station_attempts": attempts,
            "reused_prefix_ticks": reused,
            "selected_station": selected,
            "station_xy_m": np.asarray(goal_xy).tolist(),
            "measured_pelvis": measured[0].tolist(),
            "measured_feet": measured[4:].tolist(),
        },
    )
