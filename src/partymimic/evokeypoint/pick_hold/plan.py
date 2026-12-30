"""Offline one-object pick. All task frames xyz+wxyz, distances in metres."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation as R

from ..height import _low_reach
from ..ik import rotation
from ..l9.collector import DEFAULT_APPLE_GRASP_Z_OFFSET_M, _apply_apple_grasp_z_offset
from ..l9.demo import expand_l9_keyframes
from ..l9.placement import apple_grasp_span_geometry
from ..skill import _interpolate, _quintic, compose, inverse
from ..stabilize import WalkingIK
from ..station import blend_ik_seam, level_feet
from ..t2.demo import load_skill
from ..t2.scene import DATA
from .scene import TABLE_SIZE

EDGE = -TABLE_SIZE[0] / 2
# A rounded double-support posture from the beginning of T2 case 0000's pick.
# No arm target or world wrist height is copied from that reach.
READY = np.array(
    [
        -0.25,
        0,
        0,
        0.65,
        -0.40,
        0.01,
        -0.25,
        0.01,
        0,
        0.64,
        -0.40,
        -0.01,
        0.0,
        0.0,
        -0.01,
        -0.14,
        0.36,
        0.19,
        -0.75,
        -0.10,
        1.18,
        -0.12,
        -0.14,
        -0.36,
        -0.19,
        -0.76,
        0.10,
        1.19,
        0.12,
    ]
)


@dataclass(frozen=True)
class Layout:
    """Reset coordinates. Depth and gap measure from the near table edge.

    lateral and pelvis_y are absolute world y (positive left), heading and
    yaw are the robot and object rotations around world z in radians.
    """

    asset: str
    height: float = 0.55
    depth: float = 0.12
    lateral: float = -0.16
    gap: float = 0.23
    pelvis_y: float = 0.0
    heading: float = 0.0
    yaw: float = 0.0

    def object_xy(self):
        return np.array([EDGE + self.depth, self.lateral])

    def pelvis_xy(self):
        return np.array([EDGE - self.gap, self.pelvis_y])

    def relative(self):
        return R.from_euler("z", -self.heading).apply(
            np.r_[self.object_xy() - self.pelvis_xy(), 0.0]
        )[:2]


def reset_station(scene, layout, *, level_reset=False):
    root = np.r_[
        layout.pelvis_xy(),
        0.758,
        R.from_euler("z", layout.heading).as_quat(scalar_first=True),
    ]
    scene.reset(root, READY, [0, 0])
    root[2] += 0.035 - scene.keypoints()[4:, 2].min()
    scene.reset(root, READY, [0, 0])
    if level_reset:
        # READY is a rounded joint seed. A root-height correction alone leaves
        # the feet at different heights and the right sole slightly pitched.
        # Solve a stationary double-support target before starting physics.
        # These IK iterations are never recorded as observations or actions.
        ik = WalkingIK(scene.model)
        targets = level_feet(scene.keypoints(), ankle_height=0.035)
        _, q = ik.solve(
            np.repeat(targets[None], 20, axis=0),
            np.ones((20, 2), dtype=bool),
            scene.data.qpos.copy(),
            passive_left_in_pelvis=True,
        )
        # Retain the sampled pelvis XY and heading. Re-register the free root
        # rigidly so the reset, rather than just the labels, has level feet.
        pose = q[-1, :7].copy()
        pose[:2] = layout.pelvis_xy()
        attitude = rotation(pose[3:])
        yaw = attitude.as_euler("ZYX")[0]
        pose[3:] = (R.from_euler("z", layout.heading - yaw) * attitude).as_quat(
            scalar_first=True
        )
        scene.reset(pose, q[-1, 7:], [0, 0])
        feet = scene.keypoints()[4:]
        if not (
            np.all(np.abs(feet[:, 2] - 0.035) < 0.0001)
            and np.all(
                rotation(feet[:, 3:]).as_matrix()[:, 2, 2] > np.cos(np.deg2rad(0.1))
            )
        ):
            raise ValueError("Level reset did not converge in double support")


APPLE_SOURCE = DATA / "humano_l9/skills/episode_000002.json"
# Native 50 Hz offsets from the closure edge in L9 episode 2, before transport.
APPLE_WINDOW = (-51, 62)
APPLE_LIFTOFF = 38
HOLD_TICKS = 100


@lru_cache(maxsize=1)
def apple_reference():
    """Return the L9 wrist path in a gravity-aligned frame centered on the apple.

    The apple's free yaw is arbitrary. Retain the table axes from the demonstration.
    In particular do not rotate the hand with the apple's texture at reset.
    """
    skill = json.loads(APPLE_SOURCE.read_text())
    stage = skill["keyframes"]["stage2_apple"]
    g = skill["stages"]["apple_grasp"] - skill["stages"]["stage1c_end"]
    lo, hi = APPLE_WINDOW
    frames = stage["items"]
    required = {g + dt for dt in (lo, -25, -1, 0, APPLE_LIFTOFF, hi)}
    if stage["frame"] != "table" or not required.issubset(k["t"] for k in frames):
        raise ValueError("L9 episode 2 is missing required apple keyframes")
    anchors = skill["initial"]["anchors"]
    origin = np.r_[anchors["apple"][:3], anchors["table"][3:]]
    table_in_apple = compose(inverse(origin), anchors["table"])
    poses, hands = expand_l9_keyframes(frames, table_in_apple, smooth=False)
    if hands[g - 1, 1] != 0 or hands[g, 1] != 1:
        raise ValueError("Expected the L9 right-hand closure edge")
    window = slice(g + lo, g + hi + 1)
    return poses[window, 3].copy(), hands[window, 1].copy()


@lru_cache(maxsize=1)
def bottle_orientation():
    key = load_skill(DATA / "huscale_t2/skills/task2.json")["keyframes"]["grasp"]
    if key["anchor"] != "bottle":
        raise ValueError("Expected a bottle-relative T2 grasp")
    return R.from_euler("z", -np.pi / 2) * rotation(key["relative_poses"][3][3:])


def grasp_transform(scene, object_pose, heading):
    """Return the uncorrected object-relative wrist pose and Dex3 grasp center."""
    ob = rotation(object_pose[3:])
    base = R.from_euler("z", heading)
    center, span = apple_grasp_span_geometry(scene, 1)
    if scene.asset == "apple":
        wrist = apple_reference()[0][-APPLE_WINDOW[0]]
        aligned = np.r_[np.zeros(3), (ob.inv() * base).as_quat(scalar_first=True)]
        return compose(aligned, wrist), center
    if scene.asset == "milk":
        turn = (base.inv() * ob).as_euler("xyz")[2]
        local = (
            R.from_euler("z", -np.round(turn / (np.pi / 2)) * np.pi / 2)
            * bottle_orientation()
        )
    else:
        local = ob.inv() * base * bottle_orientation()
    if scene.asset == "bottle":
        center = center + 0.036 * span
    band = {"milk": 0.092, "can": 0.004, "bottle": 0.0}[scene.asset]
    return np.r_[
        np.array([0, 0, band]) - local.apply(center), local.as_quat(scalar_first=True)
    ], center


@dataclass
class Plan:
    cmd: np.ndarray
    q: np.ndarray
    hand: np.ndarray
    reach: int
    close: int
    ready: int
    cavity: np.ndarray
    relative_wrist: np.ndarray


def duration(a, b, linear=0.58, angular=2.05):
    # Peak of the quintic velocity profile is 1.875 times the mean velocity.
    distance = np.linalg.norm(a[:3] - b[:3])
    angle = (rotation(a[3:]).inv() * rotation(b[3:])).magnitude()
    return max(20, int(np.ceil(1.875 * 50 * max(distance / linear, angle / angular))))


def approach_multiplier(seed, index, low=1.0, high=1.0):
    """Sample independently of layout rejection, asset order and worker count."""
    if not np.isfinite([low, high]).all() or not 0.5 <= low <= high:
        raise ValueError("Approach duration requires finite 0.5 <= low <= high")
    if low == high:
        return float(low)
    return float(np.random.default_rng([seed, index, 0xA77]).uniform(low, high))


def make_plan(scene, layout, object_pose, *, tempo=1.0, fast=False, approach_scale=1.0):
    """Scale only the trip to the pre-grasp pose, before resolving the IK.

    The independent legacy tempo option also affects other phases. Neither
    option replaces measurement of commanded and realized joint speeds.
    """
    if not np.isfinite(tempo) or tempo < 0.5:
        raise ValueError("Expected a duration multiplier of at least 0.5")
    if not np.isfinite(approach_scale) or approach_scale < 0.5:
        raise ValueError("Expected an approach duration multiplier of at least 0.5")
    start = level_feet(scene.keypoints(), ankle_height=0.034)
    rel, cavity = grasp_transform(scene, object_pose, layout.heading)
    target = compose(object_pose, rel)
    base = R.from_euler("z", layout.heading)
    top = scene.asset == "apple"
    first = 48
    lift = target.copy()
    lift[:3] += base.apply([-0.035, -0.01, 0.17] if top else [-0.033, -0.02, 0.17])
    if top:
        path, fingers = apple_reference()
        wrist = compose(np.r_[object_pose[:3], base.as_quat(scalar_first=True)], path)
        pre = wrist[0]
        via = first + round(tempo * duration(start[3], pre) * approach_scale)
        close = via - APPLE_WINDOW[0]
        hold = close + APPLE_LIFTOFF
        crouched = close - 25
        raised = close + APPLE_WINDOW[1]
        end = raised + round(tempo * duration(wrist[-1], lift, 0.36))
    else:
        pre = target.copy()
        pre[:3] += base.apply([-0.097, -0.024, 0.025])
        if scene.asset == "bottle":
            pre[:3] += base.apply([-0.043, -0.01, -0.015])
        n = (
            (28, 12, 42)
            if fast
            else (
                duration(start[3], pre),
                duration(pre, target, 0.36),
                duration(target, lift, 0.36),
            )
        )
        n1 = round(n[0] * tempo * approach_scale)
        n2, n3 = (round(v * tempo) for v in n[1:])
        via = crouched = first + n1
        at = via + n2
        close = at + 12  # first nonzero hand command
        hold = close + 19
        end = hold + n3
    t = np.arange(end + 1)

    def ramp(i, j):
        return _quintic(np.clip((t - i) / (j - i), 0.0, 1.0))

    ref = np.repeat(start[None], len(t), axis=0)
    hand = np.zeros((len(t), 2))
    crouch = ramp(first, crouched) * (1.0 - 0.84 * ramp(hold, end))
    # Bring the shoulder into reach before seating the palm. Avoid fully extending
    # the elbow, which makes the arm-only depth corrections ineffective.
    extra = (
        float(np.clip((layout.relative()[0] - 0.345) / 0.03, 0.0, 1.0)) if top else 0.0
    )
    lean, turn = (0.18, 0.09) if top else (0.0, 0.0)
    _low_reach(
        ref,
        crouch
        * min(1.0, max(0.15, (0.79 - layout.height) / 0.27 + 0.13 * extra + lean)),
    )
    hinge = R.from_rotvec(
        crouch[:, None] * base.apply([0, 0.16 + 0.06 * extra + lean, turn])
    )
    ref[:, 1, 3:] = (hinge * rotation(ref[:, 1, 3:])).as_quat(scalar_first=True)
    ref[:, 3] = _interpolate(start[3], pre, ramp(first, via)[:, None])
    if top:
        ref[via : raised + 1, 3] = wrist
        hand[via : raised + 1, 1] = fingers
        hand[raised:, 1] = fingers[-1]
        ref[raised:, 3] = _interpolate(
            wrist[-1], lift, ramp(raised, end)[raised:, None]
        )
        ref = _apply_apple_grasp_z_offset(
            ref, 3, first, close, end, DEFAULT_APPLE_GRASP_Z_OFFSET_M
        )
    else:
        ref[via:, 3] = _interpolate(pre, target, ramp(via, at)[via:, None])
        ref[hold:, 3] = _interpolate(target, lift, ramp(hold, end)[hold:, None])
        hand[:, 1] = 0.88 * ramp(close - 1, close + 9)
        if scene.asset == "bottle":
            ref[:, 3, :3] += np.sin(np.pi * ramp(first, via))[
                :, None
            ] ** 2 * base.apply([-0.045, -0.012, 0])
    ik = WalkingIK(scene.model)
    seed = scene.data.qpos.copy()
    cmd, q = ik.solve(
        ref, np.ones((end + 1, 2), bool), seed, passive_left_in_pelvis=True
    )
    q0 = np.r_[seed[ik.root_q : ik.root_q + 7], seed[ik.qidx]]
    cmd, q = blend_ik_seam(ik, q0, q, cmd, seed, n_blend=15)

    def extend(value):
        return np.concatenate((value, np.repeat(value[-1:], HOLD_TICKS, axis=0)))

    return Plan(extend(cmd), extend(q), extend(hand), first, close, end, cavity, rel)
