"""Distill HUMANO A-3 into frozen object-frame keyframes and retarget them at 50 Hz."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import savgol_coeffs, savgol_filter
from scipy.spatial.transform import Rotation

FPS = 50
ANGLE_TOL = np.deg2rad(12)
BODY_NAMES = (
    "pelvis",
    "torso",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
)


def _unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _rotate(q, p):
    uv = np.cross(q[..., 1:], p)
    return p + 2 * (q[..., :1] * uv + np.cross(q[..., 1:], uv))


def _product(a, b):
    dot = (a[..., 1:] * b[..., 1:]).sum(axis=-1, keepdims=True)
    v = (
        a[..., :1] * b[..., 1:]
        + b[..., :1] * a[..., 1:]
        + np.cross(a[..., 1:], b[..., 1:])
    )
    return np.concatenate((a[..., :1] * b[..., :1] - dot, v), axis=-1)


def compose(a, b):
    """T_world_from_a @ T_a_from_b, xyz + unit (w,x,y,z), broadcast leading axes."""
    a, b = np.asarray(a), np.asarray(b)
    return np.concatenate(
        (
            a[..., :3] + _rotate(a[..., 3:], b[..., :3]),
            _unit(_product(a[..., 3:], b[..., 3:])),
        ),
        axis=-1,
    )


def inverse(a):
    a = np.asarray(a)
    qi = a[..., 3:] * np.array([1.0, -1.0, -1.0, -1.0])
    return np.concatenate((_rotate(qi, -a[..., :3]), qi), axis=-1)


def _slerp(a, b, s):
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    angle = np.arccos(np.clip(abs(dot), 0, 1))
    # sinc handles equal endpoints using the analytic limit.
    u = angle / np.pi
    return _unit(
        ((1 - s) * np.sinc((1 - s) * u) * a + s * np.sinc(s * u) * b) / np.sinc(u)
    )


def _quintic(u):
    return u**3 * (10 + u * (-15 + 6 * u))


def _interpolate(a, b, s):
    return np.concatenate(
        (a[..., :3] + s * (b[..., :3] - a[..., :3]), _slerp(a[..., 3:], b[..., 3:], s)),
        axis=-1,
    )


def _smooth(poses):
    window = min(9, (len(poses) - 1) // 2 * 2 + 1)
    if window < 5:
        return poses.copy()
    # Each tangent space is centered on its own frame. This stays continuous
    # through a half turn and also handles arbitrary quaternion sign changes.
    n, b, _ = poses.shape
    result = poses.copy()
    result[..., :3] = savgol_filter(poses[..., :3], window, 3, axis=0)
    q = poses[..., 3:]
    qinv = q * [1, -1, -1, -1]
    delta = np.zeros((n, b, 3))
    for offset, weight in zip(
        range(-(window // 2), window // 2 + 1), savgol_coeffs(window, 3)
    ):
        neighbor = np.clip(np.arange(n) + offset, 0, n - 1)
        rel = _product(qinv, q[neighbor]).reshape(-1, 4)
        delta += weight * Rotation.from_quat(
            rel, scalar_first=True
        ).as_rotvec().reshape(n, b, 3)
    dq = (
        Rotation.from_rotvec(delta.reshape(-1, 3))
        .as_quat(scalar_first=True)
        .reshape(n, b, 4)
    )
    result[..., 3:] = _unit(_product(q, dq))
    result[[0, -1]] = poses[[0, -1]]
    return result


def locomotion_mask(pelvis):
    """Hysteresis with dwell, backdated to the onset after confirmation (offline)."""
    forward = _rotate(pelvis[:, 3:], np.array([1.0, 0.0, 0.0]))
    yaw = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    speed = np.linalg.norm(np.gradient(pelvis[:, :2], axis=0), axis=1) * FPS
    turn = abs(np.gradient(yaw)) * FPS
    speed, turn = [
        uniform_filter1d(a, size=round(0.2 * FPS), mode="nearest")
        for a in (speed, turn)
    ]
    moving = (speed > 0.10) | (turn > 0.25)
    still = (speed < 0.05) & (turn < 0.12)
    state = bool(moving[0])
    out = np.full(len(speed), state)
    count = 0
    for i in range(len(speed)):
        out[i] = state
        count = count + 1 if (still[i] if state else moving[i]) else 0
        if count >= round(0.3 * FPS):
            state = not state
            out[i - count + 1 : i + 1] = state
            count = 0
    return out


def _rdp(poses, hand, forced, pos_tol=0.020, angle_tol=ANGLE_TOL):
    """Subdivide using the same time-parameterized SE(3) curve as expansion."""
    chosen = set(forced)
    bounds = sorted(chosen)
    stack = list(pairwise(bounds))
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        s = _quintic(np.arange(1, hi - lo) / (hi - lo))[:, None, None]
        interp = _interpolate(poses[lo], poses[hi], s)
        actual = poses[lo + 1 : hi]
        ep = (
            np.linalg.norm(actual[..., :3] - interp[..., :3], axis=-1).max(axis=-1)
            / pos_tol
        )
        dot = abs(np.sum(actual[..., 3:] * interp[..., 3:], axis=-1))
        er = 2 * np.arccos(np.clip(dot, 0, 1)).max(axis=-1) / angle_tol
        gh = hand[lo] + s[:, 0, :] * (hand[hi] - hand[lo])
        eg = abs(gh - hand[lo + 1 : hi]).max(axis=-1) / 0.06
        error = np.maximum.reduce((ep, er, eg))
        k = int(error.argmax())
        if error[k] > 1:
            mid = lo + 1 + k
            chosen.add(mid)
            stack.extend(((lo, mid), (mid, hi)))
    return sorted(chosen)


def _runs(values):
    cuts = np.flatnonzero(np.diff(values)) + 1
    return zip(np.r_[0, cuts], np.r_[cuts, len(values)])


def _stance(poses):
    ankles = poses[:, 4:6, :3]
    floor = np.percentile(ankles[:, :, 2], 5, axis=0)
    speed = np.linalg.norm(np.gradient(ankles, axis=0), axis=-1) * FPS
    return (ankles[:, :, 2] < floor + 0.035) & (speed < 0.16)


@dataclass
class Reference:
    poses: np.ndarray  # (time, body, xyz+wxyz) world frame
    hand: np.ndarray  # (time, left/right); 1 = closed
    events: dict[int, list[str]]
    segments: list[dict]
    time: np.ndarray
    stance: np.ndarray  # (time, left/right), inferred supporting feet


def _events(demo, motion, close, release):
    events = {}

    def mark(index, event):
        events.setdefault(int(index), []).append(event)

    mark(0, "start")
    mark(len(motion) - 1, "end")
    # A-3 has binary hand targets. Preserve exact step edges in the interpolant.
    mark(close - 1, "pre_grasp")
    mark(close, "contact_close")
    mark(release - 1, "hold_before_release")
    mark(release, "release")
    dz = demo.milk[:, 2] - demo.milk[0, 2]
    lifts = np.flatnonzero(dz[close:release] > 0.025)
    if len(lifts) == 0:
        raise ValueError("No milk lift after right-hand closure")
    lift = int(close + lifts[0])
    mark(lift, "lift")
    # Contact-force edges are inferred by forwarding recorded qpos, qvel and ctrl
    # through the simplified source scene. A 5-frame median suppresses chatter.
    for channel, threshold, on, off in (
        (1, 1.0, "right_hand_touch", "right_hand_separation"),
        (2, 0.03, "table_touch", "table_separation"),
        (3, 0.03, "bin_touch", "bin_separation"),
    ):
        active = (
            median_filter(demo.contact_forces[:, channel], size=5, mode="nearest")
            > threshold
        )
        if channel == 2:
            # Limit support events to the pick phase (the carton can later brush an edge).
            relevant = range(close, lift + 1)
        else:
            relevant = range(1, len(active))
        for i in relevant:
            if active[i] != active[i - 1]:
                mark(i, on if active[i] else off)
    bottom = demo.milk[release:, :3]
    delta = bottom - np.asarray(demo.initial["anchors"]["bin"])[:3]
    hits = np.flatnonzero(
        (abs(delta[:, :2]) <= 0.12).all(axis=1)
        & (delta[:, 2] >= -0.14)
        & (delta[:, 2] <= 0.05)
    )
    if len(hits):
        mark(release + hits[0], "milk_in_bin_region")
    for i in np.flatnonzero(np.diff(motion)) + 1:
        mark(i, "walk_start" if motion[i] else "walk_stop")
    # Retain one minimum per contiguous low-speed dwell; merge short gaps.
    wrist = _smooth(demo.poses)[:, 3, :3]
    speed = np.linalg.norm(np.gradient(wrist, axis=0), axis=-1) * FPS
    last = -5
    for a, b in _runs(speed < 0.03):
        if speed[a] < 0.03 and b - a >= 5:
            i = int(a + np.argmin(speed[a:b]))
            if i - last >= 5:
                mark(i, "wrist_dwell")
                last = i
    return events, lift


def extract_skill(demo, *, recorded_approach=False):
    """A-3 right-hand pick, transfer, and release. Freeze milk at episode start."""
    hand = demo.hand
    rising = np.flatnonzero(np.diff((hand[:, 1] > 0.5).astype(int)) == 1) + 1
    falling = np.flatnonzero(np.diff((hand[:, 1] > 0.5).astype(int)) == -1) + 1
    if len(rising) != 1 or len(falling) != 1 or rising[0] >= falling[0]:
        raise ValueError("Expected one right-hand close/open cycle for A-3")
    close, release = int(rising[0]), int(falling[0])
    motion = locomotion_mask(demo.poses[:, 0])
    events, lift = _events(demo, motion, close, release)
    # Last approach/still transition before grasp, with a short preparatory
    # interval if the operator closes the hand during continuous movement.
    stopped = [
        int(i) for i, tags in events.items() if "walk_stop" in tags and i < close
    ]
    pick_start = min(stopped[-1] if stopped else close, close - 10)
    pick_start = max(1, pick_start)
    to_bin = np.linalg.norm(
        demo.milk[:, :2] - np.asarray(demo.initial["anchors"]["bin"])[:2], axis=-1
    )
    near = np.flatnonzero(to_bin[lift + 1 : release] <= 0.12)
    place_start = int(lift + 1 + near[0]) if len(near) else release - 1
    if not (0 < pick_start < close <= lift < place_start < release < len(motion)):
        raise ValueError("Incomplete A-3 pick-transfer-release sequence")
    spans = [
        ("approach", 0, pick_start, "milk"),
        ("pick", pick_start, lift, "milk"),
        ("transfer", lift, place_start, "bin"),
        ("place", place_start, len(motion) - 1, "bin"),
    ]
    segments = []
    poses = _smooth(demo.poses)
    near_contact = np.max(demo.contact_forces[:, :2], axis=1) > 0.05
    # Include pre-contact approach and release separation margins.
    contact_band = (
        np.convolve(near_contact.astype(int), np.ones(9, dtype=int), mode="same") > 0
    )
    # Measured poses at command edges are the wrist error targets for compensation.
    for t, tags in events.items():
        if set(tags) & {
            "contact_close",
            "pre_grasp",
            "release",
            "hold_before_release",
            "lift",
        }:
            poses[t] = demo.poses[t]
    for name, lo, hi, anchor_name in spans:
        anchor = np.asarray(demo.initial["anchors"][anchor_name])
        local = compose(inverse(anchor), poses[lo : hi + 1])
        if name == "approach" and not recorded_approach:
            # A-3 has a clear, short route. Only the planar manipulation stance
            # survives distillation; the walking clock and body motion are generated.
            heading = _rotate(local[-1, 0, 3:], np.array([1.0, 0.0, 0.0]))
            segments.append(
                {
                    "skill_name": "approach",
                    "target_object": anchor_name,
                    "interp_mode": "planar_walk",
                    "waypoints_xy_in_obj": [],
                    "approach_stand_in_obj": {
                        "xy": local[-1, 0, :2].tolist(),
                        "yaw": float(np.arctan2(heading[1], heading[0])),
                        "xy_tol": 0.08,
                        "yaw_tol_deg": 12.0,
                    },
                }
            )
            continue
        forced = {0, hi - lo, *(i - lo for i in events if lo <= i <= hi)}
        if name == "place" and not recorded_approach:
            # Only command edges and observed events enter compact_place. The
            # teleoperator's intermediate whole-body tracking error is irrelevant.
            indices = sorted(forced)
        else:
            indices = _rdp(local, hand[lo : hi + 1], forced)
        keyframes = []
        for k, i in enumerate(indices):
            t = lo + i
            tags = events.get(t, ["rdp_clearance"])
            row = {
                "idx": k,
                "source_frame": int(t),
                "event": tags[0],
                "events": tags,
                "T_ee_in_obj": {
                    "left": local[i, 2].round(9).tolist(),
                    "right": local[i, 3].round(9).tolist(),
                },
                "T_body_in_obj": {
                    BODY_NAMES[j]: local[i, j].round(9).tolist() for j in (0, 1, 4, 5)
                },
                "hand_cmd": hand[t].tolist(),
                "pelvis_z": float(poses[t, 0, 2]),
                "contact_locked": bool(close - 1 <= t <= release or contact_band[t]),
                "dt_to_next": float((indices[k + 1] - i) / FPS)
                if k + 1 < len(indices)
                else 0.0,
            }
            keyframes.append(row)
        heading = _rotate(local[0, 0, 3:], np.array([1.0, 0.0, 0.0]))
        stand = {
            "xy": local[0, 0, :2].tolist(),
            "yaw": float(np.arctan2(heading[1], heading[0])),
            "xy_tol": 0.05,
            "yaw_tol_deg": 8.0,
        }
        segments.append(
            {
                "skill_name": name,
                "target_object": anchor_name,
                "source_type": "S1_hum_distill",
                "anchor_frame_mode": "object_init"
                if anchor_name == "milk"
                else "target_container",
                "active_arms": ["right"],
                "active_foot": None,
                "approach_stand_in_obj": stand,
                "interp_mode": "quintic_slerp",
                "keyframes": keyframes,
            }
        )
    if not recorded_approach:
        segments[-1] = compact_place(segments[-1])
    return {
        "schema_version": 1 if recorded_approach else 2,
        "skill_name": "table_milk_to_trash_can",
        "source": demo.provenance,
        "fps": FPS,
        "pose_order": "xyz_wxyz",
        "body_order": list(BODY_NAMES),
        "offline_contact_reconstruction": {
            "method": "mj_forward + mj_contactForce using recorded qpos/qvel/ctrl on source skeleton and Dex3 contact meshes; torso/leg visual meshes omitted",
            "channels": ["left_hand_milk", "right_hand_milk", "table_milk", "bin_milk"],
            "max_normal_n": demo.contact_forces.max(axis=0).tolist(),
            "terminal_normal_n": demo.contact_forces[-1].tolist(),
        },
        "source_events": {
            "right_hand_touch": "reconstructed right hand/milk force > 1 N, 5-frame median",
            "table_separation": "reconstructed table/milk force falls below 0.03 N",
            "bin_touch": "reconstructed bin/milk force exceeds 0.03 N",
            "contact_close": "recorded teleop command rising edge",
            "release": "recorded teleop command falling edge",
            "lift": "recorded milk body 0.025 m above initial height",
            "milk_in_bin_region": "source geometry predicate; bin_touch is separately reconstructed",
        },
        "source_motion": [
            {
                "start": int(a),
                "end": int(b - 1),
                "mode": "locomotion" if motion[a] else "stationary",
            }
            for a, b in _runs(motion)
        ],
        "initial": demo.initial,
        "segments": segments,
    }


def _frame_poses(frame):
    p = frame["T_body_in_obj"]
    e = frame["T_ee_in_obj"]
    return np.array(
        [
            p["pelvis"],
            p["torso"],
            e["left"],
            e["right"],
            p["left_ankle"],
            p["right_ankle"],
        ]
    )


def compact_place(segment):
    """Keep the entry and opening poses. Preserve observed events separately from motion."""
    if segment["interp_mode"] == "goal_place":
        return segment
    frames = segment["keyframes"]
    first = deepcopy(frames[0])
    opened = deepcopy(next(f for f in frames if "release" in f["events"]))
    held = next((f for f in frames if "hold_before_release" in f["events"]), opened)
    opened["T_body_in_obj"] = deepcopy(held["T_body_in_obj"])
    # Keep the nominal feet planted and use the passive wrist's entry pose
    # relative to the pelvis to define its relaxed endpoint.
    start_body, end_body = first["T_body_in_obj"], opened["T_body_in_obj"]
    for foot in ("left_ankle", "right_ankle"):
        end_body[foot] = start_body[foot].copy()
    left_local = compose(inverse(start_body["pelvis"]), first["T_ee_in_obj"]["left"])
    opened["T_ee_in_obj"]["left"] = compose(end_body["pelvis"], left_local).tolist()
    reaches = np.asarray([f["T_ee_in_obj"]["right"][:3] for f in (first, opened)])
    # Peak speed of a unit-time minimum-jerk stroke is 1.875 times its mean.
    seconds = max(1.2, 1.875 * np.linalg.norm(reaches[1] - reaches[0]) / 0.38)
    first.update(
        idx=0, event="place_entry", events=["place_entry"], dt_to_next=float(seconds)
    )
    opened.update(idx=1, dt_to_next=0.0)
    events = [
        {"source_frame": f["source_frame"], "events": f["events"]}
        for f in frames
        if f["events"] != ["rdp_clearance"]
    ]
    return {
        **segment,
        "interp_mode": "goal_place",
        "keyframes": [first, opened],
        "source_event_markers": events,
        "post_open_hold_s": 0.70,
    }


def expand_skill(skill, anchors=None, *, seed=None, include_approach=None):
    """Recover world-space commands from keyframes. A seed augments free transitions.

    The transfer stage smoothly changes anchors from the milk to the bin. This
    preserves both boundary poses when the two objects move independently.
    """
    if (
        skill["schema_version"] not in (1, 2)
        or skill["fps"] != FPS
        or skill["body_order"] != list(BODY_NAMES)
    ):
        raise ValueError("Incompatible A-3 skill schema, time base or body order")
    if include_approach is None:
        include_approach = skill["schema_version"] == 1
    if include_approach and skill["schema_version"] == 2:
        raise ValueError(
            "This skill has only a planar walking goal; select the planar planner"
        )
    originals = skill["initial"]["anchors"]
    anchors = {**originals, **(anchors or {})}
    rng = np.random.default_rng(seed) if seed is not None else None
    poses, hand, segments, events = [], [], [], {}
    start = 0
    for segment in skill["segments"]:
        name = segment["skill_name"]
        if name == "approach" and not include_approach:
            continue
        anchor = segment["target_object"]
        goal_place = name == "place" and skill["schema_version"] == 2
        if goal_place:
            # Also support previously extracted v2 skills with a dense place segment.
            segment = compact_place(segment)
        frames = segment["keyframes"]
        local = np.stack([_frame_poses(f) for f in frames])
        commands = np.array([f["hand_cmd"] for f in frames])
        intervals = np.array([f["dt_to_next"] for f in frames[:-1]]) * FPS
        if rng is not None:
            for i, f in enumerate(frames[1:-1], 1):
                if f["event"] == "rdp_clearance" and not f["contact_locked"]:
                    local[i, 3, :3] += rng.uniform(-0.015, 0.015, 3)
                    angle = rng.normal(size=3)
                    angle *= rng.uniform(0, np.deg2rad(5)) / np.linalg.norm(angle)
                    dq = Rotation.from_rotvec(angle).as_quat(scalar_first=True)
                    local[i, 3, 3:] = _product(local[i, 3, 3:], dq)
            intervals *= rng.uniform(0.85, 1.2)
        counts = np.maximum(1, np.rint(intervals).astype(int))
        times = np.r_[0, counts.cumsum()]
        grid = np.arange(times[-1] + 1)
        idx = np.minimum(np.searchsorted(times, grid, side="right") - 1, len(times) - 2)
        s = _quintic((grid - times[idx]) / counts[idx])
        local = _interpolate(local[idx], local[idx + 1], s[:, None, None])
        current = compose(anchors[anchor], local)
        if name in ("approach", "transfer"):
            source = np.asarray(originals[anchor])
            if name == "transfer":
                source = compose(
                    compose(anchors["milk"], inverse(originals["milk"])), source
                )
            blend = _quintic(grid / grid[-1])[:, None]
            bridge = _interpolate(source, np.asarray(anchors[anchor]), blend)
            current = compose(bridge[:, None, :], local)
        g = commands[idx] + s[:, None] * (commands[idx + 1] - commands[idx])
        for i, t in enumerate(times):
            dest = events.setdefault(int(start + t), [])
            for tag in frames[i]["events"]:
                if tag not in dest:
                    dest.append(tag)
        if goal_place:
            # Approach with a closed hand, then express opening as an edge.
            # Waiting at the endpoint contributes no additional pose anchor.
            g[:] = commands[0]
            hold = max(1, round(FPS * segment["post_open_hold_s"]))
            current = np.concatenate(
                (current, np.repeat(current[-1:], 1 + hold, axis=0))
            )
            g = np.concatenate((g, np.repeat(commands[-1:], 1 + hold, axis=0)))
            endpoint = start + int(times[-1])
            # A source contact transition at the same frame as the command
            # is archival. Physical separation must be measured in this scene.
            events[endpoint] = ["hold_before_release"]
            events[endpoint + 1] = ["release"]
            grid = np.arange(len(current))
            events[start + len(current) - 1] = ["end"]
        keep = slice(1, None) if poses else slice(None)
        poses.append(current[keep])
        hand.append(g[keep])
        end = start + int(grid[-1])
        segments.append(
            {"name": name, "start": start, "end": end, "target_object": anchor}
        )
        start = end
    poses = np.concatenate(poses)
    return Reference(
        poses,
        np.concatenate(hand),
        events,
        segments,
        np.arange(len(poses)) / FPS,
        _stance(poses),
    )


def main():
    from .demo import load_demo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--recorded-approach",
        action="store_true",
        help="export the v1 full-body approach for baseline comparisons",
    )
    args = parser.parse_args()
    skill = extract_skill(
        load_demo(args.episode), recorded_approach=args.recorded_approach
    )
    ref = expand_skill(skill)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(skill, indent=2, allow_nan=False) + "\n")
    print(
        f"{args.out}: {len(ref.time)} interpolated frames, {sum(len(s.get('keyframes', [])) for s in skill['segments'])} keyframes"
    )


if __name__ == "__main__":
    main()
