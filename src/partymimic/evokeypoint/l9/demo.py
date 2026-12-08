"""Offline demo reader and atomic skill extractor for HUMANO Long-Horizon L-9."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.g1mj.g1mj_constants import SPEC
from partymimic.motion import sparse5_bodies

from ..skill import _interpolate, _quintic, _rdp, _smooth, compose, inverse
from ..walking import _angle_difference, _yaw
from .scene import L9_OBJECTS, _numbers

TASK = "G1WholebodyLongGroundBasketToTableAppleToBasketTeleop"


@dataclass
class L9Demo:
    poses: np.ndarray
    apple: np.ndarray
    basket: np.ndarray
    hand: np.ndarray
    stance: np.ndarray
    initial: dict
    stages: dict
    provenance: dict


def _source_model(resources, anchors, table_size):
    robot_xml = (resources / "robots/g1_sonic/g1_29dof_with_hand.xml").resolve()
    root = ET.parse(robot_xml).getroot()
    root.find("compiler").attrib.pop("meshdir")
    for mesh in list(root.findall("asset/mesh")):
        if "_hand_" in mesh.get("name"):
            mesh.set("file", str(robot_xml.parent / "meshes" / mesh.get("file")))
        else:
            root.find("asset").remove(mesh)
    for parent in root.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("mesh") and "_hand_" not in geom.get("mesh"):
                parent.remove(geom)
    world = root.find("worldbody")
    for other in root.findall("worldbody")[1:]:
        world.extend(list(other))
        root.remove(other)
    for name in ("apple", "basket"):
        uid, mass, _ = L9_OBJECTS[name]
        label = uid.split("/")[-1]
        folder = (resources / "objects/rigid" / uid / "original/output_mjcf").resolve()
        gt = ET.parse(folder / f"{label}_usd_collision.xml")
        pose = anchors[name]
        body = ET.SubElement(
            world, "body", name=name, pos=_numbers(pose[:3]), quat=_numbers(pose[3:])
        )
        ET.SubElement(body, "freejoint", name=f"{name}_free")
        meshes = gt.findall("asset/mesh")
        hulls = [m for m in meshes if "usd_collision/" in m.get("file")]
        for m in meshes:
            mn = f"{name}_{m.get('name')}"
            m.set("name", mn)
            m.set("file", str(folder / m.get("file")))
            root.find("asset").append(m)
            if m in hulls:
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{name}_col_{hulls.index(m)}",
                    type="mesh",
                    mesh=mn,
                    mass=str(mass / len(hulls)),
                )
    table = ET.SubElement(
        world,
        "body",
        name="table",
        pos=_numbers(anchors["table"][:3]),
        quat=_numbers(anchors["table"][3:]),
    )
    ET.SubElement(
        table,
        "geom",
        name="table_surface",
        type="box",
        size=_numbers(np.asarray(table_size) / 2),
    )
    ET.SubElement(world, "geom", type="plane", size="0 0 1")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _hand_spans(closure_col):
    closed = closure_col >= 0.5
    edges = np.flatnonzero(closed[:-1] != closed[1:]) + 1
    spans = []
    state = bool(closed[0])
    s0 = 0
    for e in [*edges.tolist(), len(closed)]:
        if state:
            spans.append((s0, int(e)))
        state = not state
        s0 = int(e)
    return spans


def load_l9_demo(path: Path) -> L9Demo:
    import pyarrow.parquet as pq

    path = Path(path)
    root = path.parents[2]
    if root.name != TASK:
        raise ValueError(f"Expected .../train/long/{TASK}/data/chunk-*/episode_*.parquet")
    info = json.loads((root / "meta/info.json").read_text())
    if info["fps"] != 50:
        raise ValueError(f"Unsupported fps {info['fps']}")
    table = pq.read_table(
        path,
        columns=[
            "sim.qpos",
            "sim.nq",
            "sim.qvel",
            "sim.robot_qpos",
            "sim.robot_qvel",
            "observation.state",
            "teleop.left_hand_joints",
            "teleop.right_hand_joints",
            "episode_index",
            "frame_index",
            "timestamp",
            "hand_type",
        ],
    )

    def vec(key):
        col = table[key].combine_chunks()
        return col.values.to_numpy().reshape(len(col), col.type.list_size)

    episode = table["episode_index"][0].as_py()
    n = table.num_rows
    record = next(
        json.loads(line)
        for line in (root / "meta/episodes.jsonl").read_text().splitlines()
        if json.loads(line)["episode_index"] == episode
    )
    config = json.loads(record["environment_config"])
    actors = config["layout"]["actors"]
    qpos = vec("sim.qpos")[:, :64]
    robot = vec("sim.robot_qpos")
    qvel = vec("sim.robot_qvel")
    obs = vec("observation.state")
    joint_pos = np.column_stack((obs[:, :22], obs[:, 29:36]))
    apple = qpos[:, 50:57]
    basket = qpos[:, 57:64]

    anchors = {
        "apple": apple[0].tolist(),
        "basket": basket[0].tolist(),
        "table": actors["table"]["pose"]["position"]
        + actors["table"]["pose"]["quaternion"],
    }
    model = _source_model(
        (root.parents[2] / "resources").resolve(), anchors, actors["table"]["size"]
    )
    data = mj.MjData(model)
    ids = [
        model.body(SPEC.tracked_bodies[i]).id
        for i in sparse5_bodies(SPEC.tracked_bodies)
    ]
    poses = np.empty((n, len(ids), 7))
    for i in range(n):
        data.qpos[:] = qpos[i]
        mj.mj_kinematics(model, data)
        poses[i] = np.c_[data.xpos[ids], data.xquat[ids]]

    targets = np.stack(
        (vec("teleop.left_hand_joints"), vec("teleop.right_hand_joints")), axis=1
    )
    strength = np.linalg.norm(targets, axis=-1)
    closed = targets[strength.argmax(axis=0), np.arange(2)]
    hand = np.divide(
        strength,
        strength.max(axis=0),
        out=np.zeros_like(strength),
        where=strength.max(axis=0) > 1e-5,
    )

    # Infer planted stance feet from ankle vertical height and planar speed.
    ankle_z = poses[:, 4:6, 2]
    floor_z = np.percentile(ankle_z, 20, axis=0)
    ankle_speed = np.zeros((n, 2))
    ankle_speed[1:] = 50.0 * np.linalg.norm(np.diff(poses[:, 4:6, :2], axis=0), axis=-1)
    stance = (ankle_z <= floor_z[None] + 0.025) & (ankle_speed <= 0.12)
    # Guarantee at least one foot in support at every frame.
    neither = ~stance.any(axis=1)
    if neither.any():
        lower = np.argmin(ankle_z[neither], axis=1)
        stance[neither, lower] = True

    # Detect Stage 1 (basket grasp -> release) and Stage 2 (apple grasp -> release).
    all_spans = [
        (side, s0, s1)
        for side in (0, 1)
        for s0, s1 in _hand_spans(hand[:, side])
        if s1 - s0 >= 20
    ]
    all_spans.sort(key=lambda x: x[1])
    # Identify which span lifts the basket (> 0.15 m rise) and which lifts the apple (> 0.05 m rise).
    basket_span = None
    apple_span = None
    for side, s0, s1 in all_spans:
        b_rise = float(basket[s0:s1, 2].max() - basket[s0, 2])
        a_rise = float(apple[s0:s1, 2].max() - apple[s0, 2])
        if basket_span is None and b_rise > 0.15:
            basket_span = (side, s0, s1)
        if a_rise > 0.05:
            apple_span = (side, s0, s1)
    if basket_span is None or apple_span is None:
        raise ValueError(f"Could not detect both L-9 grasp stages in spans={all_spans}")

    b_side, b_grasp, b_rel = basket_span
    a_side, a_grasp, a_rel = apple_span

    # Detect Stage-1 carry-walk single-support window so collector can replace the raw
    # choppy teleop footsteps with a clean, wide-stance synthesized carry walk.
    ss = np.flatnonzero(~stance.all(axis=1))
    ss_s1 = ss[(ss >= b_grasp) & (ss <= b_rel)]
    if len(ss_s1):
        walk_start = max(b_grasp + 10, int(ss_s1[0]) - 5)
        walk_end = min(b_rel - 10, int(ss_s1[-1]) + 5)
    else:
        walk_start = int(b_grasp + (b_rel - b_grasp) // 2)
        walk_end = walk_start

    stages = {
        "basket_hand": int(b_side),  # 0=left, 1=right
        "basket_grasp": int(b_grasp),
        "basket_release": int(b_rel),
        "stage1_walk_start": int(walk_start),
        "stage1_walk_end": int(walk_end),
        "basket_demo_placed_xyz": basket[min(n - 1, b_rel + 25), :3].tolist(),
        "apple_hand": int(a_side),
        "apple_grasp": int(a_grasp),
        "apple_release": int(a_rel),
        "apple_demo_placed_xyz": apple[-1, :3].tolist(),
    }

    # Express the demo's pickup station in the initial ground basket frame for planar_approach.
    b_yaw = _yaw(np.asarray(anchors["basket"]))
    stand_xy = Rotation.from_euler("z", -b_yaw).apply(
        np.r_[poses[0, 0, :2] - np.asarray(anchors["basket"])[:2], 0.0]
    )[:2]
    stand = {
        "xy": stand_xy.tolist(),
        "yaw": float(_angle_difference(_yaw(poses[0, 0]), b_yaw)),
        "xy_tol": 0.08,
        "yaw_tol_deg": 12.0,
    }
    # Express the demo's post-walk table docking station in the table frame.
    t_anchor = np.asarray(anchors["table"], dtype=float)
    t_yaw = _yaw(t_anchor)
    dock_xy = Rotation.from_euler("z", -t_yaw).apply(
        np.r_[poses[walk_end, 0, :2] - t_anchor[:2], 0.0]
    )[:2]
    dock_in_table = {
        "xy": dock_xy.tolist(),
        "yaw": float(_angle_difference(_yaw(poses[walk_end, 0]), t_yaw)),
        "xy_tol": 0.08,
        "yaw_tol_deg": 12.0,
    }

    initial = {
        "root_pose": robot[0, :7].tolist(),
        "joint_names": list(SPEC.joint_names),
        "joint_pos": joint_pos[0].tolist(),
        "root_qvel": qvel[0, :6].tolist(),
        "joint_vel": np.r_[qvel[0, 6:28], qvel[0, 35:42]].tolist(),
        "hand": hand[0].tolist(),
        "closed_hand_targets": closed.tolist(),
        "anchors": anchors,
        "stand_in_basket": stand,
        "dock_in_table": dock_in_table,
        "scene": {
            "table_size": actors["table"]["size"],
            "apple_asset": actors["container"]["uid"],
            "basket_asset": actors["target"]["uid"],
        },
    }
    provenance = {
        "dataset": "Symbiosis-Robotics/HUMANO",
        "split": "train",
        "suite": "long",
        "task": TASK,
        "episode_index": int(episode),
        "frames": int(n),
        "instruction": record["tasks"][0],
    }
    return L9Demo(poses, apple, basket, hand, stance, initial, stages, provenance)


def _distill_stage_keyframes(poses, hand, anchor, forced, *, pos_tol: float = 0.020):
    """Distill a manipulation slice into sparse object-frame keyframes via RDP."""
    inv_anchor = inverse(np.asarray(anchor, dtype=float))
    # Preserve every hand open/close transition edge exactly (both k and k+1).
    hand_edges = np.flatnonzero(np.any(np.abs(np.diff(hand, axis=0)) > 0.05, axis=1))
    all_forced = set(int(i) for i in forced)
    for e in hand_edges:
        all_forced.add(int(e))
        all_forced.add(int(e) + 1)
    idxs = _rdp(poses, hand, sorted(all_forced), pos_tol=pos_tol)
    kfs = []
    for idx in idxs:
        rel_pose = compose(inv_anchor[None], poses[idx])
        kfs.append(
            {
                "t": int(idx),
                "pose": rel_pose.tolist(),
                "hand": hand[idx].tolist(),
            }
        )
    return kfs


def expand_l9_keyframes(keyframes, anchor, *, smooth: bool = True):
    """Expand sparse object-frame keyframes into a 50 Hz quintic SE(3) spline."""
    anchor = np.asarray(anchor, dtype=float)
    n = int(keyframes[-1]["t"]) + 1
    poses = np.empty((n, 6, 7), dtype=float)
    hand = np.empty((n, 2), dtype=float)
    world_kfs = [compose(anchor[None], np.asarray(k["pose"], dtype=float)) for k in keyframes]
    for i in range(len(keyframes) - 1):
        t0, t1 = int(keyframes[i]["t"]), int(keyframes[i + 1]["t"])
        p0, p1 = world_kfs[i], world_kfs[i + 1]
        h0 = np.asarray(keyframes[i]["hand"], dtype=float)
        h1 = np.asarray(keyframes[i + 1]["hand"], dtype=float)
        span = max(1, t1 - t0)
        for dt in range(span):
            s = float(_quintic(dt / span))
            poses[t0 + dt] = _interpolate(p0, p1, s)
            hand[t0 + dt] = h0 + s * (h1 - h0)
    poses[-1] = world_kfs[-1]
    hand[-1] = np.asarray(keyframes[-1]["hand"], dtype=float)
    if smooth and len(poses) >= 5:
        poses = _smooth(poses)
    return poses, hand


def extract_l9_skill(parquet_path: Path, out_json: Path | None = None) -> dict:
    """Extract a standalone sparse-keyframe JSON skill record from one L-9 Parquet demo."""
    demo = load_l9_demo(parquet_path)
    st = demo.stages
    n = len(demo.poses)
    w0 = int(st["stage1_walk_start"])
    w1 = int(st["stage1_walk_end"])
    bg = int(st["basket_grasp"])
    br = int(st["basket_release"])
    ag = int(st["apple_grasp"])
    ar = int(st["apple_release"])

    place_onset = max(w1, br - 42)
    s1c_end = min(n - 1, br + 25)
    b_anchor = np.asarray(demo.initial["anchors"]["basket"], dtype=float)
    t_anchor = np.asarray(demo.initial["anchors"]["table"], dtype=float)

    # Distill each manipulation stage into sparse object-frame keyframes (A-3 skill.py paradigm)
    kf_1a = _distill_stage_keyframes(
        demo.poses[: w0 + 1],
        demo.hand[: w0 + 1],
        b_anchor,
        forced=[0, max(1, bg - 15), bg, min(w0, bg + 25), w0],
    )
    kf_1c = _distill_stage_keyframes(
        demo.poses[place_onset : s1c_end + 1],
        demo.hand[place_onset : s1c_end + 1],
        t_anchor,
        forced=[0, max(1, br - place_onset), s1c_end - place_onset],
    )
    kf_2 = _distill_stage_keyframes(
        demo.poses[s1c_end:],
        demo.hand[s1c_end:],
        t_anchor,
        forced=[
            0,
            max(1, ag - s1c_end - 25),
            max(1, ag - s1c_end),
            max(1, (ag + ar) // 2 - s1c_end),
            max(1, ar - s1c_end),
            n - 1 - s1c_end,
        ],
    )
    # Also record reference carry pose (w1) in pelvis-relative frame for carry-walk builder
    st = dict(st)
    st["place_onset"] = int(place_onset)
    st["stage1c_end"] = int(s1c_end)
    st["carry_ref_pose"] = demo.poses[w1].tolist()

    skill = {
        "schema_version": 2,
        "task": TASK,
        "provenance": demo.provenance,
        "initial": demo.initial,
        "stages": st,
        "keyframes": {
            "stage1a_lift": {"frame": "basket", "items": kf_1a},
            "stage1c_place": {"frame": "table", "items": kf_1c},
            "stage2_apple": {"frame": "table", "items": kf_2},
        },
        "keyframe_counts": {
            "stage1a_lift": len(kf_1a),
            "stage1c_place": len(kf_1c),
            "stage2_apple": len(kf_2),
            "total": len(kf_1a) + len(kf_1c) + len(kf_2),
            "raw_frames": n,
        },
        "objects": {
            "apple": [demo.apple[0].tolist(), demo.apple[-1].tolist()],
            "basket": [
                demo.basket[0].tolist(),
                demo.basket[min(n - 1, br + 25)].tolist(),
                demo.basket[-1].tolist(),
            ],
        },
    }
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(skill))
    return skill
