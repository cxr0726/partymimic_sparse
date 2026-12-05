"""Audit recorded A-3 states in the task scene. No policy or dynamics stepping.

Geometric contacts are reconstructed with mj_forward. The terminal check is the
published A-3 predicate (carton displacement relative to bin and a bin contact).
The support, liftoff and release windows diagnose the contact sequence.
"""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pyarrow.parquet as pq

from partymimic.evokeypoint.demo import TASK, load_demo
from partymimic.evokeypoint.scene import BODY_NAMES, A3Scene


def source_skeleton(root):
    """Compile the recorded joint and body tree, without external visual assets."""
    path = root / "resources/robots/g1_sonic/g1_29dof_with_hand.xml"
    original = ET.parse(path).getroot()
    skeleton = ET.Element("mujoco")
    ET.SubElement(skeleton, "compiler", angle="radian")
    for defaults in original.findall("default"):
        skeleton.append(defaults)
    pelvis = original.find("worldbody/body[@name='pelvis']")
    if pelvis is None:
        raise ValueError("Missing HUMANO pelvis")
    for body in pelvis.iter("body"):
        for child in list(body):
            if child.tag not in ("body", "joint", "inertial"):
                body.remove(child)
    ET.SubElement(skeleton, "worldbody").append(pelvis)
    source = mujoco.MjModel.from_xml_string(ET.tostring(skeleton, encoding="unicode"))
    if (source.nq, source.nv) != (50, 49):
        raise ValueError("Unexpected recorded Dex3 skeleton")
    return source


def frame_window(mask):
    frames = np.flatnonzero(mask)
    return {
        "frames": len(frames),
        "first": int(frames[0]) if len(frames) else None,
        "last": int(frames[-1]) if len(frames) else None,
    }


def audit(path, root, source):
    demo = load_demo(path)
    scene = A3Scene(
        root, demo.initial["anchors"], table_size=demo.initial["scene"]["table_size"]
    )
    model, data = scene.model, scene.data
    original = mujoco.MjData(source)
    # The source XML enumerates the actual qpos order (including middle before
    # index on both hands). The recorded hand synergy is an *action* interface.
    qsrc, qdst = [], []
    for jid in range(source.njnt):
        is_root = source.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
        dst_jid = (
            model.body_jntadr[model.body("pelvis").id]
            if is_root
            else model.joint(source.joint(jid).name).id
        )
        width = 7 if is_root else 1
        qsrc.extend(source.jnt_qposadr[jid] + np.arange(width))
        qdst.extend(model.jnt_qposadr[dst_jid] + np.arange(width))

    records = pq.read_table(path, columns=["sim.robot_qpos"])
    raw = (
        records["sim.robot_qpos"]
        .combine_chunks()
        .values.to_numpy()
        .reshape(-1, source.nq)
    )
    body_ids = [source.body(name).id for name in BODY_NAMES]
    finger_names = [
        source.body(i).name
        for i in range(source.nbody)
        if "_hand_" in source.body(i).name
    ]
    src_fingers = [source.body(name).id for name in finger_names]
    scene_fingers = [model.body(name).id for name in finger_names]

    milk_id = model.body("milk").id
    milk_addr = model.jnt_qposadr[model.body_jntadr[milk_id]]
    # Resolve the palm mesh as well as finger bodies: HUMANO fuses the palm
    # geometry to wrist_yaw_link. A finger-only mask drops legitimate grasps.
    roles = []
    for geom in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[geom])).name.lower()
        mesh = (
            model.mesh(int(model.geom_dataid[geom])).name
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
            else ""
        )
        label = " ".join((body, model.geom(geom).name or "", mesh or "")).lower()
        if model.geom_bodyid[geom] == milk_id:
            role = "milk"
        elif "right_hand_" in label:
            role = "right_hand"
        elif "left_hand_" in label:
            role = "left_hand"
        elif "bin" in label:
            role = "bin"
        elif "table" in label:
            role = "table"
        else:
            role = "other"
        roles.append(role)
    if not {"milk", "right_hand", "bin", "table"} <= set(roles):
        raise ValueError(f"Failed to identify all A-3 collision groups: {set(roles)}")

    touches = {
        key: np.zeros(len(raw), dtype=bool)
        for key in ("left_hand", "right_hand", "bin", "table")
    }
    pos_error = np.zeros((len(raw), len(BODY_NAMES)))
    rot_error = np.zeros_like(pos_error)
    scene_pos_error = np.zeros_like(pos_error)
    finger_error = np.zeros((len(raw), len(finger_names)))
    for frame, qpos in enumerate(raw):
        original.qpos[:] = qpos
        mujoco.mj_kinematics(source, original)
        data.qpos[qdst] = qpos[qsrc]
        data.qpos[milk_addr : milk_addr + 7] = demo.milk[frame]
        mujoco.mj_forward(model, data)
        pos_error[frame] = np.linalg.norm(
            original.xpos[body_ids] - demo.poses[frame, :, :3], axis=1
        )
        scene_pos_error[frame] = np.linalg.norm(
            original.xpos[body_ids] - data.xpos[scene.body_ids], axis=1
        )
        dots = np.abs((original.xquat[body_ids] * demo.poses[frame, :, 3:]).sum(axis=1))
        rot_error[frame] = np.rad2deg(2 * np.arccos(np.clip(dots, 0.0, 1.0)))
        finger_error[frame] = np.linalg.norm(
            original.xpos[src_fingers] - data.xpos[scene_fingers], axis=1
        )
        for contact in data.contact:
            a, b = roles[contact.geom1], roles[contact.geom2]
            if a == "milk" and b in touches:
                touches[b][frame] = True
            elif b == "milk" and a in touches:
                touches[a][frame] = True

    height = demo.milk[:, 2] - demo.milk[0, 2]
    delta = demo.milk[:, :3] - np.asarray(demo.initial["anchors"]["bin"])[:3]
    bounds = (
        (np.abs(delta[:, :2]) <= 0.12).all(axis=1)
        & (delta[:, 2] >= -0.14)
        & (delta[:, 2] <= 0.05)
    )
    in_bin = bounds & touches["bin"]
    held_clear = touches["right_hand"] & ~touches["table"] & (height > 0.045)
    released = ~touches["right_hand"] & (demo.hand[:, 1] < 0.5) & in_bin
    return {
        "episode": demo.provenance["episode_index"],
        "frames": len(raw),
        "peak_lift_m": float(height.max()),
        "contacts": {key: frame_window(v) for key, v in touches.items()},
        "held_clear": frame_window(held_clear),
        "released_in_bin": frame_window(released),
        "terminal_bin_delta_m": delta[-1].tolist(),
        "terminal_inside_bounds": bool(bounds[-1]),
        "terminal_bin_contact": bool(touches["bin"][-1]),
        "terminal_a3_success": bool(in_bin[-1]),
        "terminal_10_released_in_bin": bool(released[-10:].all()),
        "max_fk_error_m": dict(zip(BODY_NAMES, pos_error.max(axis=0).tolist())),
        "max_fk_error_deg": dict(zip(BODY_NAMES, rot_error.max(axis=0).tolist())),
        "max_scene_keypoint_error_m": dict(
            zip(BODY_NAMES, scene_pos_error.max(axis=0).tolist())
        ),
        "max_dex3_body_position_error_m": float(finger_error.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("data/humano_a3"))
    parser.add_argument("--out", type=Path, help="optional JSON report")
    args = parser.parse_args()
    paths = sorted(
        (args.assets / "train" / "advanced" / TASK / "data").glob(
            "chunk-*/episode_*.parquet"
        )
    )
    if not paths:
        parser.error("No A-3 training Parquets found; run fetch_humano_a3.py first.")
    source = source_skeleton(args.assets)
    episodes = [audit(p, args.assets, source) for p in paths]
    verified = all(
        ep["terminal_a3_success"]
        and ep["held_clear"]["frames"]
        and ep["released_in_bin"]["frames"]
        for ep in episodes
    )
    report = {
        "mode": "recorded_qpos_geometric_replay",
        "verified": verified,
        "episodes": episodes,
    }
    body = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body)
    print(body, end="")
    raise SystemExit(0 if verified else 2)


if __name__ == "__main__":
    main()
