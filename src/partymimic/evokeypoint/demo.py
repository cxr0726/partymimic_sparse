"""Offline-only reader for the released A-3 Dex3 Parquet training split."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from partymimic.g1mj.g1mj_constants import SPEC
from partymimic.motion import sparse5_bodies

TASK = "G1WholebodyTableMilkToTrashCanTeleop"


@dataclass
class Demo:
    poses: np.ndarray
    milk: np.ndarray
    hand: np.ndarray
    initial: dict
    provenance: dict
    contact_forces: np.ndarray  # reconstructed L/R hand, table, bin normal loads (N)


def _pose(actor):
    return actor["pose"]["position"] + actor["pose"]["quaternion"]


def _validate_quaternions(poses, label):
    if not np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-4):
        raise ValueError(f"Invalid quaternion in {label}")


def _source_model(resources, anchors, table_size):
    """Keep the source skeleton and Dex3 contacts, using the released A-3 convex meshes."""
    from .scene import _add_object

    robot_xml = resources / "robots/g1_sonic/g1_29dof_with_hand.xml"
    root = ET.parse(robot_xml).getroot()
    # Source arm, wrist and finger frames/inertials all survive. Only meshes
    # for the original hands were downloaded; unavailable torso/leg meshes
    # are unnecessary for offline FK and hand/prop contact reconstruction.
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
    # The original XML declares two worldbody blocks. Merge them before
    # appending props so the recorded robot-first qpos order survives.
    world = root.find("worldbody")
    for other in root.findall("worldbody")[1:]:
        world.extend(list(other))
        root.remove(other)
    for name in ("milk", "bin"):
        _add_object(root, name, resources, anchors[name])
    world = root.find("worldbody")
    table = ET.SubElement(
        world,
        "body",
        name="table",
        pos=" ".join(map(str, anchors["table"][:3])),
        quat=" ".join(map(str, anchors["table"][3:])),
    )
    ET.SubElement(
        table,
        "geom",
        name="table_surface",
        type="box",
        size=" ".join(map(str, np.asarray(table_size) / 2)),
        friction="2 0.04 0.0005",
        condim="6",
        priority="10",
    )
    ET.SubElement(world, "geom", type="plane", size="0 0 1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = 0.005
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10
    model.opt.noslip_iterations = 2
    return model


def _force_channels(model):
    channels = np.full(model.ngeom, -1, dtype=int)
    for geom in range(model.ngeom):
        body = model.body(model.geom_bodyid[geom]).name
        mesh = (
            model.mesh(model.geom_dataid[geom]).name
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
            else ""
        )
        if "_hand_" in body or "_hand_" in mesh:
            channels[geom] = 0 if body.startswith("left_") else 1
        elif body in ("table", "bin", "milk"):
            channels[geom] = {"table": 2, "bin": 3, "milk": 4}[body]
    return channels


def load_demo(path: Path) -> Demo:
    import pyarrow.parquet as pq

    path = Path(path)
    root = path.parents[2]
    if (
        root.name != TASK
        or root.parent.name != "advanced"
        or root.parent.parent.name != "train"
    ):
        raise ValueError(
            f"Expected train/advanced/{TASK}/data/chunk-*/episode_*.parquet"
        )
    info = json.loads((root / "meta/info.json").read_text())
    if info["fps"] != 50:
        raise ValueError(f"Unsupported demonstration frame rate {info['fps']}")
    table = pq.read_table(
        path,
        columns=[
            "sim.qpos",
            "sim.nq",
            "sim.qvel",
            "sim.ctrl",
            "sim.nv",
            "sim.nu",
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
    if (
        n < 3
        or n != record["length"]
        or not np.all(table["episode_index"].to_numpy() == episode)
    ):
        raise ValueError("Parquet and metadata episode IDs or lengths disagree")
    if not np.array_equal(
        table["frame_index"].to_numpy(), np.arange(n)
    ) or not np.allclose(table["timestamp"].to_numpy(), np.arange(n) / 50, atol=5e-6):
        raise ValueError(
            "Expected contiguous recorded frames on the LeRobot 50 Hz clock"
        )
    if set(table["hand_type"].to_pylist()) != {"dex3"} or not np.all(
        table["sim.nq"].to_numpy() == 57
    ):
        raise ValueError(
            "A-3 adapter expects a 50-qpos Dex3 G1 and one free rigid object"
        )

    config = json.loads(record["environment_config"])
    if config["uid"] != "g1_wholebody_table_milk_to_trash_can_teleop":
        raise ValueError(f"Wrong task {config['uid']}")
    actors = config["layout"]["actors"]
    qpos = vec("sim.qpos")[:, :57]
    robot = vec("sim.robot_qpos")
    qvel = vec("sim.robot_qvel")
    obs = vec("observation.state")
    joint_pos = np.column_stack((obs[:, :22], obs[:, 29:36]))
    if not (
        np.allclose(qpos[:, :50], robot)
        and np.allclose(joint_pos, np.c_[robot[:, 7:29], robot[:, 36:43]], atol=2e-6)
    ):
        raise ValueError("Source freejoint / G1 named-body joint order mismatch")
    milk = qpos[:, 50:57]
    _validate_quaternions(milk, "milk")
    _validate_quaternions(robot[:, :7], "pelvis")
    # The metadata is a terminal layout. Some exports stop after the last
    # 50 Hz state; use this check only to validate the freejoint assignment.
    if np.linalg.norm(milk[-1, :3] - np.asarray(_pose(actors["target"]))[:3]) > 0.15:
        raise ValueError("Milk freejoint and terminal environment layout disagree")

    anchors = {
        "milk": milk[0].tolist(),
        "bin": _pose(actors["container"]),
        "table": _pose(actors["table"]),
    }
    model = _source_model(
        (root.parents[2] / "resources").resolve(), anchors, actors["table"]["size"]
    )
    data = mujoco.MjData(model)
    ids = [
        model.body(SPEC.tracked_bodies[i]).id
        for i in sparse5_bodies(SPEC.tracked_bodies)
    ]
    joints = [model.jnt_qposadr[model.joint(j).id] for j in SPEC.joint_names]
    if (
        model.nq != 57
        or model.joint("milk_free").qposadr.item() != 50
        or not np.allclose(robot[:, joints], joint_pos, atol=2e-6)
        or not np.all(table["sim.nv"].to_numpy() == model.nv)
        or not np.all(table["sim.nu"].to_numpy() == model.nu)
    ):
        raise ValueError("Source MJCF and recorded joint/actuator dimensions disagree")
    poses = np.empty((n, len(ids), 7))
    loads = np.zeros((n, 4))
    velocities, ctrl = vec("sim.qvel")[:, : model.nv], vec("sim.ctrl")[:, : model.nu]
    channels = _force_channels(model)
    wrench = np.empty(6)
    for i in range(n):
        data.qpos[:] = qpos[i]
        data.qvel[:] = velocities[i]
        data.ctrl[:] = ctrl[i]
        mujoco.mj_forward(model, data)
        poses[i] = np.c_[data.xpos[ids], data.xquat[ids]]
        for j, contact in enumerate(data.contact):
            a, b = channels[contact.geom1], channels[contact.geom2]
            if max(a, b) == 4 and 0 <= min(a, b) < 4:
                mujoco.mj_contactForce(model, data, j, wrench)
                loads[i, min(a, b)] += max(0.0, wrench[0])

    targets = np.stack(
        (vec("teleop.left_hand_joints"), vec("teleop.right_hand_joints")), axis=1
    )
    # A-3 encodes an open/closed synergy exactly. Signs differ by joint, so
    # averaging signed angles is incorrect. Verify that a scalar reconstructs it.
    strength = np.linalg.norm(targets, axis=-1)
    closed = targets[strength.argmax(axis=0), np.arange(2)]
    hand = np.divide(
        strength,
        strength.max(axis=0),
        out=np.zeros_like(strength),
        where=strength.max(axis=0) > 1e-5,
    )
    if not np.allclose(hand[..., None] * closed, targets, atol=1e-4):
        raise ValueError(
            "This episode cannot be represented by two scalar hand synergies"
        )
    initial = {
        "root_pose": robot[0, :7].tolist(),
        "joint_names": list(SPEC.joint_names),
        "joint_pos": joint_pos[0].tolist(),
        "root_qvel": qvel[0, :6].tolist(),
        "joint_vel": np.r_[qvel[0, 6:28], qvel[0, 35:42]].tolist(),
        "hand": hand[0].tolist(),
        "closed_hand_targets": closed.tolist(),
        "anchors": anchors,
        "scene": {
            "table_size": actors["table"]["size"],
            "milk_asset": actors["target"]["uid"],
            "bin_asset": actors["container"]["uid"],
        },
    }
    source = {
        "dataset": "Symbiosis-Robotics/HUMANO",
        "split": "train",
        "suite": "advanced",
        "task": TASK,
        "episode_index": episode,
        "frames": n,
        "instruction": record["tasks"][0],
    }
    return Demo(poses, milk, hand, initial, source, loads)
