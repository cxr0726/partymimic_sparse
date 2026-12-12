"""L-9 MuJoCo scene: G1 + Dex3 + low table + free picnic basket (0.35 kg) + free apple (0.10 kg)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from mjlab.entity import Entity
from scipy.spatial.transform import Rotation

from partymimic.robot import get_robot

from ..scene import (
    BODY_NAMES,
    FINGERS,
    HAND_CLOSED,
    HAND_KP,
    SIDES,
    _add_dex3,
    _add_workcell_appearance,
    _numbers,
)

# Official HUMANO L-9 constants from g1_wholebody_long_tasks_teleop.py
L9_OBJECTS = {
    "apple": ("apple/apple_001", 0.10, "0.78 0.18 0.16 1"),
    "basket": ("picnic_basket/picnic_basket_009", 0.35, "0.68 0.50 0.30 1"),
}
BASKET_PLACE_XY = np.array([0.05, 0.02], dtype=float)
BASKET_PLACE_LOCAL_XY = np.array([-0.27, 0.0], dtype=float)
BASKET_PLACE_TOL_M = 0.30
BASKET_STABLE_Z_M = 0.095
BASKET_INSIDE_HALF_EXTENTS = np.array([0.14, 0.11], dtype=float)
BASKET_INSIDE_Z_RANGE = (-0.08, 0.18)
APPLE_HAND_FREE_FORCE_N = 0.05


def apple_center_inside_basket(local):
    """Test the apple center in the basket frame, for one or many poses."""
    return (
        np.all(np.abs(local[..., :2]) <= BASKET_INSIDE_HALF_EXTENTS, axis=-1)
        & (local[..., 2] >= BASKET_INSIDE_Z_RANGE[0])
        & (local[..., 2] <= BASKET_INSIDE_Z_RANGE[1])
    )


def _add_l9_object(root, name, resources, pose):
    uid, mass, color = L9_OBJECTS[name]
    label = uid.split("/")[-1]
    folder = (resources / "objects/rigid" / uid / "original/output_mjcf").resolve()
    geom_tree = ET.parse(folder / f"{label}_usd_collision.xml")
    body = ET.SubElement(
        root.find("worldbody"),
        "body",
        name=name,
        pos=_numbers(pose[:3]),
        quat=_numbers(pose[3:]),
    )
    ET.SubElement(body, "freejoint", name=f"{name}_free")
    meshes = geom_tree.findall("asset/mesh")
    hulls = [m for m in meshes if "usd_collision/" in m.get("file")]
    if not hulls:
        raise ValueError(f"Missing convex collision decomposition for {uid}")
    for mesh in meshes:
        mesh_name = f"{name}_{mesh.get('name')}"
        mesh.set("name", mesh_name)
        mesh.set("file", str(folder / mesh.get("file")))
        root.find("asset").append(mesh)
        if mesh in hulls:
            ET.SubElement(
                body,
                "geom",
                name=f"{name}_convex_{hulls.index(mesh)}",
                type="mesh",
                mesh=mesh_name,
                group="3",
                mass=str(mass / len(hulls)),
                friction="0.8 0.05 0.005",
                condim="4",
                solref="0.005 2",
            )
        else:
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=mesh_name,
                contype="0",
                conaffinity="0",
                group="2",
                mass="0",
                rgba=color,
            )


def _l9_scene_model(robot, resources, anchors, table_size):
    spec = Entity(robot.robot_cfg()).spec
    root = ET.fromstring(spec.to_xml())
    root.remove(root.find("keyframe"))
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(Path(spec.modelfiledir) / spec.meshdir / mesh.get("file")))
    root.find("compiler").attrib.pop("meshdir", None)
    _add_dex3(root, resources)
    _add_workcell_appearance(root)
    for name in ("apple", "basket"):
        _add_l9_object(root, name, resources, anchors[name])
    world = root.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        name="ground",
        type="plane",
        size="0 0 1",
        material="workcell_floor",
        friction="1 0.005 0.0001",
    )
    pose = anchors["table"]
    table = ET.SubElement(
        world, "body", name="table", pos=_numbers(pose[:3]), quat=_numbers(pose[3:])
    )
    ET.SubElement(
        table,
        "geom",
        name="table_geom",
        type="box",
        size=_numbers(np.asarray(table_size) / 2),
        condim="6",
        priority="10",
        friction="2 0.04 0.0005",
        material="workcell_table",
    )
    hand_camera = np.empty(4)
    mj.mju_mulQuat(
        hand_camera,
        np.array([0.91496, 0.0, 0.40355, 0.0]),
        np.array([0.5, 0.5, -0.5, -0.5]),
    )
    ET.SubElement(
        root.find(".//body[@name='torso_link']"),
        "camera",
        name="ego",
        pos="0.05762354 0.01752999 0.4298702",
        quat=_numbers(hand_camera),
        fovy=str(np.rad2deg(2 * np.arctan(180 / 224.06641222710718))),
    )
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos="-2.25 -1.85 1.65",
        xyaxes="0.62 -0.785 0 0.34 0.27 0.90",
        fovy="44",
    )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = 0.005
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10
    model.opt.noslip_iterations = 2
    return model


class L9Scene:
    """Native MuJoCo plant for HUMANO L-9 compatible with Sparse5Controller."""

    def __init__(self, asset_dir, anchors, table_size=(1.25, 0.78999733, 0.1)):
        self.robot = get_robot("g1mj")
        self.table_size = np.asarray(table_size, dtype=float)
        self._set_anchors(anchors)
        self.model = m = _l9_scene_model(
            self.robot,
            Path(asset_dir).resolve() / "resources",
            self.initial_anchors,
            table_size,
        )
        self.data = mj.MjData(m)
        sdk = self.robot.joint_names
        self.q_indices = np.array([m.joint(n).qposadr.item() for n in sdk])
        self.v_indices = np.array([m.joint(n).dofadr.item() for n in sdk])
        self.act_indices = np.array([m.actuator(n).id for n in sdk])
        self.body_ids = np.array([m.body(n).id for n in BODY_NAMES])
        self.root_qadr = m.joint("floating_base_joint").qposadr.item()
        self.root_vadr = m.joint("floating_base_joint").dofadr.item()
        self.apple_qadr = m.joint("apple_free").qposadr.item()
        self.basket_qadr = m.joint("basket_free").qposadr.item()
        names = [[f"{s}_hand_{f}_joint" for f in FINGERS] for s in SIDES]
        self.hand_q = np.array(
            [[m.joint(n).qposadr.item() for n in side] for side in names]
        )
        self.hand_v = np.array(
            [[m.joint(n).dofadr.item() for n in side] for side in names]
        )
        self.hand_act = np.array([[m.actuator(n).id for n in side] for side in names])
        self.default_q = np.asarray(self.robot.default_joint_pos_list())
        self.scale = np.array([self.robot.action_scale[n] for n in sdk])
        self.geom_part = [self._part(i) for i in range(m.ngeom)]
        # Layout changes move the objects but never renumber geoms. Check both
        # orderings so the 200 Hz observer can skip unrelated contact lists.
        feet = np.array([part == 5 for part, _ in self.geom_part])
        sides = np.array([side for _, side in self.geom_part])
        self.interfoot_pairs = feet[:, None] & feet[None, :] & (sides[:, None] != sides[None, :])
        self.state_spec = mj.mjtState.mjSTATE_INTEGRATION
        mj.mj_forward(m, self.data)

    def _set_anchors(self, anchors):
        self.initial_anchors = {
            name: np.asarray(anchors[name], dtype=float).copy()
            for name in ("apple", "basket", "table")
        }
        table = self.initial_anchors["table"]
        self.table_top_z = float(table[2] + self.table_size[2] / 2.0)
        self.table_rot = Rotation.from_quat(table[3:], scalar_first=True).as_matrix()
        self.basket_place_xy = (
            table[:3] + self.table_rot @ np.r_[BASKET_PLACE_LOCAL_XY, 0.0]
        )[:2]

    def set_layout(self, anchors):
        """Set the compiled body's pose constants for the next reset."""
        self._set_anchors(anchors)
        m = self.model
        for name, pose in self.initial_anchors.items():
            body = m.body(name)
            body.pos[:] = pose[:3]
            body.quat[:] = pose[3:]
            mj.mju_normalize4(body.quat)
            if name != "table":
                adr = m.joint(f"{name}_free").qposadr.item()
                free_pose = slice(adr, adr + 7)
                m.qpos0[free_pose] = np.r_[body.pos, body.quat]
                m.qpos_spring[free_pose] = m.qpos0[free_pose]
                m.key_qpos[:, free_pose] = m.qpos0[free_pose]
        mj.mj_setConst(m, self.data)

    def reset(
        self, root_pose, joint_pos, hands, root_velocity=None, joint_velocity=None
    ):
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[self.root_qadr : self.root_qadr + 7] = root_pose
        d.qpos[self.q_indices] = joint_pos
        d.qpos[self.hand_q] = np.asarray(hands).reshape(2, 1) * HAND_CLOSED
        d.qpos[self.apple_qadr : self.apple_qadr + 7] = self.initial_anchors["apple"]
        d.qpos[self.basket_qadr : self.basket_qadr + 7] = self.initial_anchors["basket"]
        if root_velocity is not None:
            d.qvel[self.root_vadr : self.root_vadr + 6] = root_velocity
        if joint_velocity is not None:
            d.qvel[self.v_indices] = joint_velocity
        d.ctrl[self.act_indices] = joint_pos
        mj.mj_forward(self.model, d)

    def keypoints(self):
        return np.column_stack(
            (self.data.xpos[self.body_ids], self.data.xquat[self.body_ids])
        )

    def anchors(self):
        return {
            k: np.concatenate((self.data.body(k).xpos, self.data.body(k).xquat))
            for k in self.initial_anchors
        }

    def snapshot(self):
        state = np.empty(mj.mj_stateSize(self.model, self.state_spec))
        mj.mj_getState(self.model, self.data, state, self.state_spec)
        return state

    def restore(self, snapshot):
        mj.mj_setState(self.model, self.data, snapshot, self.state_spec)
        mj.mj_forward(self.model, self.data)

    def step(self, action, hands, *, substep_observer=None):
        targets = np.empty(self.model.nu)
        targets[self.act_indices] = self.default_q + self.scale * action
        hands = np.asarray(hands, dtype=float).reshape(2, 1)
        if np.any((hands < 0) | (hands > 1)):
            raise ValueError("Hand closure must lie in [0,1]")
        targets[self.hand_act] = HAND_CLOSED * hands
        self.step_ctrl(targets, substep_observer=substep_observer)
        return targets

    def step_ctrl(self, targets, *, substep_observer=None):
        d = self.data
        targets = np.asarray(targets)
        d.ctrl[self.act_indices] = targets[self.act_indices]
        finger_goal = targets[self.hand_act]
        limits = self.model.actuator_ctrlrange[self.hand_act]
        for substep in range(4):
            torque = HAND_KP * (finger_goal - d.qpos[self.hand_q]) - d.qvel[self.hand_v]
            d.ctrl[self.hand_act] = np.clip(torque, limits[..., 0], limits[..., 1])
            mj.mj_step(self.model, d)
            if substep_observer is not None:
                substep_observer(self, substep)
        mj.mj_forward(self.model, d)

    def _part(self, geom):
        body = self.model.body(self.model.geom_bodyid[geom]).name
        if body in self.initial_anchors or body == "world":
            return -1, body
        side = body.split("_")[0]
        if "_hand_" in body or "dex3_palm_collision" in self.model.geom(geom).name:
            return 3, side
        if "wrist" in body:
            return 2, side
        if "elbow" in body or "shoulder" in body:
            return 1, side
        if "ankle" in body:
            return 5, side
        if "torso" in body:
            return 0, side
        return 4, side

    def contacts(self):
        """Measure normal loads (N) for robot channels, basket, and apple."""
        channel_forces = np.zeros(6)
        stats = {
            "forces": channel_forces,
            "foot_ground_N": np.zeros(2),
            "basket_left": 0.0,
            "basket_right": 0.0,
            "basket_table": 0.0,
            "basket_world": 0.0,
            "apple_left": 0.0,
            "apple_right": 0.0,
            "apple_table": 0.0,
            "apple_basket": 0.0,
            "apple_basket_contact": False,
            "robot_table_N": 0.0,
            "unexpected_robot_force": 0.0,
        }
        wrench = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            a, b = self.geom_part[contact.geom1], self.geom_part[contact.geom2]
            mj.mj_contactForce(self.model, self.data, i, wrench)
            normal = max(float(wrench[0]), 0.0)
            if b[0] > a[0]:
                a, b = b, a
            part, side = a
            other, label = b
            if part < 0:
                pair = {side, label}
                if pair == {"apple", "basket"}:
                    stats["apple_basket"] += normal
                    stats["apple_basket_contact"] = True
                elif pair == {"basket", "table"}:
                    stats["basket_table"] += normal
                elif pair == {"basket", "world"}:
                    stats["basket_world"] += normal
                elif pair == {"apple", "table"}:
                    stats["apple_table"] += normal
                continue
            if other < 0:
                channel_forces[part] += normal
                if label == "table":
                    stats["robot_table_N"] += normal
                if label in ("basket", "apple") and part in (2, 3):
                    stats[f"{label}_{side}"] += normal
                    continue
                if label == "world" and part == 5:
                    stats["foot_ground_N"][SIDES.index(side)] += normal
                    continue
            elif part == 3 and other == 3 and side == label:
                continue
            stats["unexpected_robot_force"] += normal
        return stats

    def basket_on_table(self, contacts=None):
        """Official HUMANO L-9 Phase-1 predicate (generalized to randomized table pose)."""
        if contacts is None:
            contacts = self.contacts()
        bpos = self.data.body("basket").xpos
        min_height = self.table_top_z + BASKET_STABLE_Z_M - 0.04
        xy_close = (
            float(np.linalg.norm(bpos[:2] - self.basket_place_xy)) <= BASKET_PLACE_TOL_M
        )
        t_local = self.table_rot.T @ (bpos - self.initial_anchors["table"][:3])
        on_surface = bool(
            abs(float(t_local[0])) <= self.table_size[0] / 2.0 - 0.06
            and abs(float(t_local[1])) <= self.table_size[1] / 2.0 - 0.06
        )
        high_enough = float(bpos[2]) >= min_height
        hand_free = max(contacts["basket_left"], contacts["basket_right"]) <= 0.05
        return bool(xy_close and on_surface and high_enough and hand_free)

    def apple_in_basket(self, contacts=None):
        """Official HUMANO L-9 Phase-2 predicate: apple inside basket frame, contacting it, hand-free."""
        if contacts is None:
            contacts = self.contacts()
        b_body = self.data.body("basket")
        a_pos = self.data.body("apple").xpos
        b_rot = Rotation.from_quat(b_body.xquat, scalar_first=True).as_matrix()
        local = b_rot.T @ (a_pos - b_body.xpos)
        hand_free = max(contacts["apple_left"], contacts["apple_right"]) <= APPLE_HAND_FREE_FORCE_N
        return bool(apple_center_inside_basket(local) and contacts["apple_basket_contact"] and hand_free)
