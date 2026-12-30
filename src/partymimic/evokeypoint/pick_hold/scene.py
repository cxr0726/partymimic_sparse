"""One free object on the L9 tabletop with G1, Dex3 and the L9 ego camera."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from mjlab.entity import Entity
from scipy.spatial.transform import Rotation

from partymimic.robot import get_robot

from ..l9.scene import L9Scene, _add_l9_object
from ..scene import (
    BODY_NAMES,
    FINGERS,
    HAND_CLOSED,
    SIDES,
    _add_dex3,
    _add_object,
    _add_workcell_appearance,
    _numbers,
)
from ..t2.scene import ASSET_DIR, DATA, HUSCALE_DIR, T2Scene

ASSETS = ("apple", "bottle", "can", "milk")
TABLE_SIZE = (1.25, 0.78999733, 0.10)


def _add_bottle(root, pose):
    """Retain T2's Pantene mesh, inertia, three cylinders and tabletop contacts."""
    src = ET.parse(HUSCALE_DIR / "tasks/task2/scene_room.xml")
    for item in src.findall("asset/*"):
        if item.get("name", "").startswith(("scene_mesh_pantene_", "preview_bottle_")):
            if "file" in item.attrib:
                item.set("file", item.get("file").replace("@REPO@", str(HUSCALE_DIR)))
            root.find("asset").append(item)
    body = src.find("worldbody/body[@name='scene_pantene_bottle']")
    body.attrib.update(name="bottle", pos=_numbers(pose[:3]), quat=_numbers(pose[3:]))
    body.find("joint").set("name", "bottle_free")
    for marker in body.findall("site"):
        body.remove(marker)
    root.find("worldbody").append(body)
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for pair in src.findall("contact/pair[@geom2='scene_task2_table_top']"):
        if pair.get("geom1", "").startswith("scene_pantene_bottle_col_"):
            pair.set("geom2", "table_geom")
            contact.append(pair)


def _add_can(root, pose):
    """HuScale obj_071_can. The pilot uses 0.065 scale, 125 g and a fitted cylinder."""
    folder = HUSCALE_DIR / "scene/scene/task10/g1/assets/task_assets"
    obj = folder / "converted/obj_071_can/f62cf7e522262a28/base0.obj"
    texture = folder / "textures/obj_071_can/baseobj_0_f62cf7e522262a28_00_raw.png"
    upright = Rotation.from_euler("x", np.pi / 2)
    scale = 0.065
    with obj.open() as f:
        vertices = [line.split()[1:4] for line in f if line.startswith("v ")]
    vertices = upright.apply(np.asarray(vertices, dtype=float) * scale)
    center = (vertices.min(0) + vertices.max(0)) / 2
    half = np.ptp(vertices, axis=0) / 2
    assets = root.find("asset")
    ET.SubElement(
        assets, "mesh", name="can", file=str(obj), scale=_numbers([scale] * 3)
    )
    ET.SubElement(assets, "texture", name="can", type="2d", file=str(texture))
    ET.SubElement(
        assets, "material", name="can", texture="can", specular="0.2", shininess="0.35"
    )
    pos = pose[:3].copy()
    pos[2] += half[2] + 0.0005
    body = ET.SubElement(
        root.find("worldbody"),
        "body",
        name="can",
        pos=_numbers(pos),
        quat=_numbers(pose[3:]),
    )
    ET.SubElement(body, "freejoint", name="can_free")
    ET.SubElement(
        body,
        "geom",
        name="can_visual",
        type="mesh",
        mesh="can",
        material="can",
        quat=_numbers(upright.as_quat(scalar_first=True)),
        pos=_numbers(-center),
        mass="0",
        group="2",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        body,
        "geom",
        name="can_collision",
        type="cylinder",
        size=_numbers([max(half[:2]), half[2]]),
        mass="0.125",
        group="3",
        friction="0.8 0.05 0.005",
        condim="4",
        solref="0.005 2",
        rgba="0 0 0 0",
    )


def _model(robot, asset, height, xy, yaw):
    spec = Entity(robot.robot_cfg()).spec
    root = ET.fromstring(spec.to_xml())
    root.remove(root.find("keyframe"))
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(Path(spec.modelfiledir) / spec.meshdir / mesh.get("file")))
    root.find("compiler").attrib.pop("meshdir", None)
    _add_dex3(root, ASSET_DIR / "resources")
    _add_workcell_appearance(root)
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
    table = ET.SubElement(
        world, "body", name="table", pos=_numbers([0, 0, height - TABLE_SIZE[2] / 2])
    )
    ET.SubElement(
        table,
        "geom",
        name="table_geom",
        type="box",
        size=_numbers(np.asarray(TABLE_SIZE) / 2),
        condim="6",
        priority="10",
        friction="2 0.04 0.0005",
        material="workcell_table",
    )
    # Use each authored body origin. Leave a small gap for gravity to establish contact.
    pose = np.r_[xy, height, Rotation.from_euler("z", yaw).as_quat(scalar_first=True)]
    if asset == "apple":
        pose[2] += 0.034
        _add_l9_object(root, asset, ASSET_DIR / "resources", pose)
    elif asset == "milk":
        pose[2] += 0.0018  # This frame is at the carton bottom.
        _add_object(root, asset, DATA / "humano_a3/resources", pose)
    elif asset == "bottle":
        pose[2] += 0.126526658
        _add_bottle(root, pose)
    elif asset == "can":
        _add_can(root, pose)

    quat = np.empty(4)
    mj.mju_mulQuat(
        quat, np.array([0.91496, 0, 0.40355, 0]), np.array([0.5, 0.5, -0.5, -0.5])
    )
    ET.SubElement(
        root.find(".//body[@name='torso_link']"),
        "camera",
        name="ego",
        pos="0.05762354 0.01752999 0.4298702",
        quat=_numbers(quat),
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
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.timestep = 0.005
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 10
    m.opt.noslip_iterations = 2
    return m


class SingleScene:
    """One target at world xy and yaw (radians). Height is the tabletop z in metres.

    Reset restores the original drop pose, not a pre-settled or attached object.
    Use reset(root_pose, joint_pos, hands) with xyz+wxyz, SDK29 and two closures.
    """

    keypoints = L9Scene.keypoints
    anchors = L9Scene.anchors
    snapshot = L9Scene.snapshot
    restore = L9Scene.restore
    step_ctrl = L9Scene.step_ctrl
    _part = L9Scene._part
    _fingers = T2Scene._fingers
    reset = T2Scene.reset
    step = T2Scene.step

    def __init__(self, asset, height, xy, yaw=0.0):
        if asset not in ASSETS:
            raise ValueError(f"Unknown asset {asset!r}, expected one of {ASSETS}")
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(yaw):
            raise ValueError("Expected finite world xy and yaw")
        if not np.isfinite(height) or height < TABLE_SIZE[2]:
            raise ValueError("Table top must leave room above ground for the slab")
        self.asset = asset
        self.table_size = np.asarray(TABLE_SIZE)
        self.table_rot = np.eye(3)  # Table-frame position probes use world XY here.
        self.table_top_z = float(height)
        self.robot = get_robot("g1mj")
        self.model = m = _model(self.robot, asset, height, xy, yaw)
        self.data = mj.MjData(m)
        sdk = self.robot.joint_names
        self.q_indices = np.array([m.joint(n).qposadr.item() for n in sdk])
        self.v_indices = np.array([m.joint(n).dofadr.item() for n in sdk])
        self.act_indices = np.array([m.actuator(n).id for n in sdk])
        self.body_ids = np.array([m.body(n).id for n in BODY_NAMES])
        self.root_qadr = m.joint("floating_base_joint").qposadr.item()
        self.root_vadr = m.joint("floating_base_joint").dofadr.item()
        self.object_id = m.body(asset).id
        self.object_qadr = m.joint(f"{asset}_free").qposadr.item()
        self.object_vadr = m.joint(f"{asset}_free").dofadr.item()
        setattr(self, f"{asset}_qadr", self.object_qadr)
        names = [f"{s}_hand_{f}_joint" for s in SIDES for f in FINGERS]
        self.hand_q = np.array([m.joint(n).qposadr.item() for n in names]).reshape(2, 7)
        self.hand_v = np.array([m.joint(n).dofadr.item() for n in names]).reshape(2, 7)
        self.hand_act = np.array([m.actuator(n).id for n in names]).reshape(2, 7)
        self.hand_closed = HAND_CLOSED.copy()
        self.default_q = np.asarray(self.robot.default_joint_pos_list())
        self.scale = np.array([self.robot.action_scale[n] for n in sdk])
        self.initial_anchors = {
            "table": np.r_[m.body("table").pos, m.body("table").quat],
            asset: m.qpos0[self.object_qadr : self.object_qadr + 7].copy(),
        }
        self.geom_part = [self._part(i) for i in range(m.ngeom)]
        feet = np.array([part == 5 for part, _ in self.geom_part])
        sides = np.array([side for _, side in self.geom_part])
        self.interfoot_pairs = (
            feet[:, None] & feet[None, :] & (sides[:, None] != sides[None, :])
        )
        self.state_spec = mj.mjtState.mjSTATE_INTEGRATION
        # Stand clear of the slab by default, even before an explicit robot reset.
        root = np.array([-2.5, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0])
        self.reset(root, self.default_q, [0, 0])
        root[2] += 0.035 - self.keypoints()[4:, 2].min()
        self.reset(root, self.default_q, [0, 0])
