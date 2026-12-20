"""HuScale pick-and-place workcell for PartyMimic's 50 Hz G1 and 200 Hz DEX-3."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from mjlab.entity import Entity
from scipy.spatial.transform import Rotation

from partymimic.robot import get_robot

from ..l9.scene import L9Scene
from ..scene import BODY_NAMES, FINGERS, HAND_CLOSED, SIDES, _add_dex3, _numbers

DATA = Path(__file__).resolve().parents[4] / "data"
HUSCALE_DIR = DATA / "huscale" / "release-08b3c35"
ASSET_DIR = DATA / "humano_l9"
BODIES = {
    "source_table": "scene_task2_table",
    "target_table": "b_scene_task2_table",
    "bottle": "scene_pantene_bottle",
    "box": "b_task2_open_box",
}
BOX_BOTTOM = "b_task2_box_bottom"


def _floor_center(source):
    geom = source.find(f"worldbody/body/geom[@name='{BOX_BOTTOM}']")
    return np.fromstring(geom.attrib["pos"], sep=" ")


def _box_bounds(huscale_dir, source):
    metadata = json.loads((huscale_dir / "tasks/task2/metadata.json").read_text())
    record = next(
        obj
        for obj in metadata["scene_graph"]["objects"]
        if obj["name"] == BODIES["box"]
    )
    bounds = record["containment"]
    if bounds["frame"] != "object" or not bounds["open_top"]:
        raise ValueError("Expected T2's open box in object coordinates")
    return np.array([bounds["min"], bounds["max"]]) - _floor_center(source)


def default_anchors(huscale_dir=HUSCALE_DIR):
    """Read the authored layout. The template XML alone has different positions."""
    task = Path(huscale_dir) / "tasks/task2"
    context = json.loads((task / "generated_task.json").read_text())[
        "execution_context"
    ]
    frames = {
        obj["mjcf_body_name"]: obj
        for obj in context["scene_object_pose_contract"]["object_frames"]
    }
    anchors = {}
    for name, original in BODIES.items():
        obj = frames[original]
        pose = np.array(obj["position"] + obj["quaternion_wxyz"], dtype=float)
        if name == "box":
            # HuScale's box frame is at ground level, 84 cm away from its bottom.
            local = _floor_center(ET.parse(task / "scene_room.xml"))
            pose[:3] += Rotation.from_quat(pose[3:], scalar_first=True).apply(local)
        anchors[name] = pose
    return anchors


def _checked_anchors(anchors):
    poses = {}
    for name in BODIES:
        p = np.array(anchors[name], dtype=float)
        if p.shape != (7,) or not np.isfinite(p).all() or np.linalg.norm(p[3:]) < 1e-8:
            raise ValueError(f"Invalid xyz+wxyz pose for {name}")
        p[3:] /= np.linalg.norm(p[3:])
        poses[name] = p
    return poses


def _add_workcell(root, source, huscale_dir, poses):
    assets, world = root.find("asset"), root.find("worldbody")
    for item in source.findall("asset/*"):
        if item.get("name", "").startswith(
            ("room_", "preview_", "scene_mesh_pantene_")
        ):
            if "file" in item.attrib:
                item.set("file", item.get("file").replace("@REPO@", str(huscale_dir)))
            assets.append(item)

    # Preserve the released room and object appearance, with L9's flat support
    # plane and friction at the feet.
    pelvis = world.find("body[@name='pelvis']")
    for light in pelvis.findall("light[@mode='trackcom']"):
        pelvis.remove(light)
    world.extend(source.findall("worldbody/light"))
    for geom in source.findall("worldbody/geom"):
        if geom.get("name") == "floor":
            geom.attrib.update(
                name="ground",
                type="plane",
                pos="0 0 0",
                size="0 0 1",
                friction="1 0.005 0.0001",
            )
        world.append(geom)
    root.append(source.find("visual"))

    # Keep the free bottle, its inertia, three collision cylinders, both tables
    # and the five fixed box panels. Do not import the HuScale robot or pads.
    center = _floor_center(source)
    names = set()
    for name, original in BODIES.items():
        node = source.find(f"worldbody/body[@name='{original}']")
        pose = poses[name]
        node.attrib.update(name=name, pos=_numbers(pose[:3]), quat=_numbers(pose[3:]))
        for geom in node.findall("geom"):
            names.add(geom.attrib["name"])
            if name == "box":
                geom.set(
                    "pos", _numbers(np.fromstring(geom.attrib["pos"], sep=" ") - center)
                )
        if name == "bottle":
            node.find("joint").set("name", "bottle_free")
            for marker in node.findall("site"):
                node.remove(marker)
        world.append(node)
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for pair in source.findall("contact/pair"):
        if pair.get("geom1") in names and pair.get("geom2") in names:
            contact.append(pair)


def _scene_model(robot, poses, asset_dir, huscale_dir):
    spec = Entity(robot.robot_cfg()).spec
    root = ET.fromstring(spec.to_xml())
    root.remove(root.find("keyframe"))
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(Path(spec.modelfiledir) / spec.meshdir / mesh.get("file")))
    root.find("compiler").attrib.pop("meshdir", None)
    _add_dex3(root, asset_dir / "resources")
    source = ET.parse(huscale_dir / "tasks/task2/scene_room.xml")
    box_bounds = _box_bounds(huscale_dir, source)
    _add_workcell(root, source, huscale_dir, poses)

    # Keep the L9 head camera calibration used for the 640x360 VLA observations.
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
        root.find("worldbody"),
        "camera",
        name="overview",
        pos="-5 -5.3 2.7",
        xyaxes="0.51 -0.86 0 0.39 0.23 0.89",
        fovy="43",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # MuJoCo scales the clipping planes by the full room extent. Its
    # default near plane (~34 cm) cuts through the forearms and the bottle.
    m.vis.map.znear = 0.05 / m.stat.extent
    m.vis.map.zfar = 60.0 / m.stat.extent
    m.opt.timestep = 0.005
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 10
    m.opt.noslip_iterations = 2
    return m, box_bounds


class T2Scene:
    """G1 with two scalar hand commands. Anchors are world xyz+wxyz, box at bottom center."""

    # Same control loop and state convention as L9, without L9 task predicates.
    keypoints = L9Scene.keypoints
    anchors = L9Scene.anchors
    snapshot = L9Scene.snapshot
    restore = L9Scene.restore
    step_ctrl = L9Scene.step_ctrl
    _part = L9Scene._part

    def __init__(
        self,
        anchors=None,
        *,
        asset_dir=ASSET_DIR,
        huscale_dir=HUSCALE_DIR,
        hand_closed=HAND_CLOSED,
        hand_friction=None,
    ):
        self.robot = get_robot("g1mj")
        if anchors is None:
            anchors = default_anchors(huscale_dir)
        self.initial_anchors = _checked_anchors(anchors)
        self.model, self.box_bounds = _scene_model(
            self.robot,
            self.initial_anchors,
            Path(asset_dir).resolve(),
            Path(huscale_dir).resolve(),
        )
        m = self.model
        self.data = mj.MjData(m)
        sdk = self.robot.joint_names
        self.q_indices = np.array([m.joint(n).qposadr.item() for n in sdk])
        self.v_indices = np.array([m.joint(n).dofadr.item() for n in sdk])
        self.act_indices = np.array([m.actuator(n).id for n in sdk])
        self.body_ids = np.array([m.body(n).id for n in BODY_NAMES])
        self.root_qadr = m.joint("floating_base_joint").qposadr.item()
        self.root_vadr = m.joint("floating_base_joint").dofadr.item()
        self.bottle_qadr = m.joint("bottle_free").qposadr.item()
        names = [f"{s}_hand_{f}_joint" for s in SIDES for f in FINGERS]
        self.hand_q = np.array([m.joint(n).qposadr.item() for n in names]).reshape(2, 7)
        self.hand_v = np.array([m.joint(n).dofadr.item() for n in names]).reshape(2, 7)
        self.hand_act = np.array([m.actuator(n).id for n in names]).reshape(2, 7)
        self.hand_closed = np.array(hand_closed, dtype=float)
        if self.hand_closed.shape != (2, 7) or not np.isfinite(self.hand_closed).all():
            raise ValueError("Expected a finite 2x7 hand closure profile")
        self.default_q = np.asarray(self.robot.default_joint_pos_list())
        self.scale = np.array([self.robot.action_scale[n] for n in sdk])
        self.geom_part = [self._part(i) for i in range(m.ngeom)]
        self.hand_friction = hand_friction
        if hand_friction is not None:
            if not np.isfinite(hand_friction) or hand_friction <= 0:
                raise ValueError("Expected positive hand friction")
            for i, (part, _) in enumerate(self.geom_part):
                if part == 3:
                    m.geom_friction[i, 0] = hand_friction
        feet = np.array([part == 5 for part, _ in self.geom_part])
        sides = np.array([side for _, side in self.geom_part])
        self.interfoot_pairs = (
            feet[:, None] & feet[None, :] & (sides[:, None] != sides[None, :])
        )
        self.state_spec = mj.mjtState.mjSTATE_INTEGRATION
        mj.mj_forward(m, self.data)

    def set_layout(self, anchors):
        """Update the default poses for subsequent resets without recompiling."""
        self.initial_anchors = _checked_anchors(anchors)
        m = self.model
        for name, p in self.initial_anchors.items():
            body = m.body(name)
            body.pos[:] = p[:3]
            body.quat[:] = p[3:]
        adr = slice(self.bottle_qadr, self.bottle_qadr + 7)
        m.qpos0[adr] = self.initial_anchors["bottle"]
        m.qpos_spring[adr] = m.qpos0[adr]
        mj.mj_setConst(m, self.data)

    def _fingers(self, hands):
        h = np.asarray(hands, dtype=float).reshape(2, 1)
        if not np.isfinite(h).all() or np.any((h < 0) | (h > 1)):
            raise ValueError("Hand closure must lie in [0,1]")
        return self.hand_closed * h

    def reset(
        self, root_pose, joint_pos, hands, root_velocity=None, joint_velocity=None
    ):
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[self.root_qadr : self.root_qadr + 7] = root_pose
        d.qpos[self.q_indices] = joint_pos
        d.qpos[self.hand_q] = self._fingers(hands)
        if root_velocity is not None:
            d.qvel[self.root_vadr : self.root_vadr + 6] = root_velocity
        if joint_velocity is not None:
            d.qvel[self.v_indices] = joint_velocity
        d.ctrl[self.act_indices] = joint_pos
        mj.mj_forward(self.model, d)

    def step(self, action, hands, *, substep_observer=None):
        targets = np.empty(self.model.nu)
        targets[self.act_indices] = self.default_q + self.scale * action
        targets[self.hand_act] = self._fingers(hands)
        self.step_ctrl(targets, substep_observer=substep_observer)
        return targets
