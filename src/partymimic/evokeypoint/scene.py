"""A-3 rigid bodies and original Dex3 fingers in the G1 tracker's native MuJoCo plant."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from mjlab.entity import Entity

from partymimic.robot import get_robot

from .release import ReleaseGeometry

BODY_NAMES = (
    "pelvis",
    "torso_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)
CONTACT_CHANNELS = ("torso", "arms", "wrists", "hands", "base", "feet")
FINGERS = (
    "thumb_0",
    "thumb_1",
    "thumb_2",
    "index_0",
    "index_1",
    "middle_0",
    "middle_1",
)
SIDES = ("left", "right")
# HUMANO A-3's recorded right trigger target in teleop.right_hand_joints and its left mirror.
HAND_CLOSED = np.array(
    [[0, 0.7, 0.7, -1, -1.5, -1, -1.5], [0, -0.7, -0.7, 1, 1.5, 1, 1.5]]
)
HAND_KP = np.array([5.0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5])
OBJECTS = {
    "milk": "Carton_Toy_3C923930_Milk/Carton_Toy_3C923930_Milk_1",
    "bin": "dustbin/dustbin_011",
}


def _numbers(values):
    return " ".join(map(str, values))


def _add_workcell_appearance(root):
    """Match the tabletop, carpet and fixed lighting in A-3 ego footage."""
    assets = root.find("asset")
    texture_dir = Path(__file__).resolve().with_name("textures")
    ET.SubElement(
        assets, "texture", name="carpet", type="2d",
        file=str(texture_dir / "blue_gray_carpet.png"),
    )
    ET.SubElement(
        assets, "material", name="workcell_floor", texture="carpet",
        texrepeat="5 5", texuniform="true", specular="0", shininess="0",
    )
    ET.SubElement(
        assets, "texture", name="table_finish", type="cube",
        file=str(texture_dir / "matte_tan_table.png"),
    )
    ET.SubElement(
        assets, "material", name="workcell_table", texture="table_finish",
        texuniform="true", specular="0.07", shininess="0.12",
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "map", shadowclip="2")
    ET.SubElement(
        visual, "headlight", ambient="0.32 0.32 0.32", diffuse="0.20 0.20 0.20",
        specular="0 0 0",
    )
    # Replace the pelvis-tracking lamp so the floor and table stay evenly lit as G1 walks.
    pelvis = root.find(".//body[@name='pelvis']")
    for light in pelvis.findall("light[@mode='trackcom']"):
        pelvis.remove(light)
    ET.SubElement(
        root.find("worldbody"), "light", name="workcell_light",
        pos="0 0 3.5", dir="0 0.4 -1", directional="true", castshadow="true",
        diffuse="0.66 0.66 0.66", specular="0.17 0.17 0.17",
    )


def _add_dex3(root, resources):
    """Graft the downloaded palm, all seven joints/side and their motors at each wrist."""
    xml = resources / "robots/g1_sonic/g1_29dof_with_hand.xml"
    dex = ET.parse(xml)
    # HUMANO's MuJoCo engine applies this solver profile to named hand meshes
    # after reading the MJCF. The thumb's primitive pad keeps its XML defaults.
    for geom in dex.iter("geom"):
        if "hand" in (geom.get("name") or geom.get("mesh") or ""):
            geom.set("solimp", "0.9 0.99 0.0001 0.5 2")
            geom.set("solref", "0.005 1")
    defaults = root.find("default")
    defaults.append(dex.find(".//default[@class='finger_motor']"))
    assets = root.find("asset")
    ET.SubElement(
        assets, "material", name="dex3_graphite", rgba="0.075 0.078 0.081 1",
        specular="0.24", shininess="0.24",
    )
    for mesh in dex.findall("asset/mesh"):
        if "_hand_" in mesh.get("name"):
            mesh.set("file", str(xml.parent / "meshes" / mesh.get("file")))
            assets.append(mesh)
    for side in SIDES:
        name = f"{side}_wrist_yaw_link"
        wrist = root.find(f".//body[@name='{name}']")
        source_wrist = dex.find(f".//body[@name='{name}']")
        for elem in list(wrist):
            if (
                elem.tag == "inertial"
                or elem.get("name") == f"{side}_hand_collision"
                or elem.get("mesh") == f"{side}_rubber_hand"
            ):
                wrist.remove(elem)
        # HUMANO fuses the palm inertia and fixed palm collision into the wrist-yaw body.
        wrist.insert(0, source_wrist.find("inertial"))
        for elem in list(source_wrist):
            if elem.tag == "body" or elem.get("mesh") == f"{side}_hand_palm_link":
                if elem.get("mesh") and elem.get("contype") != "0":
                    elem.set("name", f"{side}_dex3_palm_collision")
                # Paint the palm and fingers, including the visible thumb pad.
                for geom in elem.iter("geom"):
                    geom.attrib.pop("rgba", None)
                    geom.set("material", "dex3_graphite")
                wrist.append(elem)
        for motor in dex.findall("actuator/motor"):
            if motor.get("joint").startswith(f"{side}_hand_"):
                root.find("actuator").append(motor)


def _add_object(root, name, resources, pose):
    uid = OBJECTS[name]
    label = uid.split("/")[-1]
    folder = resources / "objects/rigid" / uid / "original/output_mjcf"
    geom_tree = ET.parse(folder / f"{label}_usd_collision.xml")
    body = ET.SubElement(
        root.find("worldbody"),
        "body",
        name=name,
        pos=_numbers(pose[:3]),
        quat=_numbers(pose[3:]),
    )
    if name == "milk":
        ET.SubElement(body, "freejoint", name="milk_free")
    meshes = geom_tree.findall("asset/mesh")
    hulls = [m for m in meshes if "usd_collision/" in m.get("file")]
    if not hulls:
        raise ValueError(f"Missing convex collision decomposition for {uid}")
    for mesh in meshes:
        mesh_name = mesh.get("name")
        mesh.set("file", str(folder / mesh.get("file")))
        root.find("asset").append(mesh)
        if mesh in hulls:
            # HUMANO MujocoSimulator._build_object overrides the standalone XML defaults.
            mass = 0.1 if name == "milk" else 10.0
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
            color = "0.92 0.80 0.62 1" if name == "milk" else "0.26 0.46 0.54 1"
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


def _scene_model(robot, resources, anchors, table_size):
    spec = Entity(robot.robot_cfg()).spec
    root = ET.fromstring(spec.to_xml())
    root.remove(
        root.find("keyframe")
    )  # old keyframe has 29 DoFs without fingers or milk
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(Path(spec.modelfiledir) / spec.meshdir / mesh.get("file")))
    root.find("compiler").attrib.pop("meshdir", None)
    _add_dex3(root, resources)
    _add_workcell_appearance(root)
    for name in OBJECTS:
        _add_object(root, name, resources, anchors[name])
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
    # Left eye at the identity camera offset in HUMANO's calibrated head-stereo rig.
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
        pos="1.65 -2.35 1.75",
        xyaxes="0.746 0.666 0 -0.217 0.244 0.945",
        fovy="42",
    )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Four source-rate 5 ms physics steps for each 50 Hz tracker command. Elliptic
    # contacts and noslip are HUMANO's settings for dexterous grasp simulation.
    model.opt.timestep = 0.005
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10
    model.opt.noslip_iterations = 2
    return model


class A3Scene:
    def __init__(self, asset_dir, anchors, table_size=(1.25, 0.78999733, 0.1)):
        self.robot = get_robot("g1mj")
        self.initial_anchors = {
            k: np.asarray(anchors[k], dtype=float).copy()
            for k in ("milk", "bin", "table")
        }
        self.model = m = _scene_model(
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
        self.milk_qadr = m.joint("milk_free").qposadr.item()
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
        self.state_spec = mj.mjtState.mjSTATE_INTEGRATION
        mj.mj_forward(m, self.data)
        self.release_geometry = ReleaseGeometry(self)

    def reset(
        self, root_pose, joint_pos, hands, root_velocity=None, joint_velocity=None
    ):
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[self.root_qadr : self.root_qadr + 7] = root_pose
        d.qpos[self.q_indices] = joint_pos
        d.qpos[self.hand_q] = np.asarray(hands).reshape(2, 1) * HAND_CLOSED
        d.qpos[self.milk_qadr : self.milk_qadr + 7] = self.initial_anchors["milk"]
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
        """Apply a 20 ms position target packet, in compiled actuator order."""
        d = self.data
        targets = np.asarray(targets)
        if np.shape(targets) != (self.model.nu,) or not np.isfinite(targets).all():
            raise ValueError("Expected one finite target per actuator")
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
        """Normal loads (N) at this state; six robot channels only count external contacts."""
        channel_forces = np.zeros(6)
        geometry = self.release_geometry
        milk = self.data.body("milk")
        center = milk.xpos + milk.xmat.reshape(3, 3) @ geometry.carton_center
        stats = {
            "forces": channel_forces,
            "foot_ground_N": np.zeros(2),
            "milk_left": 0.0,
            "milk_right": 0.0,
            "milk_table": 0.0,
            "robot_table_N": 0.0,
            "milk_bin": 0.0,
            "bin_interior_load_N": 0.0,
            "centers_inside_bin": geometry.contains_center(center)
            and geometry.contains_center(milk.xipos),
            "center_depth_m": float(geometry.rim_z - center[2]),
            "com_depth_m": float(geometry.rim_z - milk.xipos[2]),
            "milk_left_slip_mps": 0.0,
            "milk_right_slip_mps": 0.0,
            "unexpected_robot_force": 0.0,
            "max_unexpected_penetration": 0.0,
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
                if side == "milk" and label in ("bin", "table"):
                    stats["milk_" + label] += normal
                elif label == "milk" and side in ("bin", "table"):
                    stats["milk_" + side] += normal
                if {side, label} == {"milk", "bin"} and normal > 0:
                    # Both are object geoms, so their order above is still
                    # MuJoCo's geom1 -> geom2 contact-normal direction.
                    normal_on_carton = (
                        contact.frame[:3] if side == "bin" else -contact.frame[:3]
                    )
                    if geometry.supports_from_inside(
                        contact.pos, normal_on_carton, center[2]
                    ):
                        stats["bin_interior_load_N"] += normal
                continue
            if other < 0:
                channel_forces[part] += normal
                if label == "table":
                    stats["robot_table_N"] += normal
                if label == "milk" and part == 3:
                    stats["milk_" + side] += normal
                    if normal > 0:
                        # Contact tangents are rows 1 and 2 of MuJoCo's world-space frame.
                        jac1 = np.empty((3, self.model.nv))
                        jac2 = np.empty_like(jac1)
                        for jac, geom in ((jac1, contact.geom1), (jac2, contact.geom2)):
                            mj.mj_jac(
                                self.model,
                                self.data,
                                jac,
                                None,
                                contact.pos,
                                self.model.geom_bodyid[geom],
                            )
                        velocity = (jac1 - jac2) @ self.data.qvel
                        speed = np.linalg.norm(
                            contact.frame.reshape(3, 3)[1:] @ velocity
                        )
                        stats[f"milk_{side}_slip_mps"] += normal * speed
                    continue
                if label == "world" and part == 5:
                    stats["foot_ground_N"][SIDES.index(side)] += normal
                    continue
            elif part == 3 and other == 3 and side == label:
                continue  # intended contact between fingers of the same closing hand
            stats["unexpected_robot_force"] += normal
            stats["max_unexpected_penetration"] = max(
                stats["max_unexpected_penetration"], -float(contact.dist)
            )
        for side in SIDES:
            force = stats[f"milk_{side}"]
            if force > 0:
                stats[f"milk_{side}_slip_mps"] /= force
        return stats

    def in_bin_bounds(self):
        delta = self.data.body("milk").xpos - self.data.body("bin").xpos
        return bool(np.all(np.abs(delta[:2]) <= 0.12) and -0.14 <= delta[2] <= 0.05)

    def in_bin(self):
        if not self.in_bin_bounds():
            return False
        # HUMANO queries presence of a collision, regardless of contact normal load.
        return any(
            {self.geom_part[c.geom1][1], self.geom_part[c.geom2][1]} == {"milk", "bin"}
            for c in self.data.contact
        )
