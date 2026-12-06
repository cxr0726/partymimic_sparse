"""Instantiate support-surface and robot placement for the flat A-3 scene."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def sample_layout(
    seed,
    start_setback_range=None,
    table_height_range=None,
    milk_depth_range=None,
    milk_lateral_range=None,
):
    """Draw independently per layout axis; preserve the historical spawn/height streams."""
    ranges = (
        start_setback_range,
        table_height_range,
        milk_depth_range,
        milk_lateral_range,
    )
    streams = np.random.SeedSequence([seed, 0xA3]).spawn(len(ranges))
    values = [0.0, None, 0.0, 0.0]
    for i, (limits, stream) in enumerate(zip(ranges, streams, strict=True)):
        if limits is not None:
            lo, hi = limits
            if not np.isfinite((lo, hi)).all() or lo > hi:
                raise ValueError("Layout ranges need finite, ordered [min, max] pairs")
            if i < 2 and lo < 0:
                raise ValueError("Setback and table height must be nonnegative")
            values[i] = float(np.random.default_rng(stream).uniform(lo, hi))
    layout = {"start_setback": values[0], "table_height": values[1]}
    if milk_depth_range is not None or milk_lateral_range is not None:
        layout["milk_offset_xy"] = values[2:]
    return layout


def place_carton(anchors, source_xy, offset_xy):
    """Set a source-relative displacement in the horizontal table's local XY axes."""
    offset = np.asarray(offset_xy, dtype=float)
    if offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError(
            "milk_offset_xy needs two finite table-frame displacements in metres"
        )
    rotation = Rotation.from_quat(anchors["table"][3:], scalar_first=True)
    anchors["milk"][:2] = np.asarray(source_xy) + rotation.apply([*offset, 0.0])[:2]


def carton_support_margin(table, size, carton, local_corners):
    """Return signed minimum clearance of the carton envelope from the four tabletop edges."""
    carton_rotation = Rotation.from_quat(carton[3:], scalar_first=True)
    world = carton_rotation.apply(local_corners) + carton[:3]
    table_rotation = Rotation.from_quat(table[3:], scalar_first=True)
    footprint = table_rotation.inv().apply(world - table[:3])[:, :2]
    return float((np.asarray(size[:2]) / 2 - abs(footprint)).min())


def place_table(anchors, size, table_height):
    """Move the horizontal tabletop and its supported carton by the same vertical offset."""
    table = anchors["table"]
    top = float(table[2] + size[2] / 2)
    if table_height is None:
        return top, 0.0
    if not np.isfinite(table_height) or table_height <= size[2]:
        raise ValueError(
            "Tabletop height must be finite and leave the tabletop above the floor"
        )
    dz = float(table_height) - top
    table[2] += dz
    anchors["milk"][2] += dz
    return float(table_height), dz


def setback_spawn(root, table, size, setback):
    """Extend the shortest ground-plane segment from the tabletop footprint to the pelvis."""
    if not np.isfinite(setback) or setback < 0:
        raise ValueError("Spawn setback must be finite and nonnegative")
    yaw = Rotation.from_quat(table[3:], scalar_first=True).as_euler("xyz")[2]
    c, s = np.cos(yaw), np.sin(yaw)
    local_to_world = np.array([[c, -s], [s, c]])
    local = local_to_world.T @ (root[:2] - table[:2])
    half = np.asarray(size[:2]) / 2
    outward = local - np.clip(local, -half, half)
    distance = float(np.linalg.norm(outward))
    result = root.copy()
    if setback > 0:
        if distance < 1e-8:
            raise ValueError("A setback needs a start outside the tabletop footprint")
        result[:2] += setback * (local_to_world @ outward) / distance
    return result, distance + float(setback)


def load_spawn_stance(initial, path):
    """Read a donor's physical reset in the active task's XY/yaw frame."""
    from partymimic.g1.g1_constants import G1_JOINT_NAMES

    path = Path(path)
    content = path.read_bytes()
    skill = json.loads(content)
    donor = skill["initial"]
    if (
        initial["joint_names"] != G1_JOINT_NAMES
        or donor["joint_names"] != G1_JOINT_NAMES
    ):
        raise ValueError("Task and spawn stance must use G1 SDK joint names in order")
    reset = {}
    for field, size in (
        ("root_pose", 7),
        ("root_qvel", 6),
        ("joint_pos", 29),
        ("joint_vel", 29),
    ):
        values = np.array(donor[field], dtype=float)
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError(f"Spawn stance needs {size} finite values in {field}")
        reset[field] = values

    root = reset["root_pose"]
    if not np.isclose(np.linalg.norm(root[3:]), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("Spawn stance root_pose needs a unit quaternion")
    task_root = np.asarray(initial["root_pose"])
    root[:2] = task_root[:2]
    yaw_delta = 0.0
    # A same-stance run must preserve the source pose and velocities bit for bit.
    if not np.array_equal(root[3:], task_root[3:]):
        donor_attitude = Rotation.from_quat(root[3:], scalar_first=True)
        task_attitude = Rotation.from_quat(task_root[3:], scalar_first=True)
        yaw_delta = float(
            task_attitude.as_euler("xyz")[2] - donor_attitude.as_euler("xyz")[2]
        )
        if yaw_delta != 0.0:
            spin = Rotation.from_euler("z", yaw_delta)
            root[3:] = (spin * donor_attitude).as_quat(scalar_first=True)
            # MuJoCo's free-joint translation velocity is world-frame; its angular
            # velocity is body-frame and travels unchanged with the donor attitude.
            reset["root_qvel"][:3] = spin.apply(reset["root_qvel"][:3])
    provenance = {
        "path": str(path),
        "sha256": hashlib.sha256(content).hexdigest(),
        "source_task": skill["source"]["task"],
        "source_episode": skill["source"]["episode_index"],
        "yaw_adjustment_rad": yaw_delta,
    }
    return reset, provenance
