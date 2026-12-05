"""Instantiate support-surface and robot placement for the flat A-3 scene."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def sample_layout(seed, start_setback_range=None, table_height_range=None):
    """Sample the two layout axes independently of each other and of skill augmentation."""
    streams = np.random.SeedSequence([seed, 0xA3]).spawn(2)
    values = []
    for limits, stream, default in zip(
        (start_setback_range, table_height_range), streams, (0.0, None), strict=True
    ):
        if limits is None:
            values.append(default)
            continue
        lo, hi = limits
        if not np.isfinite((lo, hi)).all() or lo > hi or lo < 0:
            raise ValueError(
                "Layout ranges must be finite, nonnegative [min, max] pairs"
            )
        values.append(float(np.random.default_rng(stream).uniform(lo, hi)))
    return {"start_setback": values[0], "table_height": values[1]}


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
