"""One-dimensional command windows and archived L-9 feedback references."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from partymimic.motion import CONTROL_DT


class OnlineReference(NamedTuple):
    cmd0: np.ndarray
    witness0: np.ndarray
    nav_vel: np.ndarray
    hand: np.ndarray
    metadata: dict
    teacher_windows: np.ndarray | None = None
    teacher_indices: np.ndarray | None = None


def sliding_indices(length, future=10):
    """Use one continuous timeline and repeat its final pose at the episode end."""
    if length < 1 or future < 0:
        raise ValueError("Expected a nonempty sequence and a nonnegative lookahead")
    return np.minimum(np.arange(length)[:, None] + np.arange(future + 1), length - 1)


def _array(values, shape, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(
            f"Expected finite {name} with shape {shape}, got {array.shape}"
        )
    return array


def _poses(values):
    poses = np.asarray(values, dtype=np.float64)
    if poses.ndim != 3 or not len(poses):
        raise ValueError("Expected a nonempty (T, 6, 7) pose sequence")
    return _array(poses, (len(poses), 6, 7), "poses")


def sliding_windows(cmd, future=10):
    """Return the exact controller windows from a single six-keypoint sequence."""
    poses = _poses(cmd)
    return poses[sliding_indices(len(poses), future)]


def integrate_navigation(cmd0, witness0, nav_vel):
    """Integrate world XY velocity up to (but excluding) each row's control tick."""
    poses = _poses(cmd0).copy()
    witness = _array(witness0, (len(poses), 36), "FK witnesses").copy()
    velocity = _array(nav_vel, (len(poses), 2), "world XY navigation velocity")
    shift = np.zeros((len(poses), 2))
    np.cumsum(CONTROL_DT * velocity[:-1], axis=0, out=shift[1:])
    # One rigid XY translation preserves the FK witness for all six bodies.
    poses[:, :, :2] += shift[:, None, :]
    witness[:, :2] += shift
    return poses, witness, shift


def chunked_navigation_windows(
    cmd0, witness0, nav_vel, *, horizon=50, execute=15, future=10
):
    """Reset the XY integral at each chunk origin and retain unexecuted lookahead."""
    if execute < 1 or future < 0 or horizon < execute + future:
        raise ValueError("A chunk must cover its executed ticks and all lookahead")
    poses = _poses(cmd0)
    length = len(poses)
    witness = _array(witness0, (length, 36), "FK witnesses")
    velocity = _array(nav_vel, (length, 2), "world XY navigation velocity")
    packets = np.empty((length, future + 1, 6, 7))
    witnesses = np.empty((length, future + 1, 36))
    for start in range(0, length, execute):
        chunk = slice(start, min(start + horizon, length))
        local_poses, local_witness, _ = integrate_navigation(
            poses[chunk], witness[chunk], velocity[chunk]
        )
        span = slice(start, start + execute)
        indices = sliding_indices(len(local_poses), future)[:execute]
        packets[span] = local_poses[indices]
        witnesses[span] = local_witness[indices]
    return packets, witnesses


def _teacher_packets(length, windows, indices):
    if windows is None and indices is None:
        return {}
    packets = _array(windows, (length, 11, 6, 7), "teacher windows")
    frame_ids = np.asarray(indices)
    timeline = sliding_indices(length)
    if (
        frame_ids.shape != timeline.shape
        or not np.issubdtype(frame_ids.dtype, np.integer)
        or not np.array_equal(frame_ids[:, 0], timeline[:, 0])
        or np.any(frame_ids < timeline[:, :1])
        or np.any(frame_ids > timeline)
        or np.any(np.diff(frame_ids, axis=1) < 0)
    ):
        raise ValueError("Expected valid teacher indices for each 11-frame packet")
    return {"teacher_windows": packets, "teacher_indices": frame_ids}


def save_online_reference(
    path,
    cmd0,
    witness0,
    nav_vel,
    hand,
    metadata,
    *,
    teacher_windows=None,
    teacher_indices=None,
):
    """Atomically save the selected online rollout's inputs for independent replay."""
    path = Path(path)
    poses = _poses(cmd0)
    length = len(poses)
    witness = _array(witness0, (length, 36), "FK witnesses")
    velocity = _array(nav_vel, (length, 2), "world XY navigation velocity")
    hands = _array(hand, (length, 2), "hand commands")
    teacher = _teacher_packets(length, teacher_windows, teacher_indices)
    if teacher and not np.array_equal(teacher["teacher_windows"][:, 0], poses):
        raise ValueError("Teacher current frames differ from the archived command")
    if not isinstance(metadata, dict):
        raise TypeError("Expected a metadata object")
    payload = json.dumps(metadata, sort_keys=True, allow_nan=False)
    with TemporaryDirectory(dir=path.parent) as staging:
        archive = Path(staging) / "reference.npz"
        np.savez_compressed(
            archive,
            version=2 if teacher else 1,
            cmd0=poses,
            witness0=witness,
            nav_vel=velocity,
            hand=hands,
            metadata=payload,
            **teacher,
        )
        archive.replace(path)


def load_online_reference(path):
    """Read a versioned, pickle-free reference archive and validate its frame clock."""
    with np.load(path, allow_pickle=False) as archive:
        version = archive["version"].item()
        if version not in (1, 2):
            raise ValueError("Unsupported online reference archive version")
        metadata = json.loads(archive["metadata"].item())
        if not isinstance(metadata, dict):
            raise TypeError("Expected a metadata object")
        poses = _poses(archive["cmd0"])
        length = len(poses)
        teacher = (
            _teacher_packets(
                length, archive["teacher_windows"], archive["teacher_indices"]
            )
            if version == 2
            else {}
        )
        if teacher and not np.array_equal(teacher["teacher_windows"][:, 0], poses):
            raise ValueError("Teacher current frames differ from the archived command")
        return OnlineReference(
            poses,
            _array(archive["witness0"], (length, 36), "FK witnesses"),
            _array(archive["nav_vel"], (length, 2), "world XY navigation velocity"),
            _array(archive["hand"], (length, 2), "hand commands"),
            metadata,
            **teacher,
        )
