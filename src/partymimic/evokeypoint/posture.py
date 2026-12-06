"""Sagittal-plane diagnostics for the robot as it closes the grasp."""

import numpy as np
from scipy.spatial.transform import Rotation


def sagittal_posture(poses):
    """Positive lean means the body's up axis tilts toward the pelvis heading."""
    pelvis, torso = poses[0], poses[1]
    frames = Rotation.from_quat(poses[:2, 3:], scalar_first=True).as_matrix()
    forward = frames[0, :2, 0]
    forward = forward / max(np.linalg.norm(forward), 1e-9)
    left = np.array([-forward[1], forward[0]])
    angles = np.rad2deg(np.arctan2(frames[:, :2, 2] @ forward, frames[:, 2, 2]))
    lateral = np.rad2deg(np.arctan2(frames[:, :2, 2] @ left, frames[:, 2, 2]))
    midfoot = poses[4:6, :2].mean(axis=0)
    return {
        "pelvis_height_m": float(pelvis[2]),
        "pelvis_forward_of_midfoot_m": float((pelvis[:2] - midfoot) @ forward),
        "pelvis_forward_tilt_deg": float(angles[0]),
        "torso_forward_tilt_deg": float(angles[1]),
        "pelvis_left_tilt_deg": float(lateral[0]),
        "torso_left_tilt_deg": float(lateral[1]),
        "torso_pitch_in_own_heading_deg": float(
            np.rad2deg(np.arctan2(-frames[1, 2, 0], np.linalg.norm(frames[1, :2, 0])))
        ),
        "left_wrist_height_m": float(poses[2, 2]),
        "left_wrist_above_pelvis_m": float(poses[2, 2] - pelvis[2]),
        "left_wrist_forward_of_torso_m": float((poses[2, :2] - torso[:2]) @ forward),
    }


def measured_posture(scene, row):
    actual = sagittal_posture(row["actual"])
    for joint in (
        "waist_roll",
        "waist_pitch",
        "left_hip_pitch",
        "right_hip_pitch",
        "left_knee",
        "right_knee",
    ):
        address = scene.model.joint(joint + "_joint").qposadr.item()
        actual[joint + "_deg"] = float(np.rad2deg(row["qpos"][address]))
    return actual


def grasp_posture(scene, row, target):
    return {
        "measured": measured_posture(scene, row),
        "task_target": sagittal_posture(target),
    }
