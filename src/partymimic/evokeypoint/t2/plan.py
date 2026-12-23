"""T2 standing reset, shared convention with the collection branch."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..walking import _yaw


def heading(angle):
    return Rotation.from_euler("z", angle)


def reset_robot(scene, spawn):
    """Keep the demo spawn XY and yaw. Plant the G1's feet in its own standing pose."""
    root = np.r_[spawn[:2], 0.78, heading(_yaw(spawn)).as_quat(scalar_first=True)]
    joints = scene.default_q.copy()
    for side, sign in (("left", 1), ("right", -1)):
        for name, value in (
            ("shoulder_roll", sign * 0.24),
            ("shoulder_pitch", 0.07),
            ("elbow", 0.2),
        ):
            joints[scene.robot.joint_names.index(f"{side}_{name}_joint")] = value
    scene.reset(root, joints, [0, 0])
    root[2] += 0.035 - scene.keypoints()[4:, 2].min()
    scene.reset(root, joints, [0, 0])
