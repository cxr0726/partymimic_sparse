import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.height import retarget_table_height
from partymimic.evokeypoint.skill import Reference


class LowReachTest(unittest.TestCase):
    def test_hips_hinge_in_heading_frame_and_passive_wrist_follows_chest(self):
        # Robot faces world +Y. Right wrist follows the milk anchor through pick,
        # then the bin anchor during place. The torso and ankles start grounded
        # by retarget_table_height even though expand_skill moves all six bodies.
        poses = np.zeros((7, 6, 7))
        poses[:, :, 3:] = Rotation.from_euler("z", 90, degrees=True).as_quat(
            scalar_first=True
        )
        poses[:, :, :3] = [
            [0, 0, 0.78],
            [0, 0, 0.84],
            [-0.19, 0.22, 0.92],
            [0.15, 0.37, 0.70],
            [-0.1, 0, 0.07],
            [0.1, 0, 0.07],
        ]
        phases = [
            {"start": 0, "end": 2, "name": "pick", "target_object": "milk"},
            {"start": 2, "end": 4, "name": "transfer", "target_object": "bin"},
            {"start": 4, "end": 6, "name": "place", "target_object": "bin"},
        ]
        dz = -0.35
        poses[:, :, 2] += dz * np.array([1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0])[:, None]
        ref = Reference(
            poses,
            np.zeros((7, 2)),
            {},
            phases,
            np.arange(7) / 50,
            np.ones((7, 2), bool),
        )
        old = retarget_table_height(ref, dz, coordinated=False)
        updated = retarget_table_height(ref, dz)
        np.testing.assert_array_equal(updated.poses[:, 3:], old.poses[:, 3:])
        np.testing.assert_array_equal(updated.poses[4:], old.poses[4:])
        np.testing.assert_array_equal(updated.stance, old.stance)
        before, after = old.poses[0], updated.poses[0]
        self.assertAlmostEqual(before[0, 0], after[0, 0])
        self.assertLess(after[0, 1], before[0, 1])
        self.assertLess(after[0, 2], before[0, 2])
        chest_old = Rotation.from_quat(before[1, 3:], scalar_first=True)
        chest_new = Rotation.from_quat(after[1, 3:], scalar_first=True)
        self.assertGreater(chest_new.apply([0, 0, 1])[1], 0.1)
        for transform, pose in ((chest_old, before), (chest_new, after)):
            relative = transform.inv().apply(pose[2, :3] - pose[1, :3])
            np.testing.assert_allclose(relative, [0.22, 0.19, 0.08], atol=1e-12)

        # Roll is a joint task in the yawed pelvis frame: the fully lowered
        # reach unbends it while the original chest pitch and active wrist survive.
        poses[:, 1, 3:] = (
            chest_old * Rotation.from_euler("ZXY", [15, 19, 8], degrees=True)
        ).as_quat(scalar_first=True)
        lowered = retarget_table_height(ref, dz).poses[0]
        root, chest = Rotation.from_quat(lowered[:2, 3:], scalar_first=True)
        _, roll, pitch = (root.inv() * chest).as_euler("ZXY", degrees=True)
        self.assertAlmostEqual(roll, 0.0, places=8)
        self.assertGreater(pitch, 8.0)
        np.testing.assert_array_equal(lowered[3:], old.poses[0, 3:])
