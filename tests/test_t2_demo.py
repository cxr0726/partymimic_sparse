"""HuScale T2 source validation and event-driven keyframe extraction."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from partymimic.evokeypoint.skill import compose
from partymimic.evokeypoint.t2.demo import (
    DEFAULT_ATTEMPT,
    _frames,
    extract_skill,
    load_skill,
)


def _recording():
    poses = np.zeros((60, 6, 7))
    poses[:, :, 3] = 1
    poses[5:16, 3, 0] = np.linspace(-0.12, 0, 11)
    hand = np.zeros((60, 2))
    hand[15:45, 1] = 1
    hand[15:18, 1] = [0.55, 0.7, 0.9]
    bottle = np.zeros((60, 7))
    bottle[19:46, 2] = 0.1
    bottle[38, 2] = 0.2
    stage = np.full(60, "ik", dtype="U32")
    stage[:6] = "approach_sonic"
    stage[23:34] = "transport_sonic"
    stage[54:] = "final_default_pose_return"
    return poses, bottle, hand, stage


class T2DemoTest(unittest.TestCase):
    def test_keyframes_ignore_navigation_duration_and_final_hold(self):
        sample = _recording()
        expected = {
            "dock": 5,
            "pregrasp": 10,
            "grasp": 15,
            "closed": 18,
            "lift": 22,
            "carry": 33,
            "preplace": 38,
            "release": 45,
            "withdraw": 53,
        }
        self.assertEqual(_frames(*sample), expected)
        longer = np.r_[0:29, np.full(500, 28), 29:60]
        self.assertEqual(
            _frames(*(a[longer] for a in sample)),
            {k: i + (500 if i > 28 else 0) for k, i in expected.items()},
        )

    def test_rejects_no_lift_missing_release_and_unstable_station(self):
        poses, bottle, hand, stage = _recording()
        with self.assertRaisesRegex(ValueError, "lift"):
            _frames(poses, np.zeros_like(bottle), hand, stage)
        with self.assertRaisesRegex(ValueError, "release"):
            _frames(poses, bottle, np.zeros_like(hand), stage)
        poses[23:34, 5, 2] = 0.1
        with self.assertRaisesRegex(ValueError, "double support"):
            _frames(poses, bottle, hand, stage)

    def test_requires_physical_success_even_when_batch_marks_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            (attempt / "batch_attempt.json").write_text(
                json.dumps(
                    {
                        "status": "verified_success",
                        "evidence": {"physical_success": {"passed": False}},
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "physical verification"):
                extract_skill(attempt)

    @unittest.skipUnless(DEFAULT_ATTEMPT.is_dir(), "requires the official T2 rollout")
    def test_roundtrip_measured_poses_and_named_joint_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skill.json"
            skill = extract_skill(out_json=path)
            self.assertEqual(skill, load_skill(path))
            changed = json.loads(path.read_text())
            changed["joint_names"].reverse()
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "order"):
                load_skill(path)
        self.assertAlmostEqual(skill["anchors"]["box"][2], 0.756)
        self.assertEqual(len(skill["keyframes"]), 9)
        with np.load(DEFAULT_ATTEMPT / "actual_replay.npz") as data:
            qpos = data["qpos"]
        for k in skill["keyframes"].values():
            self.assertEqual(len(k["joints"]), 29)
            poses = compose(skill["anchors"][k["anchor"]], k["relative_poses"])
            np.testing.assert_allclose(poses, k["poses"], atol=2e-7)
            np.testing.assert_allclose(poses[0], qpos[k["frame"], :7], atol=2e-7)
            np.testing.assert_array_equal(k["bottle"], qpos[k["frame"], -7:])

    @unittest.skipUnless(DEFAULT_ATTEMPT.is_dir(), "requires the official T2 rollout")
    def test_does_not_shift_replay_to_drop_first_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            for name in ("runtime", "rollout", "batch_attempt.json"):
                (attempt / name).symlink_to((DEFAULT_ATTEMPT / name).resolve())
            with np.load(DEFAULT_ATTEMPT / "actual_replay.npz") as data:
                np.savez(
                    attempt / "actual_replay.npz",
                    qpos=data["qpos"][1:],
                    stage=data["stage"],
                    sim_time=data["sim_time"],
                )
            with self.assertRaisesRegex(ValueError, "misaligned"):
                extract_skill(attempt)
