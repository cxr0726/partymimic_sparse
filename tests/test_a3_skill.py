import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from partymimic.evokeypoint.skill import compose, expand_skill, extract_skill, inverse


def make_demo():
    n = 120
    time = np.arange(n)
    poses = np.zeros((n, 6, 7))
    poses[..., 3] = 1
    poses[:, :, 2] = [0.78, 1.0, 0.62, 0.62, 0.08, 0.08]
    poses[:, 3, 0] = np.interp(time, [0, 32, 65, 119], [-0.5, 0.0, 0.3, 0.5])
    milk = np.tile([0.0, 0.0, 0.65, 1.0, 0.0, 0.0, 0.0], (n, 1))
    milk[:, 2] += np.interp(time, [0, 36, 49, 95, 119], [0, 0, 0.1, 0.1, -0.35])
    milk[:, 0] = np.interp(time, [0, 48, 85, 119], [0.0, 0.0, 0.5, 0.5])
    hand = np.zeros((n, 2))
    hand[35:98, 1] = 1
    forces = np.zeros((n, 4))
    forces[35:98, 1] = 2.0
    forces[:38, 2] = 1.0
    anchors = {"milk": milk[0].tolist(), "bin": [0.5, 0.0, 0.32, 1.0, 0.0, 0.0, 0.0]}
    return SimpleNamespace(
        poses=poses,
        milk=milk,
        hand=hand,
        contact_forces=forces,
        initial={"anchors": anchors},
        provenance={},
    )


class A3SkillTest(unittest.TestCase):
    def test_object_frames_hand_edges_and_transfer(self):
        demo = make_demo()
        skill = extract_skill(demo, recorded_approach=True)
        baseline = expand_skill(skill)
        self.assertEqual(len(baseline.time), len(demo.hand))
        np.testing.assert_array_equal(baseline.hand, demo.hand)
        self.assertIn("contact_close", baseline.events[35])
        self.assertIn("release", baseline.events[98])
        np.testing.assert_allclose(baseline.poses[35], demo.poses[35], atol=1e-8)

        anchors = {
            name: np.array(pose) for name, pose in skill["initial"]["anchors"].items()
        }
        anchors["milk"][:2] += [0.03, 0.02]
        anchors["bin"][:2] += [-0.012, 0.017]
        ref = expand_skill(skill, anchors)
        np.testing.assert_allclose(ref.poses[0], baseline.poses[0], atol=1e-8)
        for i, name in ((35, "milk"), (98, "bin")):
            np.testing.assert_allclose(
                compose(inverse(anchors[name]), ref.poses[i]),
                compose(inverse(skill["initial"]["anchors"][name]), baseline.poses[i]),
                atol=1e-8,
            )
        augmented = expand_skill(skill, anchors, seed=42)
        for label, index in [("contact_close", 35), ("release", 98)]:
            locked = next(
                t for t, events in augmented.events.items() if label in events
            )
            np.testing.assert_allclose(
                augmented.poses[locked], ref.poses[index], atol=1e-8
            )
        np.testing.assert_array_equal(
            augmented.poses, expand_skill(skill, anchors, seed=42).poses
        )

    def test_antipodal_quaternion_signs(self):
        demo = make_demo()
        angle = np.linspace(np.deg2rad(160), np.deg2rad(200), len(demo.poses))
        demo.poses[:, 3, 3] = np.cos(angle / 2)
        demo.poses[:, 3, 6] = np.sin(angle / 2)
        demo.poses[::2, 3, 3:] *= -1
        ref = expand_skill(extract_skill(demo, recorded_approach=True))
        q = ref.poses[:, 3, 3:]
        np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-8)
        dot = abs(np.sum(q * demo.poses[:, 3, 3:], axis=-1))
        self.assertLess(np.max(2 * np.arccos(np.clip(dot, 0, 1))), np.deg2rad(12))

    def test_planar_schema_omits_approach_poses_and_clock(self):
        demo = make_demo()
        skill = extract_skill(demo)
        navigation, pick = skill["segments"][:2]
        self.assertEqual(skill["schema_version"], 2)
        self.assertNotIn("keyframes", navigation)
        self.assertEqual(navigation["waypoints_xy_in_obj"], [])
        np.testing.assert_allclose(
            navigation["approach_stand_in_obj"]["xy"],
            pick["approach_stand_in_obj"]["xy"],
        )
        legacy = extract_skill(demo, recorded_approach=True)
        del legacy["segments"][0]["keyframes"]
        ref = expand_skill(skill, seed=7)
        old = expand_skill(legacy, include_approach=False, seed=7)
        through_transfer = ref.segments[-1]["start"] + 1
        np.testing.assert_array_equal(
            ref.poses[:through_transfer], old.poses[:through_transfer]
        )
        np.testing.assert_array_equal(
            ref.hand[:through_transfer], old.hand[:through_transfer]
        )
        self.assertEqual(ref.segments[0]["name"], "pick")

    def test_goal_place_compacts_old_planar_skills_and_keeps_a_binary_release(self):
        demo = make_demo()
        planar = extract_skill(demo)
        dense = deepcopy(planar)
        dense["segments"][-1] = extract_skill(demo, recorded_approach=True)["segments"][
            -1
        ]
        # A large intermediate right-wrist excursion and a source ankle step
        # must not become commands when loading historical planar skills.
        knots = dense["segments"][-1]["keyframes"]
        interior = deepcopy(knots[0])
        interior["source_frame"] += 4
        interior["T_ee_in_obj"]["right"][1] += 0.12
        interior["T_body_in_obj"]["left_ankle"][1] += 0.08
        knots.insert(1, interior)
        ref = expand_skill(planar)
        old_planar = expand_skill(dense)
        np.testing.assert_array_equal(ref.poses, old_planar.poses)
        np.testing.assert_array_equal(ref.hand, old_planar.hand)
        self.assertEqual(ref.events, old_planar.events)
        place = planar["segments"][-1]
        self.assertEqual(len(place["keyframes"]), 2)
        self.assertEqual(place["keyframes"][-1]["source_frame"], 98)
        self.assertGreater(len(place["source_event_markers"]), 2)
        start = ref.segments[-1]["start"]
        opened = next(t for t, tags in ref.events.items() if "release" in tags)
        self.assertIn("hold_before_release", ref.events[opened - 1])
        self.assertEqual(ref.events[opened], ["release"])
        np.testing.assert_array_equal(ref.hand[start:opened, 1], 1)
        np.testing.assert_array_equal(ref.hand[opened:, 1], 0)
        np.testing.assert_allclose(
            ref.poses[opened - 1 :],
            np.repeat(
                ref.poses[opened - 1 : opened], len(ref.poses) - opened + 1, axis=0
            ),
        )
        np.testing.assert_allclose(
            ref.poses[start:, 4:],
            np.repeat(ref.poses[start : start + 1, 4:], len(ref.poses) - start, axis=0),
        )
        self.assertTrue(np.all(ref.stance[start + 1 :]))
        self.assertIn("end", ref.events[len(ref.time) - 1])

    def test_table_height_preserves_ground_and_bin_on_both_schemas(self):
        from partymimic.evokeypoint.height import retarget_table_height

        for recorded in (False, True):
            skill = extract_skill(make_demo(), recorded_approach=recorded)
            for seed in (None, 7):
                base = expand_skill(skill, seed=seed)
                self.assertIs(retarget_table_height(base, 0), base)
                for dz in (-0.05, 0.08):
                    milk = np.array(skill["initial"]["anchors"]["milk"])
                    milk[2] += dz
                    moved = retarget_table_height(
                        expand_skill(skill, {"milk": milk}, seed=seed), dz
                    )
                    np.testing.assert_allclose(
                        moved.poses[:, [0, 1, 2, 4, 5]],
                        base.poses[:, [0, 1, 2, 4, 5]],
                        atol=1e-12,
                    )
                    close = next(
                        t for t, tags in base.events.items() if "contact_close" in tags
                    )
                    self.assertAlmostEqual(
                        moved.poses[close, 3, 2] - base.poses[close, 3, 2], dz
                    )
                    place = base.segments[-1]["start"]
                    np.testing.assert_allclose(
                        moved.poses[place:], base.poses[place:], atol=1e-12
                    )
                    np.testing.assert_array_equal(moved.hand, base.hand)
                    np.testing.assert_array_equal(moved.stance, base.stance)


if __name__ == "__main__":
    unittest.main()
