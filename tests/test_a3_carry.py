"""A loaded navigation splice must preserve grasp geometry and bind placement to the new bin."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("osqp"), "requires the humano-a3 extra")
class CarryPlanTest(unittest.TestCase):
    def test_left_turn_then_straight_walk_preserves_the_captured_grasp(self):
        from partymimic.evokeypoint.carry import insert_carry_walk
        from partymimic.evokeypoint.skill import Reference, compose, inverse

        pose = np.zeros((6, 7))
        pose[:, 3] = 1
        pose[:, :3] = [
            [0, 0, 0.78],
            [0, 0, 0.85],
            [0.1, 0.22, 0.84],
            [0.32, -0.15, 0.82],
            [-0.035, 0.105, 0.03],
            [-0.035, -0.105, 0.03],
        ]
        count, cut = 18, 10
        poses = np.tile(pose, (count, 1, 1))
        poses[cut + 1 :, 3, 2] = np.linspace(0.81, 0.49, count - cut - 1)
        hand = np.zeros((count, 2))
        hand[3:-2, 1] = 1
        skill = Reference(
            poses,
            hand,
            {3: ["contact_close"], 16: ["release"]},
            [
                {"name": "pick", "start": 0, "end": 5},
                {"name": "transfer", "start": 5, "end": cut},
                {"name": "place", "start": cut, "end": count - 1},
            ],
            np.arange(count) / 50,
            np.ones((count, 2), dtype=bool),
        )
        new, route = insert_carry_walk(skill, [0.32, -0.15], [0.15, 1.02])
        straight, finish = route["straight_start"], route["arrival_frame"]
        np.testing.assert_allclose(new.poses[: cut + 1], poses[: cut + 1])
        np.testing.assert_allclose(route["turn_rad"], np.pi / 2)
        np.testing.assert_allclose(route["distance_m"], 0.70)
        np.testing.assert_allclose(new.poses[straight, 0, :2], pose[0, :2], atol=1e-10)
        np.testing.assert_allclose(new.poses[finish, 0, :2], [0, 0.70], atol=1e-10)
        self.assertAlmostEqual(
            np.linalg.norm(new.poses[finish, 4, :2] - new.poses[finish, 5, :2]), 0.30
        )
        # Place stays above the bin while its hand attitude turns with the layout.
        np.testing.assert_allclose(new.poses[-1, 3, :3], [0.15, 1.02, 0.49])
        # The original bin can be reached from the achieved low-table station.
        # After rising, both ankles stay at their measured poses through placement.
        at_bin = np.array([0.32, -0.15])
        upright = pose.copy()
        upright[:, 0] += 0.04
        local, parked = insert_carry_walk(
            skill, at_bin, at_bin, dispatch_frame=7, retreat_pose=upright
        )
        self.assertTrue(parked["place_from_stance"])
        self.assertEqual(parked["distance_m"], 0.0)
        self.assertEqual(parked["turn_rad"], 0.0)
        self.assertTrue(local.stance[7:].all())
        np.testing.assert_allclose(
            local.poses[7:, 4:], np.broadcast_to(upright[4:], local.poses[7:, 4:].shape)
        )
        np.testing.assert_allclose(local.poses[-1, 3, :3], [*at_bin, 0.49])
        self.assertTrue(new.hand[cut : finish + 1, 1].all())
        wrist = compose(
            inverse(new.poses[cut : finish + 1, 0]), new.poses[cut : finish + 1, 3]
        )
        # During the pivot the knees yield while the grasp stays level above
        # the tabletop. The hand turns with the body in the horizontal plane.
        pivot_wrist = wrist[: straight - cut + 1]
        for axes in (slice(0, 2), slice(3, 7)):
            expected = np.broadcast_to(wrist[0, axes], pivot_wrist[:, axes].shape)
            np.testing.assert_allclose(pivot_wrist[:, axes], expected, atol=1e-10)
        np.testing.assert_allclose(new.poses[cut : straight + 1, 3, 2], pose[3, 2])
        # The subsequent straight leg carries the achieved pelvis-relative hand pose.
        carry_wrist = wrist[straight - cut :]
        np.testing.assert_allclose(
            carry_wrist, np.broadcast_to(carry_wrist[0], carry_wrist.shape), atol=1e-10
        )
        self.assertEqual(new.events[finish + 6], ["release"])
        self.assertEqual(new.segments[-1]["start"], finish)
        forward, route = insert_carry_walk(skill, [0.32, -0.15], [1.02, -0.15])
        self.assertEqual(route["turn_start"], route["straight_start"])
        self.assertEqual(route["turn_rad"], 0.0)
        np.testing.assert_allclose(
            forward.poses[route["arrival_frame"], 0, :2], [0.70, 0]
        )
        backed, route = insert_carry_walk(
            skill, [0.32, -0.15], [0.15, 1.02], retreat_normal=[-1.0, 0.0]
        )
        pivot, finish = route["turn_start"], route["arrival_frame"]
        self.assertEqual(route["retreat_start"], cut)
        self.assertLess(cut, pivot)
        self.assertLess(pivot, route["straight_start"])
        self.assertAlmostEqual(backed.poses[pivot, 0, 0], -0.18)
        self.assertTrue(backed.hand[cut : finish + 1, 1].all())
        np.testing.assert_allclose(backed.poses[-1, 3, :3], [0.15, 1.02, 0.49])

        measured = pose.copy()
        measured[:, 0] += 0.06
        measured[4, 1] += 0.035
        measured[3, 2] += 0.02
        rebound, route = insert_carry_walk(
            skill,
            [0.32, -0.15],
            [0.15, 1.02],
            retreat_normal=[-1.0, 0.0],
            retreat_pose=measured,
        )
        pivot = route["turn_start"]
        np.testing.assert_allclose(rebound.poses[:cut], poses[:cut])
        np.testing.assert_allclose(rebound.poses[cut], measured)
        retreat_support = rebound.stance[cut : pivot + 1]
        lift_offs = retreat_support[:-1] & ~retreat_support[1:]
        np.testing.assert_array_equal(lift_offs.sum(axis=0), [2, 1])
        self.assertTrue(retreat_support[-12:].all())
        self.assertAlmostEqual(
            rebound.poses[pivot, 4, 1] - rebound.poses[pivot, 5, 1], 0.22
        )
        # Measured pickup drift does not move the bin-local release goal.
        np.testing.assert_allclose(rebound.poses[-1, 3, :3], [0.15, 1.02, 0.49])

        # A low-table rise may settle below the robot's previous standing
        # height. Recover through the three legs without adding footsteps.
        crouched = measured.copy()
        crouched[:4, 2] -= 0.06
        args = {"retreat_normal": [-1.0, 0.0], "retreat_pose": crouched}
        old, _ = insert_carry_walk(skill, [0.32, -0.15], [0.15, 1.02], **args)
        raised, stages = insert_carry_walk(
            skill, [0.32, -0.15], [0.15, 1.02], cruise_height=pose[0, 2], **args
        )
        turn, straight, end = (
            stages[k] for k in ("turn_start", "straight_start", "arrival_frame")
        )
        np.testing.assert_array_equal(raised.poses[cut], crouched)
        np.testing.assert_array_equal(raised.stance, old.stance)
        np.testing.assert_allclose(
            raised.poses[: end + 1, 4:], old.poses[: end + 1, 4:]
        )
        self.assertLess(crouched[0, 2], raised.poses[turn, 0, 2])
        self.assertLess(raised.poses[turn, 0, 2], pose[0, 2])
        np.testing.assert_allclose(
            raised.poses[turn : straight + 1, 3, 2], raised.poses[turn, 3, 2]
        )
        self.assertAlmostEqual(raised.poses[end, 0, 2], pose[0, 2])
        np.testing.assert_allclose(raised.poses[-1, 3, :3], [0.15, 1.02, 0.49])
        local, timing = insert_carry_walk(
            skill, at_bin, at_bin, retreat_pose=crouched, cruise_height=pose[0, 2]
        )
        np.testing.assert_allclose(
            local.poses[cut : timing["arrival_frame"] + 1, 0, 2], crouched[0, 2]
        )

        # The real box can reach lift clearance before or after the source lift
        # marker. Neither case should replay the source's remaining body turn.
        for trigger in (4, 8):
            early, route = insert_carry_walk(
                skill,
                [0.32, -0.15],
                [0.15, 1.02],
                dispatch_frame=trigger,
                retreat_pose=measured,
                retreat_normal=[-1, 0],
            )
            np.testing.assert_array_equal(early.poses[:trigger], poses[:trigger])
            np.testing.assert_array_equal(early.poses[trigger], measured)
            self.assertEqual(route["retreat_start"], trigger)
            finish = route["arrival_frame"]
            self.assertEqual(early.events[finish + 6], ["release"])
            self.assertEqual(len(early.hand), len(early.poses))
            self.assertEqual(len(early.stance), len(early.poses))
            self.assertTrue(early.hand[trigger : finish + 1, 1].all())
            np.testing.assert_allclose(early.poses[-1, 3, :3], [0.15, 1.02, 0.49])
            self.assertLessEqual(early.segments[0]["end"], trigger)

        from partymimic.evokeypoint.carry import await_loaded_lift

        # If physical lift lags its source marker, only the wrist rises, and
        # source footsteps and turning poses after that marker cannot enter IK.
        skill.poses[6:11, :, 0] += 0.22
        skill.stance[6:11] = False
        pending = await_loaded_lift(skill)
        np.testing.assert_array_equal(
            pending.poses[10, [0, 1, 2, 4, 5]], poses[5, [0, 1, 2, 4, 5]]
        )
        self.assertGreater(pending.poses[10, 3, 2], pending.poses[5, 3, 2])
        self.assertTrue(pending.stance[5:11].all())

    def test_retreat_collect_depends_on_achieved_support_across_the_path(self):
        from partymimic.evokeypoint.carry import retreat_steps
        from partymimic.evokeypoint.skill import compose

        pose = np.zeros((6, 7))
        pose[:, 3] = 1.0
        pose[0, 2] = 0.78
        pose[4, :3] = [-0.03, 0.14, 0.03]
        direction = np.array([-1.0, 0.0])
        for right_offset, expected_swings in ((0.018, 2), (0.003, 3), (-0.09, 3)):
            with self.subTest(right_offset=right_offset):
                pose[5, :3] = [-0.09, right_offset, 0.03]
                _, stance = retreat_steps(pose, 0.18 * direction, direction)
                swings = (stance[:-1] & ~stance[1:]).sum()
                self.assertEqual(swings, expected_swings)
                self.assertTrue(stance[-12:].all())
                rotation = np.sqrt(0.5)
                quarter_turn = [1, 2, 0, rotation, 0, 0, rotation]
                _, turned = retreat_steps(
                    compose(quarter_turn, pose),
                    np.array([0.0, -0.18]),
                    np.array([0.0, -1.0]),
                )
                self.assertEqual((turned[:-1] & ~turned[1:]).sum(), expected_swings)

    def test_table_sweep_uses_achieved_carton_and_keeps_live_state(self):
        from itertools import product
        from types import SimpleNamespace
        from unittest.mock import patch

        import mujoco as mj

        from partymimic.evokeypoint.carry import turn_clearance

        model = mj.MjModel.from_xml_string(
            """<mujoco><worldbody>
            <geom name="table_geom" type="box" size=".2 .2 .05" pos="0 .5 .7"/>
            <body pos="0 0 .7"><freejoint/><geom type="sphere" size=".04"/></body>
            <body pos=".45 0 .7"><freejoint/><geom type="sphere" size=".04"/></body>
            </worldbody></mujoco>"""
        )
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        scene = SimpleNamespace(
            model=model,
            data=data,
            geom_part=[(-1, "table"), (4, "base"), (-1, "milk")],
            root_qadr=0,
            milk_qadr=7,
            release_geometry=SimpleNamespace(
                carton=np.array(list(product([-0.04, 0.04], repeat=3)))
            ),
        )
        initial = data.qpos.copy()
        blocked = turn_clearance(scene, np.pi / 2)
        self.assertTrue(blocked["triggered"])
        self.assertGreater(blocked["min_swept_robot_table_gap_m"], 0.1)
        self.assertLess(blocked["min_swept_carton_table_gap_m"], 0.025)
        np.testing.assert_array_equal(data.qpos, initial)
        self.assertFalse(turn_clearance(scene, -np.pi / 2)["triggered"])
        # A degenerate convex query may report zero even when its enclosing
        # box is well away from the table. Independent box separation survives.
        with patch.object(mj, "mj_geomDistance", return_value=0.0):
            away = turn_clearance(scene, -np.pi / 2)
        self.assertAlmostEqual(
            away["min_swept_robot_table_gap_m"], 0.3 - np.sqrt(2) * 0.04
        )
        self.assertFalse(away["triggered"])

    def test_carry_requires_a_loaded_lift_and_current_holding(self):
        from partymimic.evokeypoint.carry import pickup_evidence

        rows = [
            {"milk": [0, 0, z], "task_contact": [0, 1, 0, 0]}
            for z in (0.65, 0.65, 0.7, 0.69, 0.67, 0.65, 0.63, 0.61)
        ]
        self.assertFalse(pickup_evidence(rows, 1)["passed"])
        rows[-1]["milk"][2] = 0.701
        self.assertTrue(pickup_evidence(rows, 1)["passed"])
        rows[-1]["task_contact"][1] = 0
        self.assertFalse(pickup_evidence(rows, 1)["passed"])
        for row in rows:
            row["milk"][2] = 0.65
        rows[-1]["task_contact"][1] = 1
        self.assertFalse(pickup_evidence(rows, 1)["passed"])
        rows[2]["milk"][2] += 0.03
        self.assertFalse(pickup_evidence(rows, 1)["passed"])

    def test_low_rise_stays_planted_and_requires_measured_readiness(self):
        from scipy.spatial.transform import Rotation

        from partymimic.evokeypoint.carry import loaded_rise, rise_readiness

        poses = np.zeros((6, 7))
        poses[:, 3:] = Rotation.from_euler("xyz", [19, 26, 33], degrees=True).as_quat(
            scalar_first=True
        )
        poses[0, 2] = 0.60
        poses[3, :3] = [0.24, -0.18, 0.51]
        rise = loaded_rise(poses)
        np.testing.assert_allclose(rise[0], poses)
        np.testing.assert_allclose(
            rise[:, 4:], np.repeat(poses[None, 4:], len(rise), axis=0)
        )
        np.testing.assert_allclose(
            rise[:, 3, 3:], np.repeat(poses[None, 3, 3:], len(rise), axis=0)
        )
        np.testing.assert_allclose(
            Rotation.from_quat(rise[-1, 1, 3:], scalar_first=True).as_euler(
                "xyz", degrees=True
            ),
            [3, 8, 33],
        )
        rows = [
            {
                "actual": x.copy(),
                "task_contact": [0, 45, 0, 0],
                "robot_table_N": 0.0,
                "foot_ground_N": [105, 150],
            }
            for x in rise
        ]
        self.assertTrue(rise_readiness(rows)["passed"])
        rows[-4]["foot_ground_N"][1] = 0
        self.assertFalse(rise_readiness(rows)["passed"])
        rows[-4]["foot_ground_N"][1] = 150
        rows[-4]["actual"][1, 3:] = poses[1, 3:]
        self.assertFalse(rise_readiness(rows)["passed"])

    def test_nominal_station_does_not_reject_a_measured_reachable_route(self):
        from partymimic.evokeypoint.carry import insert_carry_walk, prepare_carry_pick
        from partymimic.evokeypoint.skill import Reference

        poses = np.zeros((23, 6, 7))
        poses[:, :, 3] = 1
        poses[:, 0, 2] = 0.78
        poses[:, 4:, 1] = [0.10, -0.10]
        hand = np.ones((23, 2))
        hand[18:, 1] = 0
        ref = Reference(
            poses,
            hand,
            {18: ["release"]},
            [
                {"name": "pick", "start": 0, "end": 3},
                {"name": "transfer", "start": 3, "end": 9},
                {"name": "place", "start": 9, "end": 22},
            ],
            np.arange(23) / 50,
            np.ones((23, 2), bool),
        )
        pending, nominal = prepare_carry_pick(ref, [0.32, 0.16], [0.15, 0.0])
        self.assertEqual(nominal["place_start"], 10)
        self.assertTrue(pending.stance[3:10].all())
        actual = poses[4].copy()
        actual[:, 0] -= 0.8
        # A long loaded rise can also end past the original transfer deadline.
        route, timing = insert_carry_walk(
            ref, [0.32, 0.16], [0.15, 0.0], dispatch_frame=15, retreat_pose=actual
        )
        np.testing.assert_array_equal(route.poses[15], actual)
        self.assertGreater(timing["distance_m"], 0.5)
        self.assertEqual(route.events[timing["arrival_frame"] + 9], ["release"])
