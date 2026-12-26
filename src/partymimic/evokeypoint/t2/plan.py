"""Replan T2 from spatial events on PartyMimic's 50 Hz reference clock."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..skill import _interpolate, _quintic, compose
from ..stabilize import WalkingIK
from ..station import Segment, combine, retime_walk
from ..walking import _angle_difference, _curved_approach_leg, _walk_leg, _yaw
from .replay import STAGE_NAMES

# Feed-forward tracking corrections in world metres for this two-table route.
# Sparse5 follows relative commands. The reference can advance farther than
# the physical feet over several strides. These adjust the commanded route,
# never the measured robot pose, object pose or the recorded observations.
PICK_WALK_XY = (0.135, 0.112)
PICK_WRIST_XYZ = (0.140, 0.115, -0.015)
CARRY_WALK_XY = (0.390, -0.149)
RELEASE_WRIST_XYZ = (0.040, 0.035, 0.0)
# Nominal bottle centre in the L9 wrist frame, before tracking compensation.
# Seat the bottle between both thumb segments and the opposed fingertips.
GRIP_CENTER = (0.101, 0.045, 0.036)
GRIP_CLOSURE = 0.88
REACH_TICKS = 56
STANCE_WIDTH = 0.23
SETTLE = 38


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


def move(start, *knots):
    """Each knot contributes exactly its requested number of 20 ms ticks."""
    parts = []
    for ticks, goal in knots:
        u = _quintic(np.arange(1, ticks + 1) / ticks)
        parts.append(_interpolate(start, goal, u[:, None, None]))
        start = goal
    return np.concatenate(parts)


def reach_to_bottle(start, pregrasp_xyz, goal):
    """Ease into a single reach through the pregrasp point without stopping there."""
    u = _quintic(np.arange(1, REACH_TICKS + 1) / REACH_TICKS)[:, None, None]
    poses = _interpolate(start, goal, u)
    # A quadratic arc through the three positions. The lateral clearance
    # peaks at the midpoint. The time law gives zero endpoint speed and acceleration.
    midpoint = (start[3, :3] + goal[3, :3]) / 2
    poses[:, 3, :3] += 4 * u[:, 0] * (1 - u[:, 0]) * (pregrasp_xyz - midpoint)
    return poses


def curve(start, xy, yaw, pace, *, fraction=None):
    """Use the upstream LIPM preview, alternating footfalls and L9 swing retiming."""
    goal = start.copy()
    goal[0, :2] = xy
    half = STANCE_WIDTH / 2
    goal[4:, :2] = (
        xy + heading(yaw).apply([[-0.035, half, 0], [-0.035, -half, 0]])[:, :2]
    )
    turn = _angle_difference(yaw, _yaw(start[0]))
    goal[:, 3:] = (heading(turn) * rotation(start[:, 3:])).as_quat(scalar_first=True)
    poses, support = _curved_approach_leg(
        start, goal, turn, stance_width=STANCE_WIDTH, fraction=fraction
    )
    return retime_walk(poses, support, pace)


class Planner:
    """Solve consecutive stages in one continuous reference frame via whole-body IK."""

    def __init__(self, scene, skill):
        self.anchors = scene.initial_anchors
        self.source = {
            k: compose(self.anchors[f["anchor"]], f["relative_poses"])
            for k, f in skill["keyframes"].items()
        }
        self.ik = WalkingIK(scene.model, anchor_liftoff=True)
        self.start = scene.keypoints()
        self.initial_qpos = scene.data.qpos.copy()
        self.pick = self.source["grasp"][0].copy()
        self.pick[3:] = self.anchors["source_table"][3:]
        self.drop = self.source["release"][0].copy()
        self.drop[3:] = self.anchors["target_table"][3:]

    def solve(self, start, poses, support=None):
        ik = self.ik
        qpos = self.initial_qpos.copy()
        if start is not None:
            qpos[ik.root_q : ik.root_q + 7] = start.q[-1, :7]
            qpos[ik.qidx] = start.q[-1, 7:]
        if support is None:
            support = np.ones((len(poses), 2), dtype=bool)
        cmd, q = ik.solve(poses, support, qpos, passive_left_in_pelvis=True)
        hands = np.zeros((len(q), 2))
        if start is not None:
            hands[:] = start.hand[-1]
        return Segment(cmd, q, hands)

    def approach(self, *, shift=None, preturn=0.0, select=None):
        start = self.start
        if shift is None:
            shift = PICK_WALK_XY
        if preturn:
            pivot, stance = _walk_leg(
                start, np.zeros(2), preturn, stance_width=STANCE_WIDTH, approach=True
            )
            start = pivot[-1]
        # Build the pivot once. Only the empty leg can change gait. The loaded
        # route must still go around the table with its original control point.
        xy, yaw = self.pick[:2] + shift, _yaw(self.pick)
        if select is None:
            poses, feet = curve(start, xy, yaw, 1.18)
        else:
            poses, feet = select(start, xy, yaw, 1.18)
        if preturn:
            poses = np.concatenate((pivot, poses[1:]))
            feet = np.concatenate((stance, feet[1:]))
        # The free hand must also clear the tabletop throughout the loaded pivot.
        poses[:, 2:4, 2] += (
            0.165 * _quintic(np.minimum(1, np.arange(len(poses)) / 40))[:, None]
        )
        return self.solve(None, poses, feet)

    def grasp(self, start, offset=PICK_WRIST_XYZ):
        wrist = self.source["grasp"][3]
        orientation = rotation(wrist[3:])
        goal = start.cmd[-1].copy()
        goal[0, 2] = 0.734
        goal[1, 3:] = heading(_yaw(self.pick)).as_quat(scalar_first=True)
        goal[3, :3] = (
            self.anchors["bottle"][:3] - orientation.apply(GRIP_CENTER) + offset
        )
        goal[3, 3:] = orientation.as_quat(scalar_first=True)
        pre = goal[3, :3] + (self.source["pregrasp"][3, :3] - wrist[:3])
        pre += orientation.apply([-0.02, -0.055, 0.055])
        raised = goal.copy()
        raised[0, 2] = self.start[0, 2]
        lift = self.source["lift"]
        raised[3, :3] += lift[3, :3] - wrist[:3] + [0.0, 0.0, 0.055]
        raised[3, 3:] = lift[3, 3:]
        raised[1, 3:] = lift[1, 3:]
        reach = reach_to_bottle(start.cmd[-1], pre, goal)
        lift_off = move(goal, (25, goal), (42, raised), (14, raised))
        result = self.solve(start, np.concatenate((reach, lift_off)))
        elapsed = np.arange(len(result.cmd)) - (len(reach) - 1)
        result.hand[:, 1] = GRIP_CLOSURE * np.clip(elapsed / 10, 0, 1)
        return result

    def carry(self, start, shift=CARRY_WALK_XY):
        # Go around the end of the source table. A direct path to the second
        # station intersects the first table. Maintain the lifted wrist in the
        # heading frame throughout the loaded pivot and both curved walks.
        table = self.anchors["source_table"]
        corner = table[:2] + heading(_yaw(table)).apply([-0.76, -0.79, 0.0])[:2]
        stride = corner - self.pick[:2]
        yaw = np.arctan2(stride[1], stride[0])
        pivot, s0 = _walk_leg(
            start.cmd[-1],
            np.zeros(2),
            _angle_difference(yaw, _yaw(start.cmd[-1, 0])),
            stance_width=STANCE_WIDTH,
            loaded=True,
        )
        first, s1 = curve(pivot[-1], pivot[-1, 0, :2] + stride, np.deg2rad(-72), 1.25)
        second, s2 = curve(
            first[-1],
            first[-1, 0, :2] + self.drop[:2] + shift - corner,
            _yaw(self.drop),
            1.25,
        )
        return self.solve(
            start, np.concatenate((pivot, first, second)), np.concatenate((s0, s1, s2))
        )

    def place(self, start, offset=RELEASE_WRIST_XYZ, *, station_xy=None):
        prev = start.cmd[-1]
        event = self.source["release"]
        if station_xy is None:
            station_xy = prev[0, :2]

        def target(name):
            sample = self.source[name]
            pose = prev.copy()
            pose[1, 3:] = sample[1, 3:]
            pose[3] = sample[3]
            pose[3, :2] += station_xy - event[0, :2]
            pose[3, :3] += offset
            return pose

        goal = target("release")
        retreat = target("withdraw")
        reach = [(22, target("preplace")), (33, goal)]
        hold, opening = 10, 9
        poses = move(
            prev, *reach, (hold + opening + 8, goal), (32, retreat), (SETTLE, retreat)
        )
        result = self.solve(start, poses)
        first = sum(t for t, _ in reach) + hold - 1
        result.hand[:, 1] *= 1 - np.clip(
            (np.arange(len(poses)) - first) / opening, 0, 1
        )
        return result

    def plan(self):
        approach = self.approach()
        grasp = self.grasp(approach)
        carry = self.carry(grasp)
        return self.finish(approach, grasp, carry)

    def finish(self, approach, grasp, carry, *, place=None):
        if place is None:
            place = self.place(carry)
        parts = (approach, grasp, carry, place)
        lengths = [len(part.cmd) for part in parts]
        lengths[-1] -= SETTLE
        stages = np.repeat(np.arange(len(STAGE_NAMES)), [*lengths, SETTLE])
        return combine(*parts), stages
