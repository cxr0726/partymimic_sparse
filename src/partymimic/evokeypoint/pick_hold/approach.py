"""Prepare a programmatic walk and a planted pick from one immutable reset."""

from dataclasses import replace

import mujoco as mj
import numpy as np

from ..stabilize import WalkingIK
from ..station import (
    Segment,
    blend_ik_seam,
    combine,
    level_feet,
    search_station,
    solve_at_station,
)
from ..walking import _walk_leg
from .plan import make_plan


def walk_to_pick(scene, controller, layout, station, **options):
    """Preview the landing for IK only. Certify the combined commands from reset."""
    if replace(layout, gap=station.gap, pelvis_y=station.pelvis_y) != station:
        raise ValueError("A station may only change the requested pelvis XY")
    initial = scene.snapshot()
    q0 = scene.data.qpos.copy()
    start = level_feet(scene.keypoints(), ankle_height=0.035)
    ik = WalkingIK(scene.model, anchor_liftoff=True)
    goal = station.pelvis_xy()

    def propose(shift):
        seq, stance = _walk_leg(
            start, goal + shift - start[0, :2], 0.0, stance_width=0.23, approach=True
        )
        poses, q = ik.solve(seq, stance, q0, passive_left_in_pelvis=True)
        previous = np.r_[q0[ik.root_q : ik.root_q + 7], q0[ik.qidx]]
        poses, q = blend_ik_seam(ik, previous, q, poses, q0, n_blend=12)
        return Segment(poses, q, np.zeros((len(q), 2))), 0.0

    walk, measured, qpos, stats = search_station(
        scene,
        controller,
        propose,
        goal,
        station.heading,
        tolerance=0.012,
        limit=0.075,
        max_updates=2,
    )
    try:
        scene.data.qpos[:] = qpos
        mj.mj_fwdPosition(scene.model, scene.data)
        pick = make_plan(scene, station, scene.anchors()[layout.asset], **options)
        tail = Segment(pick.cmd.copy(), pick.q.copy(), pick.hand.copy())
        suffix, gauge = solve_at_station(
            WalkingIK(scene.model),
            walk,
            measured,
            qpos,
            q0,
            lambda seed: tail,
            ankle_height=0.034,
            blend_ticks=20,
        )
        full = combine(walk, suffix)
        n = len(walk.cmd)
        stats.update(walk_ticks=n, registration_xy_m=gauge.tolist())
        return replace(
            pick,
            cmd=full.cmd,
            q=full.q,
            hand=full.hand,
            reach=pick.reach + n,
            close=pick.close + n,
            ready=pick.ready + n,
        ), stats
    finally:
        scene.restore(initial)
        controller.reset()
