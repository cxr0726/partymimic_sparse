"""Generate fixed FK alternatives. Only measured errors cross between replays."""

from dataclasses import replace

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..l9.apple_approach import approach_offsets, approach_rank
from ..l9.distill import project_wrist_offsets
from ..l9.placement import (
    apple_centering_depth_offsets,
    apple_centering_offsets,
    apple_grasp_span_geometry,
)
from ..refinement import wrist_event_offsets
from ..skill import _quintic
from ..station import bounded_vector
from ..t2.plan import GRIP_CENTER


def _project(scene, seed, shift, turn=None):
    cmd, q = project_wrist_offsets(scene, seed.cmd, seed.q, shift, rotvec_offsets=turn)
    return replace(seed, cmd=cmd, q=q)


def _event(plan, rows, delta):
    offsets, _ = wrist_event_offsets(
        plan.cmd, rows, plan.close, len(plan.cmd), 0, 1, delta
    )
    return offsets


def _blend_apple_descent(scene, plan):
    """Smooth the corrected approach while keeping the L9 anchors and contact.

    Segment-wise quintics stop at each keyframe. The separate hover and
    visibility detour add further speed changes. Fit the position and the
    rotation vector about the closing attitude together in time, then project
    through the same arm IK as the grasp corrections.
    """
    start, stop = plan.reach, plan.close
    wrist = plan.cmd[start:stop, 3]
    attitude = rotation(wrist[:, 3:])
    closing = rotation(plan.cmd[stop, 3, 3:])
    path = np.c_[wrist[:, :3], (attitude * closing.inv()).as_rotvec()]

    # Keep three samples at either seam (pose, velocity and acceleration),
    # plus the two interior L9 approach anchors, after centering and detour.
    n = len(path)
    free = np.setdiff1d(np.arange(3, n - 3), [n - 51, n - 25])
    # Minimize ||delta||² + ||8³ D³(path + delta)||². Eight 50 Hz
    # ticks suppress the stop/start motion without moving the contact window.
    jerk = diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n - 3, n)) * 8**3
    movable = jerk.tocsc()[:, free]
    lhs = eye(len(free), format="csc") + movable.T @ movable
    delta = spsolve(lhs, -movable.T @ (jerk @ path))

    shift = np.zeros((len(plan.cmd), 2, 3))
    turn = np.zeros_like(shift)
    shift[start + free, 1] = delta[:, :3]
    target = Rotation.from_rotvec(path[free, 3:] + delta[:, 3:]) * closing
    turn[start + free, 1] = (target * attitude[free].inv()).as_rotvec()
    return _project(scene, plan, shift, turn)


def clear_apple_view(scene, plan):
    """Approach from the right, then smooth the descent before contact.

    Run once per finished proposal. Applying the detour to the seed fed to
    approach_offsets would bias its hovering target and the subsequent solve.
    """
    yaw = rotation(plan.cmd[0, 0, 3:]).as_euler("xyz")[2]
    ticks = np.arange(len(plan.cmd)) - plan.close

    def ease(a, b):
        return _quintic(np.clip((ticks - a) / (b - a), 0.0, 1.0))

    weight = ease(plan.reach - plan.close, -53) * (1.0 - ease(-42, -14))
    shift = np.zeros((len(ticks), 2, 3))
    shift[:, 1] = (0.10 * weight[:, None]) * np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    # Use the pose solver's larger angular trust region for this long reach.
    detour = _project(scene, plan, shift, np.zeros_like(shift))
    return _blend_apple_descent(scene, detour)


def apple_candidates(scene, base, original, run, rounds):
    """Use the L9 contact window and compare both planar and oblique approaches."""
    geometry = apple_grasp_span_geometry(scene, 1)
    args = (base.close, len(base.cmd), base.close - 44, 1)
    seed, obs = base, original
    for name, correct in (
        ("lateral", apple_centering_offsets),
        ("depth", apple_centering_depth_offsets),
    ):
        offsets, _ = correct(seed.cmd, obs.rows, *args, geometry)
        if offsets is not None:
            seed = _project(scene, seed, offsets)
            obs = run(name, seed)

    # Project each oblique refinement from the same unmodified seed, so
    # the second solve removes tracking error without accumulating tilt.
    preview = None
    for i in range(min(rounds, 2)):
        off, turn, _ = approach_offsets(
            base.cmd, original.rows, *args, geometry[0], preview=preview
        )
        proposal = _project(scene, base, off, turn)
        trial = run("oblique" if i == 0 else "oblique_refined", proposal)
        preview = trial.rows
    if rounds >= 2:
        # Compare small depth changes around the centered solution. Additional
        # insertion can hit the table. Retreat candidates protect these layouts.
        # The slower final descent reduces vertical tracking lag. Keep a
        # second clearance option for perturbations close to the tabletop.
        for name, dz in (
            ("oblique_deeper", -0.004),
            ("oblique_clearance", 0.005),
            ("oblique_high_clearance", 0.010),
        ):
            delta = _event(base, preview, np.array([0.0, 0.0, dz]))
            run(name, _project(scene, base, off + delta, turn))


def side_candidates(scene, base, original, run, rounds, residual):
    """T2 feedback and deeper insertions in the measured hand, not world axes."""
    total = np.zeros(3)
    obs = original
    for i in range(rounds):
        error = residual(base, obs.rows)
        if np.linalg.norm(error) < 0.001:
            break
        total = bounded_vector(total + bounded_vector(0.8 * error, 0.025), 0.045)
        obs = run(
            f"center_{i + 1}", _project(scene, base, _event(base, obs.rows, total))
        )
    # Move the object further into the palm, towards the successful T2 seat.
    # Keep the axial height specific to this asset. Use two bounded directions
    # since the bottle neck and carton corners react differently to the thumb.
    difference = base.cavity - np.asarray(GRIP_CENTER)
    difference[2] = 0.0
    error = residual(base, original.rows)
    attitude = rotation(original.rows[base.close - 1]["actual"][3, 3:])
    options = [
        ("seat", 0.7 * difference),
        ("palm", np.array([0.0, 0.012, 0.0])),
        ("wrap", np.array([0.012, 0.0, 0.0])),
        ("full_seat", difference),
    ]
    for name, insertion in options[: 2 * rounds]:
        shift = bounded_vector(error + attitude.apply(insertion), 0.068)
        run(name, _project(scene, base, _event(base, original.rows, shift)))


def rank(report):
    apple = report.get("apple_quality")
    center = approach_rank(apple) if apple else np.linalg.norm(report["residual"])
    return (
        -round(report["four_links"], 1),
        round(report["palm_p90_m"] / 0.003),
        -report["three_finger"],
        report["slip_p90_m"] or 0.0,
        center,
    )
