"""Generate, execute and accept A-3 examples using frozen sparse5 and physical Dex3 contact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .controller import Sparse5Controller
from .ik import WholeBodyIK, encode_windows, rotation, verify_fk_packets
from .release import verified_release
from .scene import CONTACT_CHANNELS, A3Scene
from .skill import expand_skill
from .stabilize import FeasibleReference, WalkingIK, retarget_approach

CONTACT_KEYS = (
    "milk_left",
    "milk_right",
    "milk_table",
    "milk_bin",
    "unexpected_robot_force",
    "max_unexpected_penetration",
    "milk_left_slip_mps",
    "milk_right_slip_mps",
)
ANCHOR_TOL = 0.012
FUTURE = 10


def engagement(scene, forces):
    """Binary involvement per body region: external load or observed rigid-body speed."""
    names = (
        ("torso_link",),
        ("left_elbow_link", "right_elbow_link"),
        ("left_wrist_yaw_link", "right_wrist_yaw_link"),
        ("left_hand_index_1_link", "right_hand_index_1_link"),
        ("pelvis",),
        ("left_ankle_roll_link", "right_ankle_roll_link"),
    )
    active = np.array(forces) > 1.0
    velocity = np.zeros(6)
    for i, group in enumerate(names):
        for name in group:
            bid = scene.model.body(name).id
            mj.mj_objectVelocity(
                scene.model, scene.data, mj.mjtObj.mjOBJ_BODY, bid, velocity, 0
            )
            active[i] |= (
                np.linalg.norm(velocity[:3]) > 0.25
                or np.linalg.norm(velocity[3:]) > 0.08
            )
    return active.astype(np.uint8)


def observe(scene):
    contact = scene.contacts()
    return {
        "qpos": scene.data.qpos.copy(),
        "qvel": scene.data.qvel.copy(),
        "actual": scene.keypoints(),
        "milk": scene.anchors()["milk"].copy(),
        "forces": contact["forces"].copy(),
        "engagement": engagement(scene, contact["forces"]),
        "task_contact": np.array([contact[k] for k in CONTACT_KEYS]),
        "in_bin": bool(scene.in_bin()),
    }


def measure(rows, targets, grasp, release, bin_xy):
    actual = np.array([r["actual"] for r in rows])
    milk = np.array([r["milk"] for r in rows])
    c = np.array([r["task_contact"] for r in rows])
    # Task evidence spans the entire trial, including gravity settling after hand release.
    high = milk[:, 2] > milk[0, 2] + 0.045
    held = c[:, 1] > 0.05
    settled = all(r["in_bin"] for r in rows[-10:]) and not held[-10:].any()
    errors = actual[[grasp, release], 3, :3] - targets[[grasp, release], 3, :3]
    upright = rotation(actual[:, 0, 3:]).as_matrix()[:, 2, 2]
    pregrasp_motion = np.linalg.norm(milk[: grasp + 1, :3] - milk[0, :3], axis=1)
    pregrasp_tilt = (
        rotation(milk[: grasp + 1, 3:]) * rotation(milk[0, 3:]).inv()
    ).magnitude()
    checks = {
        "undisturbed_before_close": bool(
            pregrasp_motion.max() <= 0.025 and pregrasp_tilt.max() < 0.35
        ),
        "right_hand_lift": bool(
            (held & high & (c[:, 2] < 0.05))[grasp : release + 1].any()
        ),
        "carry_to_release": bool(
            (held & (np.max(np.abs(milk[:, :2] - bin_xy), axis=1) <= 0.12))[
                max(0, release - 4) : release + 1
            ].any()
        ),
        "release_in_bin": bool(settled),
        "standing": bool(actual[:, 0, 2].min() > 0.34 and upright.min() > 0.4),
        "collision_clear": bool(c[:, 5].max() < 0.012),
        "contact_anchor": bool(np.linalg.norm(errors, axis=-1).max() <= ANCHOR_TOL),
        "finite": bool(
            all(
                np.isfinite(r["qpos"]).all() and np.isfinite(r["qvel"]).all()
                for r in rows
            )
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "wrist_error_m": errors.tolist(),
        "milk_lift_m": float(milk[:, 2].max() - milk[0, 2]),
        "right_hand_peak_N": float(c[:, 1].max()),
        "release_wrist_error_m": float(np.linalg.norm(errors[1])),
        "grasp_wrist_error_m": float(np.linalg.norm(errors[0])),
        "min_pelvis_height_m": float(actual[:, 0, 2].min()),
        "max_unexpected_penetration_m": float(c[:, 5].max()),
        "final_milk_xyz": milk[-1, :3].tolist(),
    }, errors


def compensate(target, errors, frames, fork):
    # Corrections start after the frozen prefix's final lookahead. Zero endpoint slope
    # avoids a wrist velocity jump at the rollback boundary.
    t = np.arange(len(target))
    knots = [fork + FUTURE, *frames, len(t) - 1]
    clipped = [v * min(1.0, 0.16 / max(np.linalg.norm(v), 1e-9)) for v in errors]
    offsets = [np.zeros(3), *[-0.8 * v for v in clipped], -0.8 * clipped[-1]]
    for a, b, p, q in zip(
        knots[:-1], knots[1:], offsets[:-1], offsets[1:], strict=True
    ):
        if b <= a:
            raise ValueError("contact anchors too close for the rollback horizon")
        sel = (t >= a) & (t <= b if b == knots[-1] else t < b)
        u = ((t[sel] - a) / (b - a))[:, None]
        s = u**3 * (10 + u * (-15 + 6 * u))
        target[sel, 3, :3] += p + s * (q - p)


def collect(
    skill,
    onnx,
    asset_root,
    out,
    seed=None,
    rounds=3,
    *,
    planner="footsteps",
    release_mode="verified",
):
    if release_mode not in ("verified", "recorded"):
        raise ValueError("unknown release mode")
    if planner not in ("legacy", "whole_body", "footsteps"):
        raise ValueError("unknown planner")
    if rounds not in range(4):
        raise ValueError("A-3 supports zero to three rollback corrections")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    initial = skill["initial"]
    anchors = {k: np.array(v, dtype=float) for k, v in initial["anchors"].items()}
    rng = np.random.default_rng(seed)
    if seed is not None:
        # Independent task placements: the table is stationary and the carton stays on its top.
        for obj in ("milk", "bin"):
            anchors[obj][:2] += rng.uniform(-0.018, 0.018, 2)
    ref = expand_skill(skill, anchors=anchors, seed=seed)
    target = np.concatenate((ref.poses, np.repeat(ref.poses[-1:], 35, axis=0)))
    hand = np.concatenate((ref.hand, np.repeat(ref.hand[-1:], 35, axis=0)))
    stance = np.concatenate((ref.stance, np.repeat(ref.stance[-1:], 35, axis=0)))
    root = (
        target[0, 0].copy() if planner == "legacy" else np.array(initial["root_pose"])
    )
    if seed is not None:
        # Reconnect a small independent spawn offset to the demonstrated approach footsteps.
        delta = rng.uniform(-0.012, 0.012, 2)
        n = min(len(target), 75)
        s = np.linspace(0.0, 1.0, n)
        fade = 1 - s**3 * (10 + s * (-15 + 6 * s))
        target[:n, :, :2] += fade[:, None, None] * delta
        root[:2] += delta
    crossings = np.flatnonzero((hand[:-1, 1] < 0.5) & (hand[1:, 1] >= 0.5)) + 1
    openings = np.flatnonzero((hand[:-1, 1] >= 0.5) & (hand[1:, 1] < 0.5)) + 1
    if len(crossings) != 1 or len(openings) != 1 or openings[0] <= crossings[0]:
        raise ValueError(
            "A-3 skill must include one right-hand close and subsequent release"
        )
    grasp, release = int(crossings[0]), int(openings[0])
    if planner == "footsteps":
        target, stance = retarget_approach(
            target,
            stance,
            ref.segments[0]["end"],
            grasp=grasp,
            milk_pose=anchors["milk"],
        )
    original = target.copy()
    recorded_release = release
    release_probes = []
    # Fork before grasp acquisition so a replay includes the entire approach-to-contact lead-in.
    fork = max(0, grasp - 80)
    scene = A3Scene(asset_root, anchors, table_size=initial["scene"]["table_size"])
    scene.reset(
        root, initial["joint_pos"], hand[0], initial["root_qvel"], initial["joint_vel"]
    )
    controller = Sparse5Controller(onnx, scene)
    controller.reset()
    ik = (WholeBodyIK if planner == "legacy" else WalkingIK)(scene.model)
    initial_state = scene.snapshot()
    qpos0 = scene.data.qpos.copy()
    audits, rows, actions, windows = [], [], [], []
    witnesses = []
    wrist_feedback = np.zeros(3)
    physics_fork = policy_fork = feedback_fork = None
    previous_prefix = None
    for attempt in range(rounds + 1):
        feasible, ik_state = ik.solve(target, stance, qpos0)
        projection = (
            None
            if planner == "legacy"
            else FeasibleReference(ik, ik_state, feasible, qpos0)
        )
        if attempt:
            # Commands before fork saw no changed FK keypoint within their lookahead.
            if not np.allclose(
                feasible[: fork + FUTURE], previous_prefix, atol=1e-8, rtol=0
            ):
                raise ValueError("modified IK prefix invalidates controller rollback")
            scene.restore(physics_fork)
            controller.restore(policy_fork)
            rows, actions, windows = rows[:fork], actions[:fork], windows[:fork]
            witnesses = witnesses[:fork]
            wrist_feedback = feedback_fork.copy()
        previous_prefix = feasible[: fork + FUTURE].copy()
        start = fork if attempt else 0
        for f in range(start, len(target) - 1):
            if f == fork and attempt == 0:
                physics_fork, policy_fork = scene.snapshot(), controller.snapshot()
                feedback_fork = wrist_feedback.copy()
            rows.append(observe(scene))
            indices = np.minimum(f + np.arange(FUTURE + 1), len(target) - 1)
            window = feasible[indices]
            # Global translation cancels in sparse5. Close that outer loop against the
            # two task anchors using simulated pelvis/wrist localization at this tick.
            if planner == "legacy":
                active = np.clip((f - grasp + 110) / 60, 0, 1) * np.clip(
                    (release + 100 - f) / 100, 0, 1
                )
                error = feasible[f, 3, :3] - rows[-1]["actual"][3, :3]
                wrist_feedback = 0.85 * wrist_feedback + 0.15 * error
                base_error = feasible[f, 0, :3] - rows[-1]["actual"][0, :3]
                window[:, 3, :3] += np.clip(
                    active * (wrist_feedback + base_error), -0.2, 0.2
                )
                drift = base_error[:2]
                approach_v = np.clip(3.0 * drift, -0.3, 0.3)
                window[:, :, :2] += (
                    np.arange(FUTURE + 1)[:, None, None] * 0.02 * approach_v
                )
            else:
                ramp = np.clip((f - grasp + 100) / 60, 0, 1)
                error = target[f, 3, :3] - rows[-1]["actual"][3, :3]
                wrist_feedback = 0.85 * wrist_feedback + 0.15 * error
                base_error = feasible[f, 0, :3] - rows[-1]["actual"][0, :3]
                offset = wrist_feedback + 0.5 * base_error
                window, joint_window = projection.window(
                    indices,
                    np.clip(offset * ramp, -0.13, 0.13),
                    np.clip(2 * base_error[:2], -0.22, 0.22),
                )
                witnesses.append(joint_window)
            windows.append(window)
            action = controller.act(window)
            actions.append(action.copy())
            scene.step(action, hand[f])
        rows.append(observe(scene))
        if release_mode == "verified":
            branch, probes = verified_release(
                scene,
                controller,
                initial_state,
                rows,
                actions,
                windows,
                hand,
                grasp,
                recorded_release,
                original,
                anchors["bin"][:2],
                observe,
                measure,
                ANCHOR_TOL,
            )
            release_probes.append(probes)
            if branch is not None:
                release, rows, actions = branch
                windows = windows[: len(actions)]
                hand = hand[: len(rows)].copy()
                hand[release:, 1] = 0.0
        audit, errors = measure(rows, original, grasp, release, anchors["bin"][:2])
        audits.append(audit)
        if audit["passed"] or attempt == rounds:
            break
        compensate(target, errors, (grasp, release), fork)

    # Open-loop verification uses the saved 29 raw actions and both hand commands.
    # Independently reconstruct actions from the saved reference packets; physics always
    # receives the original motor commands, even if the controller check differs.
    scene.restore(initial_state)
    replay = []
    controller.reset()
    action_error = 0.0
    for f, action in enumerate(actions):
        replay.append(observe(scene))
        action_error = max(
            action_error, float(np.max(abs(controller.act(windows[f]) - action)))
        )
        scene.step(action, hand[f])
    replay.append(observe(scene))
    replay_audit, _ = measure(replay, original, grasp, release, anchors["bin"][:2])
    differences = {
        k: float(
            max(np.max(abs(a[k] - b[k])) for a, b in zip(rows, replay, strict=True))
        )
        for k in ("qpos", "qvel", "forces")
    }
    differences["action_from_ref_window"] = action_error
    deterministic = bool(
        action_error <= 1e-6
        and differences["qpos"] <= 1e-7
        and differences["qvel"] <= 1e-6
        and differences["forces"] <= 1e-4
    )
    accepted = bool(audits[-1]["passed"] and replay_audit["passed"] and deterministic)
    certificate = (
        verify_fk_packets(ik, windows, witnesses[: len(actions)]) if witnesses else None
    )
    if certificate is not None:
        accepted = accepted and certificate["passed"]
    summary = {
        "reference_certificate": certificate,
        "skill_name": skill["skill_name"],
        "task": skill["source"]["task"],
        "source_episode": skill["source"]["episode_index"],
        "instruction": skill["source"]["instruction"],
        "skill_sha256": hashlib.sha256(
            json.dumps(skill, sort_keys=True).encode()
        ).hexdigest(),
        "table_size": initial["scene"]["table_size"],
        "seed": seed,
        "frames": len(actions),
        "hz": 50,
        "planner": planner,
        "release_mode": release_mode,
        "source_release_frame": recorded_release,
        "release_probes": release_probes,
        "close_frame": grasp,
        "release_frame": release,
        "rollback_frame": fork,
        "checks": audits,
        "replay": replay_audit,
        "replay_max_abs": differences,
        "deterministic": deterministic,
        "accepted": accepted,
        "anchor_tolerance_m": ANCHOR_TOL,
        "force_groups": CONTACT_CHANNELS,
        "task_contact_columns": CONTACT_KEYS,
        "anchors": {k: v.tolist() for k, v in anchors.items()},
        "onnx_sha256": hashlib.sha256(Path(onnx).read_bytes()).hexdigest(),
    }
    goal = encode_windows(windows)
    record = {k: np.array([r[k] for r in replay]) for k in replay[0]}
    filename = "clean.npz" if accepted else "rejected.npz"
    np.savez_compressed(
        out / filename,
        **record,
        physics_initial=initial_state,
        physics_fork=physics_fork,
        fork_history=policy_fork[0],
        fork_orientations=policy_fork[1],
        fork_previous_action=policy_fork[2],
        fork_fresh=policy_fork[3],
        fork_wrist_filter=feedback_fork,
        time=np.arange(len(rows)) * 0.02,
        target_world=original[: len(rows)],
        corrected_world=target[: len(rows)],
        fk_world=feasible[: len(rows)],
        ik_root_joint=ik_state[: len(rows)],
        action=np.array(actions),
        hand=hand[:-1],
        **(
            {"ref_qpos_window": np.array(witnesses[: len(actions)])}
            if witnesses
            else {}
        ),
        ref_window=np.array(windows),
        sparse5_goal=goal,
        label53=np.c_[goal[:, 0], hand[:-1]].astype(np.float32),
    )
    (out / "report.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", type=Path, required=True)
    p.add_argument("--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx"))
    p.add_argument("--assets", type=Path, default=Path("data/humano_a3"))
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument(
        "--seed",
        type=int,
        help="enable randomized placement and transition augmentation",
    )
    p.add_argument(
        "--rounds",
        type=int,
        choices=range(4),
        default=3,
        help="corrections after baseline",
    )
    p.add_argument(
        "--planner", choices=("legacy", "whole_body", "footsteps"), default="footsteps"
    )
    p.add_argument(
        "--release-mode", choices=("verified", "recorded"), default="verified"
    )
    args = p.parse_args()
    result = collect(
        json.loads(args.skill.read_text()),
        args.onnx,
        args.assets,
        args.out,
        args.seed,
        args.rounds,
        planner=args.planner,
        release_mode=args.release_mode,
    )
    print(
        json.dumps(
            {k: result[k] for k in ("accepted", "deterministic", "replay")}, indent=2
        )
    )
    raise SystemExit(0 if result["accepted"] else 2)


if __name__ == "__main__":
    main()
