"""Play training NPZ clips with the deployed sparse5 ONNX on G1 and Dex3, without task planning.

Run from the repo root. A third flat-ground control changes only Dex3 sole friction.
The optional videos show synchronized kinematic reference, original G1, and Dex3.
"""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch
from export_deploy_onnx import load
from mjlab.scene import Scene
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from partymimic.env import make_scene_cfg, make_sim
from partymimic.evokeypoint.controller import Sparse5Controller
from partymimic.evokeypoint.scene import BODY_NAMES, A3Scene
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, RewardCfg
from partymimic.motion import CONTROL_DT, MotionLib, load_npz
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_quat, quat_to_mat

DEFAULT_CLIPS = (
    "Relaxed_walk_forward_002__A057",
    "arc_walk_left_stop_001__A039",
    "big_heavy_one_hand_walk_ff_stop_360_R_001__A510",
)


class TrainingPlant:
    """Native CPU MuJoCo using the same compiled scene and clean evaluation settings as TrackingSim."""

    def __init__(self, robot):
        self.robot = robot
        self.model = m = Scene(make_scene_cfg(robot, 1), device="cpu").compile()
        make_sim(robot).mujoco.apply(m)
        # DomainRandomizer.startup(eval_mode=True), G1 has friction_geoms=None.
        m.geom_friction[:, 0] = 1.0
        self.data = mj.MjData(m)
        joint_ids = [m.joint(f"robot/{j}").id for j in robot.joint_names]
        self.q_indices = m.jnt_qposadr[joint_ids]
        self.v_indices = m.jnt_dofadr[joint_ids]
        self.act_indices = [m.actuator(f"robot/{j}").id for j in robot.joint_names]
        self.body_ids = [m.body(f"robot/{b}").id for b in BODY_NAMES]
        root = m.joint("robot/floating_base_joint")
        self.root_qadr = root.qposadr.item()
        self.root_vadr = root.dofadr.item()
        self.default_q = np.asarray(robot.default_joint_pos_list())
        self.scale = np.asarray(robot.action_scale_list())

    def reset(self, root, q, hands, velocity, qd):
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[self.root_qadr : self.root_qadr + 7] = root
        d.qvel[self.root_vadr : self.root_vadr + 6] = velocity
        d.qpos[self.q_indices] = q
        d.qvel[self.v_indices] = qd
        d.ctrl[self.act_indices] = q
        mj.mj_forward(self.model, d)

    def step(self, action, hands):
        self.data.ctrl[self.act_indices] = self.default_q + self.scale * action
        mj.mj_step(self.model, self.data, nstep=4)
        mj.mj_forward(self.model, self.data)


def keypoints(scene):
    return np.c_[scene.data.xpos[scene.body_ids], scene.data.xquat[scene.body_ids]]


def audit_policy(scene, states, actions, proprio, motion, mdp, pi, history, future):
    """Compare the adapter ONNX to the actual checkpoint on exactly the same visited states."""
    n = len(actions)
    qpos, qvel = (torch.from_numpy(x[:n]).float() for x in states)
    root = qpos[:, scene.root_qadr : scene.root_qadr + 7]
    velocity = qvel[:, scene.root_vadr : scene.root_vadr + 6]
    R = quat_to_mat(root[:, 3:])
    S = (
        root[:, :3],
        R,
        velocity[:, :3],
        torch.einsum("tij,tj->ti", R, velocity[:, 3:]),
        qpos[:, scene.q_indices],
        qvel[:, scene.v_indices],
    )
    actions = torch.as_tensor(actions)
    prev = torch.cat((torch.zeros_like(actions[:1]), actions[:-1]))
    with torch.inference_mode():
        frames = torch.arange(n)
        obs = mdp.obs(S, prev, torch.zeros(n, 30), frames)
        selected = torch.unique(torch.cat((frames[::10], frames[-1:])))
        history_ids = (selected[:, None] + torch.arange(1 - history, 1)).clamp(min=0)
        expected = pi(obs[history_ids], motion.goal(selected, future))
    return {
        "sampled_steps": len(selected),
        "proprio_max_abs": float(abs(obs[:, :93] - proprio).max()),
        "raw_action_max_abs": float(abs(expected - actions[selected]).max()),
        "raw_action_rms": float((expected - actions[selected]).square().mean().sqrt()),
        "max_abs_raw_action": float(actions.abs().max()),
    }


def metrics(ref, actual):
    t = np.arange(len(actual)) * CONTROL_DT
    ref = ref[: len(actual)]

    def rotations(poses):
        return Rotation.from_quat(poses[:, 0, 3:], scalar_first=True)

    R, refR = rotations(actual), rotations(ref)
    roll, ref_roll = (r.as_euler("xyz", degrees=True)[:, 0] for r in (R, refR))
    roll_error = (roll - ref_roll + 180) % 360 - 180
    xy_error = actual[:, 0, :2] - ref[:, 0, :2]
    yaw = refR.as_euler("xyz")[:, 2]
    lateral = xy_error[:, 1] * np.cos(yaw) - xy_error[:, 0] * np.sin(yaw)
    delta_z = abs(actual[:, 0, 2] - ref[:, 0, 2])
    cfg = RewardCfg()
    term = np.flatnonzero(
        (delta_z > cfg.term_height)
        | (abs(R.as_matrix()[:, 2, 2] - refR.as_matrix()[:, 2, 2]) > cfg.term_tilt)
    )
    interval = (t >= 1) & (t <= 3)
    early = {
        "roll_peak_to_peak_deg": float(np.ptp(roll[interval])),
        "reference_roll_peak_to_peak_deg": float(np.ptp(ref_roll[interval])),
        "roll_error_rms_deg": float(np.sqrt(np.mean(roll_error[interval] ** 2))),
        "lateral_position_error_rms_m": float(np.sqrt(np.mean(lateral[interval] ** 2))),
    }
    return {
        "seconds": float(t[-1]),
        "training_termination_s": float(t[term[0]]) if len(term) else None,
        "pelvis_xy_error_final_m": float(np.linalg.norm(xy_error[-1])),
        "pelvis_xy_error_max_m": float(np.linalg.norm(xy_error, axis=1).max()),
        "roll_error_rms_deg": float(np.sqrt(np.mean(roll_error**2))),
        "wrist_world_error_mean_m": float(
            np.linalg.norm(actual[:, 2:4, :3] - ref[:, 2:4, :3], axis=-1).mean()
        ),
        "one_to_three_seconds": early,
    }


def rollout(scene, motion, ref, ctrl, pi, mdp, n):
    m = scene.model
    ids = m.dof_jntid[scene.v_indices]
    q = np.clip(motion.q[0].numpy(), *m.jnt_range[ids].T)
    velocity = np.r_[motion.root_v[0], motion.root_w_local[0]]
    scene.reset(ref[0, 0], q, np.zeros(2), velocity, motion.qd[0].numpy())
    ctrl.reset()
    actions, proprio, poses, qpos, qvel = [], [], [], [], []
    for f in range(n + 1):
        poses.append(keypoints(scene))
        qpos.append(scene.data.qpos.copy())
        qvel.append(scene.data.qvel.copy())
        if f < n:
            window = ref[np.minimum(f + np.arange(ctrl.future + 1), len(ref) - 1)]
            action = ctrl.act(window)
            proprio.append(ctrl.proprio[-1].copy())
            actions.append(action)
            scene.step(action, np.zeros(2))
    actual = np.stack(poses)
    qpos, qvel = np.stack(qpos), np.stack(qvel)
    metrics_out = metrics(ref, actual)
    metrics_out["training_checkpoint_parity"] = audit_policy(
        scene,
        (qpos, qvel),
        np.stack(actions),
        torch.from_numpy(np.stack(proprio)),
        motion,
        mdp,
        pi,
        ctrl.history,
        ctrl.future,
    )
    return qpos, actual, metrics_out


def render(out, training, dex, ref_qpos, first_qpos, second_qpos):
    scenes = [training, training, dex]
    poses = [ref_qpos, first_qpos, second_qpos]
    cams = [mj.MjvCamera() for _ in scenes]
    start = Rotation.from_quat(ref_qpos[0, 3:7], scalar_first=True).as_euler(
        "xyz", degrees=True
    )[2]
    for cam in cams:
        cam.azimuth = start + 50
        cam.elevation = -13
        cam.distance = 2.6
    with ExitStack() as stack:
        writers = stack.enter_context(
            imageio.get_writer(out, fps=25, codec="libx264", macro_block_size=2)
        )
        renderers = [
            stack.enter_context(mj.Renderer(s.model, height=270, width=360))
            for s in scenes
        ]
        for f in range(0, len(first_qpos), 2):
            views = []
            for scene, p, ren, cam in zip(scenes, poses, renderers, cams, strict=True):
                scene.data.qpos[:] = p[f]
                mj.mj_forward(scene.model, scene.data)
                cam.lookat[:] = [*ref_qpos[f, :2], 0.7]
                ren.update_scene(scene.data, camera=cam)
                views.append(ren.render().copy())
            frame = Image.fromarray(np.concatenate(views, axis=1))
            draw = ImageDraw.Draw(frame)
            for i, label in enumerate(
                ("Training reference FK", "ONNX / training G1", "ONNX / A-3 Dex3")
            ):
                draw.rectangle((360 * i, 0, 360 * i + 200, 20), fill="#202124")
                draw.text((360 * i + 4, 4), f"{label}  {f * 0.02:.2f}s", fill="white")
            writers.append_data(np.asarray(frame))


def audit_approach(assets, prior_runs, onnx):
    """Hold the initial plant and checkpoint fixed, replace only the pre-grasp reference."""
    from partymimic.evokeypoint.demo import load_demo
    from partymimic.evokeypoint.skill import expand_skill
    from partymimic.evokeypoint.stabilize import WalkingIK

    report, support = {}, {}
    for run in sorted(prior_runs.glob("episode_*")):
        meta = json.loads((run / "report.json").read_text())
        scene = A3Scene(assets, meta["anchors"], meta["table_size"])
        ctrl = Sparse5Controller(onnx, scene)
        parquet = next((assets / "train").rglob(run.name + ".parquet"))
        demo = load_demo(parquet)
        archive = run / ("clean.npz" if meta["accepted"] else "rejected.npz")
        experiments = {}
        support[run.name] = {}
        n = 150
        horizon = n + ctrl.future + 1
        skill = json.loads((assets / "skills" / (run.name + ".json")).read_text())
        reference = expand_skill(skill)
        with np.load(archive) as archive_data:
            scene.restore(archive_data["physics_initial"])
            walking_fk, _ = WalkingIK(scene.model).solve(
                archive_data["target_world"][:horizon],
                reference.stance[:horizon],
                scene.data.qpos.copy(),
            )
            conditions = {
                "source_fk": demo.poses,
                "distilled": archive_data["target_world"],
                "whole_body_ik": archive_data["fk_world"],
                "recorded_packet": None,
                "recorded_packet_sole_mu_1": None,
                "dynamic_support": walking_fk,
                "dynamic_support_root_gain_low": walking_fk,
                "dynamic_support_root_gain_original": walking_fk,
            }
            root_gain = {
                "dynamic_support_root_gain_low": 0.6,
                "dynamic_support_root_gain_original": 3.0,
            }
            window_log = archive_data["ref_window"]
            for mode, source in conditions.items():
                scene.restore(archive_data["physics_initial"])
                ctrl.reset()
                for g in range(scene.model.ngeom):
                    if "_foot" in scene.model.geom(g).name:
                        scene.model.geom_friction[g, 0] = (
                            1.0 if mode.endswith("_mu_1") else 0.6
                        )
                mj.mj_forward(scene.model, scene.data)
                poses = [keypoints(scene)]
                for f in range(n):
                    window = (
                        window_log[f]
                        if source is None
                        else source[f : f + ctrl.future + 1]
                    )
                    if mode in root_gain:
                        drift = window[0, 0, :2] - poses[-1][0, :2]
                        velocity = np.clip(root_gain[mode] * drift, -0.3, 0.3)
                        window = window.copy()
                        window[:, :, :2] += (
                            np.arange(len(window))[:, None, None]
                            * CONTROL_DT
                            * velocity
                        )
                    scene.step(ctrl.act(window), demo.hand[f])
                    poses.append(keypoints(scene))
                actual = np.stack(poses)
                all_metrics = metrics(demo.poses, actual)
                if mode.startswith("dynamic_support") or mode == "whole_body_ik":
                    name = "legacy" if mode == "whole_body_ik" else mode
                    support[run.name][name] = all_metrics
                if mode.startswith("dynamic_support"):
                    continue
                m = all_metrics["one_to_three_seconds"].copy()
                m["end_3s_root_xy_error_m"] = float(
                    np.linalg.norm(actual[-1, 0, :2] - demo.poses[n, 0, :2])
                )
                if mode == "recorded_packet":
                    m["max_abs_pose_vs_recorded"] = float(
                        np.max(abs(actual - archive_data["actual"][: n + 1]))
                    )
                experiments[mode] = m
        report[run.name] = experiments
    return report, support


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx"))
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt"
        ),
    )
    p.add_argument("--assets", type=Path, default=Path("data/humano_a3"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--clips",
        nargs="+",
        default=DEFAULT_CLIPS,
        help="stems inside checkpoint training library",
    )
    p.add_argument("--video", action="store_true")
    p.add_argument(
        "--a3-runs",
        type=Path,
        help="optional directory of recorded nominal episodes for 1–3 s reference ablations",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pi, hp = load(str(args.checkpoint))
    robot = get_robot(hp["robot"])
    kin = Kinematics(robot, "cpu")
    training = TrainingPlant(robot)
    # Task objects stay outside all three gait paths.
    anchors = {
        "milk": [55, 55, 0.6, 1, 0, 0, 0],
        "table": [55, 55, 0.55, 1, 0, 0, 0],
        "bin": [65, 65, 0.15, 1, 0, 0, 0],
    }
    dex = A3Scene(args.assets, anchors)
    high_friction = A3Scene(args.assets, anchors)
    foot_geoms = [
        i for i in range(dex.model.ngeom) if "_foot" in dex.model.geom(i).name
    ]
    high_friction.model.geom_friction[foot_geoms, 0] = 1.0
    conditions = {
        "training_g1": training,
        "a3_dex3": dex,
        "a3_dex3_sole_mu_1": high_friction,
    }
    policies = {k: Sparse5Controller(args.onnx, v) for k, v in conditions.items()}
    assert not robot.sensing.stateful
    native_models = [s.model for s in (training, dex)]

    def drive_delta(field):
        vals = [
            getattr(m, field)[s.act_indices]
            for m, s in zip(native_models, (training, dex), strict=True)
        ]
        return float(np.abs(vals[0] - vals[1]).max())

    report = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
        "inputs": "same full training FK reference, no IK, feedback, observation noise, action delay or reset noise",
        "sole_sliding_friction": {
            "training_g1": 1.0,
            "a3_dex3": float(dex.model.geom_friction[foot_geoms[0], 0]),
        },
        "max_named_drive_difference": {
            k: drive_delta(k)
            for k in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")
        },
        "clips": {},
    }
    if args.a3_runs:
        approach, support = audit_approach(args.assets, args.a3_runs, args.onnx)
        for filename, comparison in (
            ("a3_approach", approach),
            ("early_support_ablation", support),
        ):
            (args.out / (filename + ".json")).write_text(
                json.dumps(comparison, indent=2, allow_nan=False) + "\n"
            )
    for name in args.clips:
        path = Path(hp["motion_dir"]) / (name + ".npz")
        motion = MotionLib([str(path)], kin, "cpu", load_npz)
        motion.set_interface("sparse5", robot.tracked_bodies)
        ref = torch.cat((motion.kp_p, mat_to_quat(motion.kp_R)), -1).numpy()
        n = len(ref) - 1
        if n < 150:
            raise ValueError(
                "Select a gait clip of at least three seconds for this control"
            )
        mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list()), 30)
        data = {"reference": ref}
        clip = {"source": str(path), "steps": n, "conditions": {}}
        for label, s in conditions.items():
            qpos, actual, result = rollout(s, motion, ref, policies[label], pi, mdp, n)
            clip["conditions"][label] = result
            data[f"{label}_qpos"] = qpos
            data[f"{label}_poses"] = actual
        np.savez_compressed(args.out / (name + ".npz"), **data)
        report["clips"][name] = clip
        (args.out / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            name,
            {
                k: v["one_to_three_seconds"]["roll_error_rms_deg"]
                for k, v in clip["conditions"].items()
            },
            flush=True,
        )
        if args.video:
            ref_qpos = np.tile(training.model.qpos0, (n + 1, 1))
            ref_qpos[:, :7] = ref[:, 0]
            ref_qpos[:, training.q_indices] = motion.q.numpy()
            render(
                args.out / (name + ".mp4"),
                training,
                dex,
                ref_qpos,
                data["training_g1_qpos"],
                data["a3_dex3_qpos"],
            )


if __name__ == "__main__":
    main()
