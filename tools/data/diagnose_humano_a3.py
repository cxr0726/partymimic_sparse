"""Frame-aligned diagnosis of the original three A-3 nominal rollouts.

The baseline and round-0 input folders contain unaugmented, source-clock rollouts.
When the last attempt was the first attempt, its trace is reused. A missing round-0
trace can be generated with collector --rounds 0 --planner legacy --release-mode recorded.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.controller import Sparse5Controller
from partymimic.evokeypoint.demo import load_demo
from partymimic.evokeypoint.ik import WholeBodyIK
from partymimic.evokeypoint.scene import A3Scene
from partymimic.evokeypoint.skill import expand_skill

HZ = 50


def read_run(directory):
    report = json.loads((directory / "report.json").read_text())
    name = "clean.npz" if report["accepted"] else "rejected.npz"
    with np.load(directory / name) as archive:
        needed = (
            "target_world",
            "corrected_world",
            "fk_world",
            "actual",
            "ref_window",
            "milk",
            "hand",
            "task_contact",
            "physics_initial",
            "action",
            "qpos",
        )
        return report, {key: archive[key] for key in needed}


def onset(mask, count=5):
    mask = np.asarray(mask, dtype=bool)
    if len(mask) < count:
        return None
    idx = np.flatnonzero(
        np.convolve(mask.astype(int), np.ones(count, int), "valid") == count
    )
    return int(idx[0]) if len(idx) else None


def norm(value):
    return np.linalg.norm(value, axis=-1)


def roll_deg(poses):
    return Rotation.from_quat(poses[:, 0, 3:], scalar_first=True).as_euler(
        "xyz", degrees=True
    )[:, 0]


def local_wrist(poses):
    pelvis = Rotation.from_quat(poses[:, 0, 3:], scalar_first=True)
    yaw = pelvis.as_euler("xyz")[:, 2]
    return Rotation.from_euler("z", -yaw[:, None]).apply(
        poses[:, 3, :3] - poses[:, 0, :3]
    )


def contact_events(scene, seq):
    """Contact attribution at the same 50 Hz pre-action states saved in the trace."""
    import mujoco as mj

    scene.restore(seq["physics_initial"])
    milk = scene.model.body("milk").id
    first = {}
    wrench = np.empty(6)
    for f, (action, hand) in enumerate(zip(seq["action"], seq["hand"], strict=True)):
        for index, contact in enumerate(scene.data.contact):
            a, b = scene.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if milk not in (a, b):
                continue
            partner = scene.model.body(b if a == milk else a).name
            if partner in first:
                continue
            mj.mj_contactForce(scene.model, scene.data, index, wrench)
            if wrench[0] > 0.05:
                first[partner] = {"frame": f, "normal_N": float(wrench[0])}
        scene.step(action, hand)
    np.testing.assert_allclose(scene.data.qpos, seq["qpos"][-1], atol=1e-7, rtol=0)
    return first


def compare(demo, seq, report, out):
    # State f precedes action f. Trim only the synthetic settling tail for source comparisons.
    n = len(demo.poses)
    static, corrected, fk, actual = (
        seq[key][:n]
        for key in ("target_world", "corrected_world", "fk_world", "actual")
    )
    source = demo.poses
    if seq["hand"].shape[0] < n or not np.array_equal(demo.hand, seq["hand"][:n]):
        raise ValueError(
            "Source-clock comparison requires original unretimed hand commands"
        )
    c = seq["task_contact"][:n]
    b = np.asarray(report["anchors"]["bin"])
    cmd = seq["ref_window"][:n, 0]
    dx = actual[:, 0, :2] - source[:, 0, :2]
    to_bin = seq["milk"][:n, :2] - b[:2]
    data = {"frame": np.arange(n), "time_s": np.arange(n) / HZ}
    data.update(
        pelvis_xy_source_to_static_m=norm(static[:, 0, :2] - source[:, 0, :2]),
        pelvis_xy_static_to_ik_m=norm(fk[:, 0, :2] - static[:, 0, :2]),
        pelvis_xy_ik_to_actual_m=norm(actual[:, 0, :2] - fk[:, 0, :2]),
        pelvis_xy_source_to_actual_m=norm(dx),
        pelvis_drift_x_m=dx[:, 0],
        pelvis_drift_y_m=dx[:, 1],
        wrist_source_to_static_m=norm(static[:, 3, :3] - source[:, 3, :3]),
        wrist_rollback_target_shift_m=norm(corrected[:, 3, :3] - static[:, 3, :3]),
        wrist_target_to_ik_m=norm(fk[:, 3, :3] - corrected[:, 3, :3]),
        wrist_post_ik_offset_m=norm(cmd[:, 3, :3] - fk[:, 3, :3]),
        wrist_ik_to_actual_m=norm(actual[:, 3, :3] - fk[:, 3, :3]),
        wrist_source_to_actual_m=norm(actual[:, 3, :3] - source[:, 3, :3]),
        wrist_heading_local_source_to_actual_m=norm(
            local_wrist(actual) - local_wrist(source)
        ),
        source_milk_hand_N=demo.contact_forces[:, 1],
        milk_left_N=c[:, 0],
        milk_right_N=c[:, 1],
        milk_table_N=c[:, 2],
        milk_bin_N=c[:, 3],
        milk_drift_from_start_m=norm(seq["milk"][:n, :3] - seq["milk"][0, :3]),
        milk_bin_dx_m=to_bin[:, 0],
        milk_bin_dy_m=to_bin[:, 1],
        milk_bin_dz_m=seq["milk"][:n, 2] - b[2],
        hand_cmd=seq["hand"][:n, 1],
    )
    early = slice(HZ, 3 * HZ + 1)
    stages = {}
    for name, poses in (
        ("source", source),
        ("static", static),
        ("ik", fk),
        ("actual", actual),
    ):
        roll = roll_deg(poses)
        data[name + "_pelvis_roll_deg"] = roll
        data[name + "_pelvis_y_m"] = poses[:, 0, 1]
        data[name + "_right_wrist_z_m"] = poses[:, 3, 2]
        stages[name] = {
            "roll_peak_to_peak_deg": float(np.ptp(roll[early])),
            "roll_rms_velocity_deg_s": float(
                np.sqrt(np.mean((np.diff(roll[early]) * HZ) ** 2))
            ),
            "pelvis_world_y_peak_to_peak_m": float(np.ptp(poses[early, 0, 1])),
        }
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(data)
        writer.writerows(zip(*data.values(), strict=True))
    earliest = {
        key: onset(data[key] > 0.05)
        for key in (
            "pelvis_xy_source_to_actual_m",
            "pelvis_xy_static_to_ik_m",
            "pelvis_xy_ik_to_actual_m",
            "wrist_source_to_actual_m",
            "wrist_post_ik_offset_m",
        )
    }
    upright = Rotation.from_quat(actual[:, 0, 3:], scalar_first=True).as_matrix()[
        :, 2, 2
    ]
    close, release = report["close_frame"], report["release_frame"]
    probes = {}
    for t in sorted({50, 100, 150, close, report["rollback_frame"], 500, release}):
        if t < n:
            probes[t] = {
                key: float(data[key][t])
                for key in (
                    "pelvis_xy_source_to_actual_m",
                    "pelvis_drift_x_m",
                    "pelvis_drift_y_m",
                    "wrist_post_ik_offset_m",
                    "wrist_source_to_actual_m",
                    "milk_right_N",
                    "milk_bin_dz_m",
                )
            }
    return {
        "source_frames": n,
        "close_frame": close,
        "release_frame": release,
        "rollback_frame": report["rollback_frame"],
        "first_divergence_over_5cm_for_5_frames": earliest,
        "first_milk_displaced_2p5cm_for_5_frames": onset(
            data["milk_drift_from_start_m"] > 0.025
        ),
        "first_right_hand_contact_above_0p05N": onset(c[:, 1] > 0.05, 1),
        "first_held_xy_over_bin": onset(
            (np.max(abs(to_bin), axis=1) <= 0.12) & (c[:, 1] > 0.05), 1
        ),
        "first_unstable_or_fallen": onset(
            (actual[:, 0, 2] <= 0.34) | (upright <= 0.4), 1
        ),
        "first_deep_unexpected_contact": onset(c[:, 5] >= 0.012, 1),
        "between_1_and_3_seconds": stages,
        "sampled_frames": probes,
    }, data


def simulate_open(scene, seq, ctrl, frame, bin_pos, *, capture=False):
    """Run 1.2 s with only the right finger command changed, keeping the ONNX closed loop."""
    settled, unheld, upright = [], [], []
    states = [scene.data.qpos.copy()] if capture else []
    for step in range(frame, frame + 60):
        k = min(step, len(seq["hand"]) - 1)
        hand = seq["hand"][k].copy()
        hand[1] = 0.0
        scene.step(ctrl.act(seq["ref_window"][k]), hand)
        settled.append(scene.in_bin())
        unheld.append(scene.contacts()["milk_right"] <= 0.05)
        root = scene.keypoints()[0]
        upright.append(
            root[2] > 0.34
            and Rotation.from_quat(root[3:], scalar_first=True).as_matrix()[2, 2] > 0.4
        )
        if capture:
            states.append(scene.data.qpos.copy())
    return {
        "stable_free_drop": bool(
            all(settled[-10:]) and all(unheld[-10:]) and all(upright)
        ),
        "standing_throughout": bool(all(upright)),
        "initial_milk_bin_offset_xyz_m": (seq["milk"][frame, :3] - bin_pos).tolist(),
        "final_milk_bin_offset_xyz_m": (scene.anchors()["milk"][:3] - bin_pos).tolist(),
    }, states


def early_open(scene, seq, report, onnx):
    """Fork the exact saved physics and policy history, replacing only right-hand closure.

    At each fork the body continues closed-loop tracking the baseline's saved reference packets.
    Evaluate 1.2 s of free release (the last ten steps must have bin contact and a free hand).
    """
    close, release = report["close_frame"], report["release_frame"]
    bin_pos = np.asarray(report["anchors"]["bin"][:3])
    over = (abs(seq["milk"][:, :2] - bin_pos[:2]) <= 0.12).all(axis=1)
    first = onset(
        over[close:release] & (seq["task_contact"][close:release, 1] > 0.05), 1
    )
    if first is None:
        return {}
    first += close
    candidates = set(range(first, release + 1, 25)) | {first, 500, 550, 600, release}
    ctrl = Sparse5Controller(onnx, scene)
    scene.restore(seq["physics_initial"])
    results = {}
    earliest_ok = None
    for f in range(release + 1):
        if f >= first and (f in candidates or (earliest_ok is None and over[f])):
            before, history = scene.snapshot(), ctrl.snapshot()
            results[f], _ = simulate_open(scene, seq, ctrl, f, bin_pos)
            if results[f]["stable_free_drop"] and earliest_ok is None:
                earliest_ok = f
            scene.restore(before)
            ctrl.restore(history)
        action = ctrl.act(seq["ref_window"][f])
        np.testing.assert_allclose(action, seq["action"][f], atol=1e-6, rtol=0)
        scene.step(action, seq["hand"][f])
    return {
        "first_held_xy_over_bin": first,
        "earliest_successful_tested_over_bin_frame": earliest_ok,
        "original_release": release,
        "branches": results,
    }


class DoubleSupportComIK(WholeBodyIK):
    """Same stance pins, bounds and collision rows; exclude single-support static CoM rows."""

    def _constraints(self, stance_poses):
        return super()._constraints(
            stance_poses[:0] if len(stance_poses) == 1 else stance_poses
        )


def gait_ablation(scene, seq, skill, report, onnx):
    """Control the single-support CoM constraint as the only experimental variable."""
    ref = expand_skill(skill)
    ctrl = Sparse5Controller(onnx, scene)
    last = 3 * HZ
    if report["close_frame"] - 110 < last:
        raise ValueError(
            "Expected the original wrist feedback ramp to be inactive through 3 seconds"
        )
    result = {}
    for mode, solver in (
        ("original", WholeBodyIK),
        ("double_support_com", DoubleSupportComIK),
    ):
        scene.restore(seq["physics_initial"])
        ctrl.reset()
        stop = last + ctrl.future + 1
        feasible, _ = solver(scene.model).solve(
            ref.poses[:stop], ref.stance[:stop], scene.data.qpos.copy()
        )
        actual = []
        for frame in range(last + 1):
            pose = scene.keypoints()
            actual.append(pose)
            window = feasible[frame : frame + ctrl.future + 1].copy()
            correction_v = np.clip(3 * (window[0, 0, :2] - pose[0, :2]), -0.3, 0.3)
            window[:, :, :2] += (
                np.arange(ctrl.future + 1)[:, None, None] / HZ * correction_v
            )
            scene.step(ctrl.act(window), ref.hand[frame])
        actual = np.array(actual)
        if mode == "original":
            np.testing.assert_allclose(
                actual, seq["actual"][: last + 1], atol=1e-7, rtol=0
            )
        span = slice(HZ, last + 1)
        roll = roll_deg(actual)[span]
        delta = actual[span, 0, :2] - ref.poses[span, 0, :2]
        result[mode] = {
            "pelvis_xy_rmse_vs_distilled_m": float(np.sqrt(np.mean(norm(delta) ** 2))),
            "roll_peak_to_peak_deg": float(np.ptp(roll)),
            "roll_rate_rms_deg_s": float(np.sqrt(np.mean((np.diff(roll) * HZ) ** 2))),
            "pelvis_world_y_peak_to_peak_m": float(np.ptp(actual[span, 0, 1])),
        }
    return result


def render_release_comparison(scene, seq, report, onnx, path):
    """Re-simulate three original episode 1 forks and align their independent clocks at open."""
    import imageio.v2 as imageio
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont

    forks = (490, 500, 515)
    lead = 15
    ctrl = Sparse5Controller(onnx, scene)
    scene.restore(seq["physics_initial"])
    bin_pos = np.array(report["anchors"]["bin"][:3])
    panels = []
    for f in range(forks[-1] + 1):
        if f in forks:
            np.testing.assert_allclose(
                scene.data.qpos, seq["qpos"][f], atol=1e-7, rtol=0
            )
            before, history = scene.snapshot(), ctrl.snapshot()
            result, states = simulate_open(scene, seq, ctrl, f, bin_pos, capture=True)
            panels.append(
                (f, result, np.concatenate([seq["qpos"][f - lead : f], states]))
            )
            scene.restore(before)
            ctrl.restore(history)
        action = ctrl.act(seq["ref_window"][f])
        np.testing.assert_allclose(action, seq["action"][f], atol=1e-6, rtol=0)
        scene.step(action, seq["hand"][f])

    width, height = 432, 350
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = bin_pos + [0, 0.05, 0.20]
    cam.distance, cam.azimuth, cam.elevation = 1.17, 340, -23
    title_font = ImageFont.truetype("DejaVuSans.ttf", 19)
    text_font = ImageFont.truetype("DejaVuSans.ttf", 16)
    mono = ImageFont.truetype("DejaVuSansMono.ttf", 16)
    with (
        mj.Renderer(scene.model, height=height, width=width) as renderer,
        imageio.get_writer(
            str(path), fps=HZ // 2, codec="libx264", quality=8, macro_block_size=2
        ) as writer,
    ):
        for i in range(len(panels[0][2])):
            dt = (i - lead) / HZ
            frame = Image.new("RGB", (width * 3, height + 106), (23, 33, 45))
            text = ImageDraw.Draw(frame)
            text.text(
                (10, 6),
                "A-3  /  Episode 000001   ·   original sparse5   ·   0.5× playback",
                font=text_font,
                fill="white",
            )
            text.text(
                (width * 3 - 267, 6),
                f"Time from open  {dt:+.2f} s",
                font=mono,
                fill="white",
            )
            for col, (f, result, qpos) in enumerate(panels):
                x = col * width
                scene.data.qpos[:] = qpos[i]
                mj.mj_forward(scene.model, scene.data)
                renderer.update_scene(scene.data, camera=cam)
                frame.paste(Image.fromarray(renderer.render()), (x, 65))
                text.text(
                    (x + 10, 34),
                    f"Open at {f / HZ:.2f} s",
                    font=title_font,
                    fill="white",
                )
                if i < lead:
                    status, color = "Right hand closed", (212, 222, 232)
                elif i < len(qpos) - 10:
                    status, color = "Open command active", (249, 211, 139)
                elif result["stable_free_drop"]:
                    status, color = "Final check  ·  in bin", (147, 229, 178)
                else:
                    status, color = "Final check  ·  outside bin", (255, 167, 149)
                text.text((x + 10, height + 76), status, font=text_font, fill=color)
                text.text(
                    (x + width - 121, height + 76),
                    f"t={f / HZ + dt:5.2f} s",
                    font=mono,
                    fill="white",
                )
            writer.append_data(np.asarray(frame))
    return {f: result for f, result, _ in panels}


def render_comparison(assets, episode, optimized, old, scene, path):
    """Three synchronized, unretimed states shown on the same camera through the common end."""
    import imageio.v2 as imageio
    import mujoco as mj
    import pyarrow.parquet as pq
    from PIL import Image, ImageDraw, ImageFont

    from partymimic.evokeypoint.demo import _source_model

    report, updated = read_run(optimized)
    if report["source_episode"] != 1 or report["seed"] is not None:
        raise ValueError("Expected a nominal episode 1 rollout")
    model = scene.model
    source = _source_model(
        (assets / "resources").resolve(), report["anchors"], report["table_size"]
    )
    col = pq.read_table(episode, columns=["sim.qpos"])["sim.qpos"].combine_chunks()
    qraw = col.values.to_numpy().reshape(-1, col.type.list_size)
    source_q = np.empty((len(qraw), model.nq))
    if (source.nq, source.njnt) != (model.nq, model.njnt):
        raise ValueError("Source and scene must have the same named joint state")
    for j in range(source.njnt):
        dest = model.joint(source.joint(j).name).id
        width = 7 if source.jnt_type[j] == mj.mjtJoint.mjJNT_FREE else 1
        a, b = source.jnt_qposadr[j], model.jnt_qposadr[dest]
        source_q[:, b : b + width] = qraw[:, a : a + width]
    _, baseline = old
    poses = [source_q, baseline["qpos"], updated["qpos"]]
    common_frames = min(map(len, poses))
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [-0.57, -0.09, 0.65]
    cam.distance, cam.azimuth, cam.elevation = 2.15, 133, -12
    width, height = 424, 352
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    title_font = ImageFont.truetype("DejaVuSans.ttf", 18)
    streams = (
        "HUMANO  /  recorded FK",
        "sparse5  /  original",
        "sparse5  /  optimized",
    )
    recorded = int(old[0]["release_frame"])
    # State f precedes action f; the final frame has no new control command.
    control = (baseline["hand"], baseline["hand"], updated["hand"])
    with (
        mj.Renderer(model, height=height, width=width) as renderer,
        imageio.get_writer(
            str(path), fps=HZ, codec="libx264", quality=8, macro_block_size=2
        ) as writer,
    ):
        for f in range(common_frames):
            frame = Image.new("RGB", (width * 3, height + 70), (20, 30, 42))
            text = ImageDraw.Draw(frame)
            for i, qpos in enumerate(poses):
                scene.data.qpos[:] = qpos[f]
                mj.mj_forward(model, scene.data)
                renderer.update_scene(scene.data, camera=cam)
                frame.paste(Image.fromarray(renderer.render()), (i * width, 35))
                ref_release = recorded if i < 2 else report["release_frame"]
                closed = control[i][min(f, len(control[i]) - 1), 1] >= 0.5
                text.text((i * width + 8, 7), streams[i], font=title_font, fill="white")
                text.text(
                    (i * width + 8, height + 43),
                    f"t={f / HZ:.2f} s  |  right {'closed' if closed else 'open'}  |  release {ref_release / HZ:.2f} s",
                    font=font,
                    fill=(223, 234, 244),
                )
            writer.append_data(np.asarray(frame))
    return {
        "frames": common_frames,
        "last_frame": common_frames - 1,
        "last_state_time_s": (common_frames - 1) / HZ,
        "fps": HZ,
        "release_frames": [recorded, recorded, report["release_frame"]],
    }


def draw(traces, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        3, 3, figsize=(13.8, 8.2), sharex="col", layout="constrained"
    )
    for ep, (data, report) in enumerate(traces):
        t = data["time_s"]
        axes[0, ep].set_title(f"A-3 episode {ep:06d} · first attempt")
        for metric, color, legend in (
            ("pelvis_xy_source_to_actual_m", "#0c7c75", "pelvis XY |actual − source|"),
            ("pelvis_xy_static_to_ik_m", "#d68628", "pelvis XY |IK − distilled|"),
            ("wrist_post_ik_offset_m", "#b14668", "right wrist post-IK offset"),
        ):
            axes[0, ep].plot(
                t, data[metric] * 100, linewidth=1.2, color=color, label=legend
            )
        # A logarithmic-like y scale keeps centimetre-level divergence visible before falls.
        axes[0, ep].set_yscale("symlog", linthresh=5)
        axes[0, ep].set_ylim(0, 800)
        for stage, color in (
            ("source", "#3775a5"),
            ("ik", "#d68628"),
            ("actual", "#343535"),
        ):
            axes[1, ep].plot(
                t,
                data[stage + "_pelvis_roll_deg"],
                linewidth=1.1,
                color=color,
                label=stage,
            )
        for metric, color, label in (
            ("milk_right_N", "#3775a5", "right fingers"),
            ("milk_left_N", "#b14668", "left fingers"),
        ):
            axes[2, ep].plot(t, data[metric], linewidth=1.1, color=color, label=label)
        for ax in axes[:, ep]:
            ax.axvspan(1, 3, color="#d3d7d7", alpha=0.35)
            ax.axvline(
                report["close_frame"] / HZ, linestyle="--", color="#66706c", lw=0.9
            )
            ax.axvline(
                report["release_frame"] / HZ, linestyle=":", color="#66706c", lw=0.9
            )
            ax.grid(lw=0.35, alpha=0.5)
        axes[2, ep].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Position error (cm)")
    axes[1, 0].set_ylabel("Pelvis roll (degrees)")
    axes[2, 0].set_ylabel("Carton contact (N)")
    for i in range(3):
        axes[i, 1].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        "Original 50 Hz clock · grey = 1–3 s · dashed = close · dotted = release"
    )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("data/humano_a3"))
    parser.add_argument(
        "--baseline", type=Path, default=Path("results/humano_a3/validated/nominal")
    )
    parser.add_argument(
        "--first-dir",
        type=Path,
        default=Path("results/humano_a3/stability/diagnostics/attempt0"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/humano_a3/stability/diagnostics")
    )
    parser.add_argument(
        "--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx")
    )
    parser.add_argument(
        "--early-open",
        action="store_true",
        help="also run episode 1 counterfactual release forks",
    )
    parser.add_argument(
        "--gait-ablation",
        action="store_true",
        help="re-run the 1–3 s gait with only the single-support static CoM constraint disabled",
    )
    parser.add_argument(
        "--comparison-run",
        type=Path,
        help="render synchronized episode 1 source, baseline, and this optimized nominal run",
    )
    parser.add_argument(
        "--release-video-only",
        action="store_true",
        help="render only the archived episode 1 release forks at 9.80, 10.00 and 10.30 seconds",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.release_video_only:
        report, seq = read_run(args.baseline / "episode_000001")
        scene = A3Scene(args.assets, report["anchors"], table_size=report["table_size"])
        path = args.out / "episode_000001_release_forks.mp4"
        print(
            json.dumps(
                render_release_comparison(scene, seq, report, args.onnx, path), indent=2
            )
        )
        return
    traces = []
    summaries = {}
    for ep in range(3):
        name = f"episode_{ep:06d}"
        demo = load_demo(next((args.assets / "train").rglob(name + ".parquet")))
        last_report, last_seq = read_run(args.baseline / name)
        attempts = {"first": (last_report, last_seq)}
        if len(last_report["checks"]) > 1:
            attempts["first"] = read_run(args.first_dir / name)
            attempts["last"] = (last_report, last_seq)
        summaries[name] = {}
        for stage, (report, seq) in attempts.items():
            if stage == "first":
                np.testing.assert_allclose(
                    report["checks"][0]["wrist_error_m"],
                    last_report["checks"][0]["wrist_error_m"],
                    atol=1e-7,
                    rtol=0,
                )
            scene = A3Scene(
                args.assets, report["anchors"], table_size=report["table_size"]
            )
            results, data = compare(
                demo, seq, report, args.out / (name + "_" + stage + ".csv")
            )
            results["first_measured_carton_contact_by_body"] = contact_events(
                scene, seq
            )
            results["physical_checks"] = report["replay"]["checks"]
            summaries[name][stage] = results
            if args.gait_ablation and stage == "first":
                skill_path = args.assets / "skills" / (name + ".json")
                results["single_support_com_ablation_1_to_3_seconds"] = gait_ablation(
                    scene, seq, json.loads(skill_path.read_text()), report, args.onnx
                )
            if stage == "first":
                traces.append((data, report))
            if args.comparison_run and stage == "first" and ep == 1:
                source_path = next((args.assets / "train").rglob(name + ".parquet"))
                video_path = args.out / "episode_000001_source_old_optimized.mp4"
                results["comparison_video"] = render_comparison(
                    args.assets,
                    source_path,
                    args.comparison_run,
                    (report, seq),
                    scene,
                    video_path,
                )
            if args.early_open and stage == "first" and ep == 1:
                release_result = early_open(scene, seq, report, args.onnx)
                (args.out / "early_release.json").write_text(
                    json.dumps(release_result, indent=2) + "\n"
                )
    (args.out / "comparison.json").write_text(json.dumps(summaries, indent=2) + "\n")
    draw(traces, args.out / "source_vs_rollout.png")


if __name__ == "__main__":
    main()
