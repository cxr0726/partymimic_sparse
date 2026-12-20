"""Synchronized VLA training exporter (Parquet + 640x360 MP4) for validated L-9 episodes."""

from __future__ import annotations

import gc
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from ..controller import Sparse5Controller
from ..ik import rotation
from ..openlambda_adapter import (
    ACTION_DIM,
    ACTION_SPACE_NAME,
    CHUNK_FRAMES,
    COORDINATE_CONTRACT,
    IMPEL_DIM,
    NORMALIZATION_CONTRACT,
    PROPRIO_DIM,
    RAW_PROPRIO_DIM,
    encode_chunk_numpy,
    load_sparse5_parquet,
)
from ..scene import HAND_CLOSED
from ..vla_chunk import ReplayChunkSource
from .collector import FUTURE, _transform_pose_se2
from .demo import TASK, extract_l9_skill
from .scene import L9Scene
from .tabletop import START_FILE, TABLETOP_MODE, OperationStart, joint_offsets

EGO_WIDTH = 640
EGO_HEIGHT = 360
CONTROL_HZ = 50
VIDEO_KEY = "observation.images.ego_view"
IMPEL_CHANNEL_NAMES = ("torso", "arms", "wrists", "hands", "base", "feet_ankles")
STAGE_NAMES = (
    "approach",
    "stage1a_lift",
    "stage1b_carry_walk",
    "stage1c_place",
    "stage2_apple",
    "settle_tail",
)


def ego_video_writer(path: Path):
    """Shared 50 Hz encoding for full trajectories, tabletop variants and repairs."""
    import imageio.v2 as imageio

    return imageio.get_writer(
        str(path),
        fps=CONTROL_HZ,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        pixelformat="yuv420p",
        ffmpeg_params=["-g", "15", "-threads", "2"],
    )


def ego_video_feature():
    return {
        "dtype": "video",
        "shape": [EGO_HEIGHT, EGO_WIDTH, 3],
        "names": ["height", "width", "channel"],
        "video_info": {
            "video.fps": float(CONTROL_HZ),
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.height": EGO_HEIGHT,
            "video.width": EGO_WIDTH,
        },
    }


def _joint_groups(joint_names: Sequence[str]) -> dict[str, np.ndarray]:
    groups = {"torso": [], "arms": [], "wrists": [], "base_legs": []}
    for i, name in enumerate(joint_names):
        if "waist" in name:
            groups["torso"].append(i)
        elif "wrist" in name:
            groups["wrists"].append(i)
        elif "shoulder" in name or "elbow" in name:
            groups["arms"].append(i)
        else:
            groups["base_legs"].append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in groups.items()}


def _measured_hand_closure(scene: L9Scene) -> np.ndarray:
    """Project measured 7-DoF Dex3 finger positions onto [0, 1] open/close scalar per hand."""
    q_hand = np.asarray(scene.data.qpos[scene.hand_q], dtype=np.float64)  # (2, 7)
    closed = np.broadcast_to(np.asarray(HAND_CLOSED, dtype=np.float64), q_hand.shape)
    denom = np.maximum(np.sum(closed**2, axis=1), 1e-8)
    proj = np.sum(q_hand * closed, axis=1) / denom
    return np.clip(proj, 0.0, 1.0).astype(np.float32)


def _camera_pose_world(scene: L9Scene, cam_id: int) -> np.ndarray:
    pos = scene.data.cam_xpos[cam_id]
    mat = scene.data.cam_xmat[cam_id].reshape(3, 3)
    quat = Rotation.from_matrix(mat).as_quat(scalar_first=True)
    return np.concatenate((pos, quat)).astype(np.float32)


def compute_impel_engagement(
    scene: L9Scene,
    contacts: dict[str, Any],
    joint_groups: dict[str, np.ndarray],
    prev_kp: np.ndarray | None,
    cur_kp: np.ndarray,
    prev_hand: np.ndarray | None,
    cur_hand: np.ndarray,
    cmd_hand: np.ndarray,
    *,
    dt: float = 0.02,
) -> np.ndarray:
    """Compute MuJoCo-GT 6-channel IMPEL engagement in [0, 1].

    Channels: [0: torso, 1: arms, 2: wrists, 3: hands, 4: base, 5: feet_ankles].
    Combines GT MuJoCo contact forces (`contacts['forces']`, hand-object forces, foot-ground
    loads) with kinematic activity rates so each channel cleanly reflects active involvement.
    """
    d = scene.data
    qvel = d.qvel[scene.v_indices]
    root_lin = d.qvel[scene.root_vadr : scene.root_vadr + 3]
    root_ang = d.qvel[scene.root_vadr + 3 : scene.root_vadr + 6]
    forces = np.asarray(contacts["forces"], dtype=float)
    foot_g = np.asarray(contacts["foot_ground_N"], dtype=float)

    # 0: Torso (waist joint speed + torso angular speed + torso contact)
    waist_spd = float(np.linalg.norm(qvel[joint_groups["torso"]])) if len(joint_groups["torso"]) else 0.0
    torso_kin = np.clip(waist_spd / 0.8 + float(np.linalg.norm(root_ang[:2])) / 0.8, 0.0, 1.0)
    torso_f = np.clip(forces[0] / 5.0, 0.0, 1.0)
    e_torso = max(torso_kin, torso_f)

    # 1: Arms (shoulder + elbow joint speed + arm contact)
    arm_spd = float(np.linalg.norm(qvel[joint_groups["arms"]])) if len(joint_groups["arms"]) else 0.0
    arm_kin = np.clip(arm_spd / 1.5, 0.0, 1.0)
    arm_f = np.clip(forces[1] / 5.0, 0.0, 1.0)
    e_arms = max(arm_kin, arm_f)

    # 2: Wrists (body-relative wrist velocity + wrist joint speed + wrist contact)
    wrist_j_spd = float(np.linalg.norm(qvel[joint_groups["wrists"]])) if len(joint_groups["wrists"]) else 0.0
    if prev_kp is not None:
        rel_cur = cur_kp[2:4, :3] - cur_kp[0:1, :3]
        rel_prev = prev_kp[2:4, :3] - prev_kp[0:1, :3]
        w_vel = float(np.linalg.norm((rel_cur - rel_prev) / dt, axis=1).max())
    else:
        w_vel = 0.0
    wrist_kin = np.clip(w_vel / 0.35 + wrist_j_spd / 2.0, 0.0, 1.0)
    wrist_f = np.clip(forces[2] / 2.0, 0.0, 1.0)
    e_wrists = max(wrist_kin, wrist_f)

    # 3: Hands (object-hand contact force + active closure / opening velocity)
    if "object_hand_N" in contacts:
        obj_hand_N = float(contacts["object_hand_N"])
    else:
        obj_hand_N = (
            float(contacts["basket_left"])
            + float(contacts["basket_right"])
            + float(contacts["apple_left"])
            + float(contacts["apple_right"])
        )
    hand_f = np.clip(max(obj_hand_N, forces[3]) / 2.0, 0.0, 1.0)
    hand_rate = (
        float(np.max(np.abs(cur_hand - prev_hand)) / dt) if prev_hand is not None else 0.0
    )
    hand_cmd_active = float(np.max(cmd_hand))
    e_hands = max(hand_f, float(np.clip(hand_rate / 1.5, 0.0, 1.0)), 0.7 * hand_cmd_active)

    # 4: Base (pelvis horizontal/vertical velocity + yaw speed + base contact)
    base_spd = float(np.linalg.norm(root_lin[:2])) / 0.25 + abs(float(root_lin[2])) / 0.15 + abs(float(root_ang[2])) / 0.45
    e_base = max(float(np.clip(base_spd, 0.0, 1.0)), float(np.clip(forces[4] / 5.0, 0.0, 1.0)))

    # 5: Feet / Ankles (ankle swing speed + unilateral stepping unloading)
    if prev_kp is not None:
        ank_vel = float(np.linalg.norm((cur_kp[4:6, :3] - prev_kp[4:6, :3]) / dt, axis=1).max())
    else:
        ank_vel = 0.0
    total_foot = float(foot_g.sum())
    unloaded = 1.0 if float(foot_g.min()) < 20.0 else 0.0
    load_asym = abs(float(foot_g[0] - foot_g[1])) / max(total_foot, 1.0)
    e_feet = max(
        float(np.clip(ank_vel / 0.35, 0.0, 1.0)),
        unloaded,
        float(np.clip((load_asym - 0.35) / 0.55, 0.0, 1.0)),
    )

    return np.clip(
        np.array([e_torso, e_arms, e_wrists, e_hands, e_base, e_feet], dtype=np.float32),
        0.0,
        1.0,
    )


def compute_stage_ids(num_frames: int, report: dict[str, Any]) -> np.ndarray:
    """Assign each 50 Hz frame to an L-9 stage id (0..5)."""
    sp = report.get("spawn", {})
    st = report.get("stages", {})
    manip_start = int(sp.get("manip_start_frame", 0))
    carry_start = int(st.get("carry_start_frame", sp.get("carry_start_frame", manip_start)))
    carry_arr = int(st.get("carry_arrival_frame", sp.get("carry_arrival_frame", carry_start)))
    b_rel = int(st.get("basket_release_frame", carry_arr))
    a_rel = int(st.get("apple_release_frame", num_frames - 1))

    stage = np.zeros(num_frames, dtype=np.int32)
    idx = np.arange(num_frames)
    stage[(idx >= manip_start) & (idx < carry_start)] = 1
    stage[(idx >= carry_start) & (idx < carry_arr)] = 2
    stage[(idx >= carry_arr) & (idx < b_rel + 25)] = 3
    stage[(idx >= b_rel + 25) & (idx <= a_rel + 15)] = 4
    stage[idx > a_rel + 15] = 5
    return stage


def build_l9_scene_from_report(
    skill: dict[str, Any], report: dict[str, Any], asset_root: Path | str, *, reuse_scene=None,
) -> L9Scene:
    """Deterministically reconstruct the exact L9Scene initial state from report.json."""
    initial = skill["initial"]
    demo_anchors = {
        k: np.asarray(v, dtype=float) for k, v in initial["anchors"].items()
    }
    table_size = np.asarray(initial["scene"]["table_size"], dtype=float)
    base_root_demo = np.asarray(initial["root_pose"], dtype=float).copy()
    rd = report["randomization"]

    table_act = demo_anchors["table"].copy()
    table_act[:2] += np.asarray(rd["table_offset_xy_m"], dtype=float)
    table_act[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(rd["table_yaw_deg"])))
        * rotation(demo_anchors["table"][3:7])
    ).as_quat(scalar_first=True)

    basket_act = demo_anchors["basket"].copy()
    basket_act[:2] += np.asarray(rd["basket_offset_xy_m"], dtype=float)
    basket_act[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(rd["basket_yaw_deg"])))
        * rotation(demo_anchors["basket"][3:7])
    ).as_quat(scalar_first=True)

    apple_in_table = _transform_pose_se2(
        demo_anchors["apple"], demo_anchors["table"], table_act
    )
    table_rot = rotation(table_act[3:7]).as_matrix()
    apple_act = apple_in_table.copy()
    apple_off = rd["apple_offset_xy_m"]
    apple_act[:3] += table_rot @ np.array([float(apple_off[0]), float(apple_off[1]), 0.0])
    anchors = {"table": table_act, "basket": basket_act, "apple": apple_act}

    base_root_in_basket = _transform_pose_se2(
        base_root_demo, demo_anchors["basket"], basket_act
    )
    spawn_root = base_root_in_basket.copy()
    basket_rot = rotation(basket_act[3:7]).as_matrix()
    start_off = rd["start_offset_xy_m"]
    spawn_root[:2] += (
        basket_rot @ np.array([float(start_off[0]), float(start_off[1]), 0.0])
    )[:2]
    spawn_root[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(rd["start_yaw_deg"])))
        * rotation(base_root_in_basket[3:7])
    ).as_quat(scalar_first=True)

    scene = reuse_scene
    if scene is None:
        scene = L9Scene(asset_root, anchors, table_size=table_size)
    else:
        if not np.array_equal(scene.table_size, table_size):
            raise ValueError("Reusing a scene requires the same table dimensions")
        scene.set_layout(anchors)
    scene.reset(
        spawn_root,
        initial["joint_pos"],
        initial["hand"],
        np.zeros(6),
        np.zeros(29),
    )
    return scene


def _validate_run_for_vla_export(run_dir: Path) -> tuple[dict[str, Any], ReplayChunkSource]:
    report_path = run_dir / "report.json"
    ref_path = run_dir / "reference_1d.npz"
    if not report_path.is_file() or not ref_path.is_file():
        raise FileNotFoundError(f"Expected report.json and reference_1d.npz in {run_dir}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("accepted"):
        raise ValueError(f"{run_dir.name} is not accepted")
    if not report.get("deterministic"):
        raise ValueError(f"{run_dir.name} failed deterministic replay")
    if not report.get("reference_certificate", {}).get("passed"):
        raise ValueError(f"{run_dir.name} failed FK certificate")
    if float(report.get("interfoot_peak_200hz_N", 999.0)) > 1.0:
        raise ValueError(f"{run_dir.name} exceeded 1.0 N interfoot force")
    if (
        report.get("search_backend") == "torch_cuda_fp32"
        and not report.get("cpu_certification", {}).get("passed")
    ):
        raise ValueError(f"{run_dir.name} must pass CPU ONNX certification before export")
    vla = report.get("vla_replay", {})
    variants = vla.get("variants", {})
    if not (
        vla.get("evaluated")
        and vla.get("passed")
        and variants.get("50_15", {}).get("passed")
        and variants.get("50_20", {}).get("passed")
    ):
        raise ValueError(
            f"{run_dir.name} must pass both 50/15 and 50/20 VLA chunk replays before export"
        )
    source = ReplayChunkSource(ref_path)
    return report, source


def _export_segment(report, frames):
    """Support both legacy full references and self-contained tabletop suffixes."""
    if "p1a" not in report:
        if report.get("mode") == TABLETOP_MODE:
            raise ValueError("Missing tabletop metadata")
        return 0, {}
    pair = report["p1a"]
    start = int(pair["start_frame"])
    stages = report["stages"]
    standalone = report.get("mode") == TABLETOP_MODE
    offset = 0 if standalone else start
    if not (
        stages["basket_release_frame"] + 25 <= start < stages["apple_grasp_frame"]
        < stages["apple_release_frame"] < frames + start - offset
        and pair["same_state"]
        and report["vla_replay"]["start_frame"] == offset
    ):
        raise ValueError("Invalid P1-A cut or missing operation replay")
    segment = {
        "parent_case": pair["parent_case"],
        "parent_episode_index": pair["parent_episode_index"],
        "parent_frame": start,
        "apple_hand": stages["apple_hand"],
        "apple_delta_table_xy_m": pair["apple_delta_table_xy_m"],
        "apple_grasp_frame": stages["apple_grasp_frame"] - start,
        "apple_release_frame": stages["apple_release_frame"] - start,
    }
    if standalone:
        joint_offsets([pair["apple_delta_table_xy_m"], pair["basket_delta_table_xy_m"]])
        segment.update(
            mode=TABLETOP_MODE,
            basket_delta_table_xy_m=pair["basket_delta_table_xy_m"],
            target_shifts_cmd_m=pair["target_shifts_cmd_m"],
            ik=pair["ik"],
        )
    return offset, segment


def _fixed_list_array(arr: np.ndarray) -> pa.Array:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D float32 matrix, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Refusing to write non-finite values to Parquet.")
    return pa.FixedSizeListArray.from_arrays(pa.array(arr.ravel(), type=pa.float32()), arr.shape[1])


def export_l9_episode(
    run_dir: Path | str,
    *,
    data_root: Path | str,
    onnx: Path | str,
    out_root: Path | str,
    episode_index: int,
    task_index: int = 0,
    render_rgb: bool = True,
) -> dict[str, Any]:
    """Deterministically replay one 50/15 & 50/20 validated L-9 run and export Parquet + MP4."""
    run_dir = Path(run_dir)
    data_root = Path(data_root)
    out_root = Path(out_root)
    report, source = _validate_run_for_vla_export(run_dir)

    src_ep = int(report["episode_index"])
    skill_path = data_root / "skills" / f"episode_{src_ep:06d}.json"
    if not skill_path.exists():
        parquet = (
            data_root
            / f"train/long/{TASK}/data/chunk-000/episode_{src_ep:06d}.parquet"
        )
        extract_l9_skill(parquet, skill_path)
    skill = json.loads(skill_path.read_text(encoding="utf-8"))

    scene = build_l9_scene_from_report(skill, report, data_root)
    controller = Sparse5Controller(onnx, scene)
    controller.reset()
    cam_id = mj.mj_name2id(scene.model, mj.mjtObj.mjOBJ_CAMERA, "ego")
    if cam_id < 0:
        raise RuntimeError("Missing 'ego' camera in L9Scene model")
    j_groups = _joint_groups(scene.robot.joint_names)

    cmd = np.asarray(source.command, dtype=np.float64)
    hand = np.asarray(source.hand, dtype=np.float64)
    archived_pelvis = np.asarray(source.measured, dtype=np.float64)
    n_frames = len(cmd)
    start, segment = _export_segment(report, n_frames)
    parent_offset = 0
    prev_kp = prev_hand = None
    if report.get("mode") == TABLETOP_MODE:
        initial = OperationStart.load(run_dir / START_FILE)
        initial.restore(scene, controller)
        parent_offset = segment["parent_frame"]
        prev_kp, prev_hand = initial.previous_kp, initial.previous_hand
        for name in ("basket", "apple"):
            if not np.allclose(
                scene.data.body(name).xpos, report["p1a"][f"{name}_center_w"], atol=1e-9, rtol=0
            ):
                raise ValueError(f"Tabletop snapshot does not match {name} layout")

    # Preallocate synchronized observation buffers
    obs_proprio = np.empty((n_frames, RAW_PROPRIO_DIM), dtype=np.float32)
    obs_qvel = np.empty((n_frames, 29), dtype=np.float32)
    obs_base_ang = np.empty((n_frames, 3), dtype=np.float32)
    obs_base_lin = np.empty((n_frames, 3), dtype=np.float32)
    obs_hand_q = np.empty((n_frames, 14), dtype=np.float32)
    obs_meas_pelvis = np.empty((n_frames, 7), dtype=np.float32)
    obs_meas_kp = np.empty((n_frames, 6, 7), dtype=np.float32)
    obs_meas_cam = np.empty((n_frames, 7), dtype=np.float32)
    impel = np.empty((n_frames, IMPEL_DIM), dtype=np.float32)

    chunk_id = episode_index // 1000
    parquet_path = (
        out_root / f"data/chunk-{chunk_id:03d}/episode_{episode_index:06d}.parquet"
    )
    video_path = (
        out_root
        / f"videos/chunk-{chunk_id:03d}/{VIDEO_KEY}/episode_{episode_index:06d}.mp4"
    )
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    renderer = None
    writer = None
    if render_rgb:
        renderer = mj.Renderer(scene.model, height=EGO_HEIGHT, width=EGO_WIDTH)
        writer = ego_video_writer(video_path)

    max_pelvis_sync_err = 0.0
    try:
        for f in range(n_frames):
            d = scene.data
            kp = scene.keypoints()
            sync_err = float(np.max(np.abs(kp[0] - archived_pelvis[f])))
            max_pelvis_sync_err = max(max_pelvis_sync_err, sync_err)
            if sync_err > 1e-5:
                raise RuntimeError(
                    f"Determinism drift at frame {f} for {run_dir.name}: "
                    f"pelvis diff {sync_err:.3e} m > 1e-5"
                )

            cur_hand = _measured_hand_closure(scene)
            pelvis_rot = d.xmat[scene.body_ids[0]].reshape(3, 3)
            proj_grav_b = (-pelvis_rot[2]).astype(np.float32)
            q_body = d.qpos[scene.q_indices].astype(np.float32)

            obs_proprio[f] = np.concatenate((q_body, cur_hand, proj_grav_b))
            obs_qvel[f] = d.qvel[scene.v_indices].astype(np.float32)
            obs_base_ang[f] = d.qvel[scene.root_vadr + 3 : scene.root_vadr + 6].astype(
                np.float32
            )
            obs_base_lin[f] = (
                pelvis_rot.T @ d.qvel[scene.root_vadr : scene.root_vadr + 3]
            ).astype(np.float32)
            obs_hand_q[f] = d.qpos[scene.hand_q].ravel().astype(np.float32)
            obs_meas_pelvis[f] = kp[0].astype(np.float32)
            obs_meas_kp[f] = kp.astype(np.float32)
            obs_meas_cam[f] = _camera_pose_world(scene, cam_id)

            contacts = scene.contacts()
            impel[f] = compute_impel_engagement(
                scene,
                contacts,
                j_groups,
                prev_kp,
                kp,
                prev_hand,
                cur_hand,
                hand[f],
                dt=1.0 / CONTROL_HZ,
            )
            prev_kp = kp.copy()
            prev_hand = cur_hand.copy()

            if f >= start and renderer is not None and writer is not None:
                renderer.update_scene(d, camera="ego")
                writer.append_data(renderer.render())

            # Advance simulation with exact 1D sliding-window command matching reference_1d.npz
            idx = np.minimum(f + np.arange(FUTURE + 1), n_frames - 1)
            action = controller.act(cmd[idx])
            scene.step(action, hand[f])
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    stage_id = compute_stage_ids(n_frames + parent_offset, report)[parent_offset:]
    frame_index = np.arange(n_frames, dtype=np.int64) - start
    ep_col = np.full(n_frames, episode_index, dtype=np.int64)
    timestamp = (frame_index.astype(np.float64) / CONTROL_HZ).astype(np.float32)
    task_col = np.full(n_frames, task_index, dtype=np.int64)

    table = pa.table(
        {
            "episode_index": pa.array(ep_col, type=pa.int64()),
            "frame_index": pa.array(frame_index, type=pa.int64()),
            "timestamp": pa.array(timestamp, type=pa.float32()),
            "task_index": pa.array(task_col, type=pa.int64()),
            "meta.stage_id": pa.array(stage_id, type=pa.int32()),
            "obs.proprio": _fixed_list_array(obs_proprio),
            "obs.qvel": _fixed_list_array(obs_qvel),
            "obs.base_ang_vel_b": _fixed_list_array(obs_base_ang),
            "obs.base_lin_vel_b": _fixed_list_array(obs_base_lin),
            "obs.hand_q": _fixed_list_array(obs_hand_q),
            "obs.meas_pelvis_pose_w": _fixed_list_array(obs_meas_pelvis),
            "obs.meas_kp_pose_w": _fixed_list_array(obs_meas_kp.reshape(n_frames, 42)),
            "obs.meas_cam_pose_w": _fixed_list_array(obs_meas_cam),
            "cmd.ref_kp_pose_w": _fixed_list_array(
                cmd.astype(np.float32).reshape(n_frames, 42)
            ),
            "cmd.hand_action": _fixed_list_array(hand.astype(np.float32)),
            "label.impel_engagement": _fixed_list_array(impel),
        }
    )
    # Slice all columns at once, including the history-dependent engagement labels.
    table = table.slice(start)
    pq.write_table(table, parquet_path, compression="zstd")

    return {
        "episode_index": episode_index,
        "case": run_dir.name,
        "source_episode_index": src_ep,
        "seed": report["randomization"]["seed"],
        "length": len(table),
        **({"p1a": segment} if segment else {}),
        "tasks": [str(report["instruction"])],
        "task_index": task_index,
        "parquet": str(parquet_path.relative_to(out_root)),
        "video": str(video_path.relative_to(out_root)) if render_rgb else None,
        "max_pelvis_sync_err_m": max_pelvis_sync_err,
        "vla_50_15_passed": bool(report["vla_replay"]["variants"]["50_15"]["passed"]),
        "vla_50_20_passed": bool(report["vla_replay"]["variants"]["50_20"]["passed"]),
        "impel_mean": [round(float(x), 4) for x in impel[start:].mean(axis=0)],
        "impel_max": [round(float(x), 4) for x in impel[start:].max(axis=0)],
        "obs_proprio": obs_proprio[start:],
        "obs_meas_pelvis": obs_meas_pelvis[start:],
        "cmd_ref_kp": cmd.astype(np.float32)[start:],
        "cmd_hand": hand.astype(np.float32)[start:],
    }


def _quantile_stats(values: np.ndarray) -> dict[str, list[float]]:
    values = np.asarray(values)
    if values.ndim != 2 or not len(values):
        raise ValueError("Expected nonempty finite [N, D] array for quantile stats.")
    d = values.shape[1]
    q01 = np.empty(d, dtype=np.float64)
    q99 = np.empty(d, dtype=np.float64)
    # Column-wise float64 quantiles keep peak RAM low even at 100-500+ episodes.
    for c in range(d):
        col = np.asarray(values[:, c], dtype=np.float64)
        if not np.isfinite(col).all():
            raise ValueError(f"Non-finite values found in column {c} for quantile stats.")
        q01[c], q99[c] = np.quantile(col, (0.01, 0.99))
    # Matches openlambda/src/openlambda/data/release_data.py verbatim.
    scale = (q99 - q01 + 1e-6) / 2.0
    location = q01 + scale
    return {
        "q01": [float(x) for x in q01],
        "q99": [float(x) for x in q99],
        "location": [float(x) for x in location],
        "scale": [float(x) for x in scale],
    }


def _export_episode_worker(job: dict[str, Any]) -> dict[str, Any]:
    ep = export_l9_episode(
        job["run_dir"],
        data_root=job["data_root"],
        onnx=job["onnx"],
        out_root=job["out_root"],
        episode_index=job["episode_index"],
        task_index=job["task_index"],
        render_rgb=job["render_rgb"],
    )
    # The controller retains a bound predictor. Reclaim its native scene and
    # ONNX session before a persistent worker creates the next one.
    gc.collect()
    # Strip large in-memory arrays before IPC return; main process reads Parquet for stats.
    for key in ("obs_proprio", "obs_meas_pelvis", "cmd_ref_kp", "cmd_hand"):
        ep.pop(key, None)
    return ep


def export_l9_dataset(
    run_dirs: Sequence[Path | str],
    *,
    data_root: Path | str,
    onnx: Path | str,
    out_root: Path | str,
    dataset_name: str = "humano_l9_sparse5",
    render_rgb: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    """Export validated L-9 runs into a LeRobot/OpenLambda Parquet+MP4 dataset."""
    out_root = Path(out_root)
    task_to_id: dict[str, int] = {}
    jobs: list[dict[str, Any]] = []
    for ep_idx, run_dir in enumerate(run_dirs):
        rep_preview = json.loads((Path(run_dir) / "report.json").read_text(encoding="utf-8"))
        prompt = str(rep_preview["instruction"]).strip()
        if prompt not in task_to_id:
            task_to_id[prompt] = len(task_to_id)
        jobs.append(
            {
                "run_dir": str(run_dir),
                "data_root": str(data_root),
                "onnx": str(onnx),
                "out_root": str(out_root),
                "episode_index": ep_idx,
                "task_index": task_to_id[prompt],
                "render_rgb": render_rgb,
            }
        )

    episodes_by_idx: dict[int, dict[str, Any]] = {}
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            ep = _export_episode_worker(job)
            episodes_by_idx[ep["episode_index"]] = ep
            print(
                f"[export {len(episodes_by_idx)}/{len(jobs)}] ep{ep['episode_index']:04d} "
                f"({ep['case']}, T={ep['length']}, sync={ep['max_pelvis_sync_err_m']:.1e})",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_export_episode_worker, job) for job in jobs]
            for fut in as_completed(futs):
                ep = fut.result()
                episodes_by_idx[ep["episode_index"]] = ep
                print(
                    f"[export {len(episodes_by_idx)}/{len(jobs)}] ep{ep['episode_index']:04d} "
                    f"({ep['case']}, T={ep['length']}, sync={ep['max_pelvis_sync_err_m']:.1e})",
                    flush=True,
                )

    episodes_meta = [episodes_by_idx[i] for i in range(len(jobs))]
    return write_sparse5_metadata(out_root, dataset_name, episodes_meta, task_to_id)


def write_sparse5_metadata(
    out_root: Path,
    dataset_name: str,
    episodes_meta: Sequence[dict[str, Any]],
    task_to_id: dict[str, int],
    *,
    task: str = TASK,
    stage_names: Sequence[str] = STAGE_NAMES,
) -> dict[str, Any]:
    """Share one Parquet, normalization and OpenLambda contract across Sparse5 tasks."""
    meta_dir = out_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    total_frames = sum(int(ep["length"]) for ep in episodes_meta)

    # Stream written Parquet files to compute exact q01/q99 over ALL valid anchored 53D rows
    # (strictly excluding repeated tail-padding rows per Blueprint v2.4 §1.2(2)).
    total_valid_rows = 0
    for ep in episodes_meta:
        length = int(ep["length"])
        width = min(length, CHUNK_FRAMES)
        total_valid_rows += length * width - width * (width - 1) // 2
    proprio_cat = np.empty((total_frames, PROPRIO_DIM), dtype=np.float32)
    actions_cat = np.empty((total_valid_rows, ACTION_DIM), dtype=np.float32)
    p_cursor = 0
    a_cursor = 0
    for ep in episodes_meta:
        pq_data = load_sparse5_parquet(out_root / ep["parquet"])
        T = len(pq_data["proprio"])
        proprio_cat[p_cursor : p_cursor + T] = pq_data["proprio"]
        p_cursor += T
        meas_p = pq_data["meas_pelvis"]
        cmd_kp = pq_data["cmd_ref_kp"]
        cmd_h = pq_data["cmd_hand"]
        for start in range(T):
            end = min(start + CHUNK_FRAMES, T)
            n_valid = end - start
            actions_cat[a_cursor : a_cursor + n_valid] = encode_chunk_numpy(
                cmd_kp[start:end], cmd_h[start:end], meas_p[start]
            ).astype(np.float32)
            a_cursor += n_valid
    assert p_cursor == total_frames and a_cursor == total_valid_rows

    normalization_payload = {
        "schema_version": 1,
        "release_contract": "lambda0_velocity_v1",
        "method": "q01_q99",
        "dataset_name": dataset_name,
        "action_space": ACTION_SPACE_NAME,
        "coordinate_contract": COORDINATE_CONTRACT,
        "normalization_contract": NORMALIZATION_CONTRACT,
        "action_dim": ACTION_DIM,
        "proprio_dim": PROPRIO_DIM,
        "valid_action_rows": len(actions_cat),
        "valid_proprio_rows": len(proprio_cat),
        "action": _quantile_stats(actions_cat),
        "proprio": _quantile_stats(proprio_cat),
    }
    (meta_dir / "normalization.json").write_text(
        json.dumps(normalization_payload, indent=2) + "\n", encoding="utf-8"
    )

    tasks_lines = [
        json.dumps({"task_index": tid, "task": prompt}, ensure_ascii=False)
        for prompt, tid in sorted(task_to_id.items(), key=lambda kv: kv[1])
    ]
    (meta_dir / "tasks.jsonl").write_text("\n".join(tasks_lines) + "\n", encoding="utf-8")

    episodes_lines = [json.dumps(ep, ensure_ascii=False) for ep in episodes_meta]
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(episodes_lines) + "\n", encoding="utf-8"
    )

    info_payload = {
        "codebase_version": "v2.1",
        "robot_type": "unitree_g1_dex3",
        "task": task,
        "fps": CONTROL_HZ,
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "total_tasks": len(task_to_id),
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "action_space": ACTION_SPACE_NAME,
        "coordinate_contract": COORDINATE_CONTRACT,
        "proprio_dim": PROPRIO_DIM,
        "action_dim": ACTION_DIM,
        "features": {
            VIDEO_KEY: ego_video_feature(),
            "obs.proprio": {"dtype": "float32", "shape": [RAW_PROPRIO_DIM]},
            "obs.qvel": {"dtype": "float32", "shape": [29]},
            "obs.base_ang_vel_b": {"dtype": "float32", "shape": [3]},
            "obs.base_lin_vel_b": {"dtype": "float32", "shape": [3]},
            "obs.hand_q": {"dtype": "float32", "shape": [14]},
            "obs.meas_pelvis_pose_w": {"dtype": "float32", "shape": [7]},
            "obs.meas_kp_pose_w": {"dtype": "float32", "shape": [42]},
            "obs.meas_cam_pose_w": {"dtype": "float32", "shape": [7]},
            "cmd.ref_kp_pose_w": {"dtype": "float32", "shape": [42]},
            "cmd.hand_action": {"dtype": "float32", "shape": [2]},
            "label.impel_engagement": {
                "dtype": "float32",
                "shape": [IMPEL_DIM],
                "names": list(IMPEL_CHANNEL_NAMES),
            },
            "meta.stage_id": {"dtype": "int32", "shape": [1], "names": list(stage_names)},
        },
    }
    (meta_dir / "info.json").write_text(
        json.dumps(info_payload, indent=2) + "\n", encoding="utf-8"
    )

    openlambda_meta = {
        "dataset_name": dataset_name,
        "handler": "lambda0.data.domain_handler.sparse5:Sparse5EpisodeHandler",
        "embodiment_id": 1,
        "action_space": ACTION_SPACE_NAME,
        "coordinate_contract": COORDINATE_CONTRACT,
        "normalization_contract": NORMALIZATION_CONTRACT,
        "normalization_path": "normalization.json",
        "root_path": "..",
        "fps": CONTROL_HZ,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "video_key": VIDEO_KEY,
        "datalist": [
            {
                "episode_index": ep["episode_index"],
                "length": ep["length"],
                "tasks": ep["tasks"],
                "case": ep["case"],
                **({"p1a": ep["p1a"]} if "p1a" in ep else {}),
                "source_episode_index": ep["source_episode_index"],
                "seed": ep["seed"],
                "vla_50_15_passed": ep["vla_50_15_passed"],
                "vla_50_20_passed": ep["vla_50_20_passed"],
            }
            for ep in episodes_meta
        ],
    }
    (meta_dir / "openlambda_dataset.json").write_text(
        json.dumps(openlambda_meta, indent=2) + "\n", encoding="utf-8"
    )

    prepare_meta = dict(openlambda_meta)
    prepare_meta["root_path"] = out_root.name
    prepare_meta.pop("normalization_path", None)
    prepare_meta.pop("normalization_contract", None)
    (meta_dir / "prepare_metadata.json").write_text(
        json.dumps(prepare_meta, indent=2) + "\n", encoding="utf-8"
    )

    prepare_source = {
        "stage": "posttrain",
        "data": {
            "metas_path": "prepare_metadata.json",
        },
    }
    (meta_dir / "prepare_source.json").write_text(
        json.dumps(prepare_source, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "dataset_name": dataset_name,
        "out_root": str(out_root),
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "valid_action_rows": len(actions_cat),
        "episodes": episodes_meta,
    }
