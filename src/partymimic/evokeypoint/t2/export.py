"""Export certified HuScale T2 trajectories on the L9 Sparse5 training clock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..controller import Sparse5Controller
from ..l9.collector import _fk_certificate_1d
from ..l9.replay import sliding_windows
from ..l9.vla_export import (
    CONTROL_HZ,
    EGO_HEIGHT,
    EGO_WIDTH,
    VIDEO_KEY,
    _camera_pose_world,
    _fixed_list_array,
    _joint_groups,
    compute_impel_engagement,
    ego_video_writer,
    write_sparse5_metadata,
)
from ..scene import SIDES
from . import DEFAULT_ONNX
from .demo import TASK
from .replay import STAGE_NAMES, load_reference, require_accepted
from .scene import T2Scene


def _contacts(scene):
    """L9 IMPEL inputs using T2 bottle loads and the two foot-ground loads."""
    forces = np.zeros(6)
    feet = np.zeros(2)
    bottle = 0.0
    wrench = np.empty(6)
    for i, contact in enumerate(scene.data.contact):
        a, b = scene.geom_part[contact.geom1], scene.geom_part[contact.geom2]
        if a[0] < b[0]:
            a, b = b, a
        part, side = a
        if part < 0 or b[0] >= 0:
            continue
        mj.mj_contactForce(scene.model, scene.data, i, wrench)
        normal = max(float(wrench[0]), 0.0)
        forces[part] += normal
        if b[1] == "world" and part == 5:
            feet[SIDES.index(side)] += normal
        if b[1] == "bottle" and part in (2, 3):
            bottle += normal
    return {"forces": forces, "foot_ground_N": feet, "object_hand_N": bottle}


def _observations(scene, controller, cmd, hand, qpos, renderer, writer):
    """Observe and render BEFORE each action, certify the full state AFTER it."""
    d = scene.data
    cam_id = scene.model.camera("ego").id
    groups = _joint_groups(scene.robot.joint_names)
    closed = scene.hand_closed
    scale = np.maximum(np.sum(closed**2, axis=1), 1e-8)
    prev_kp = prev_hand = None
    for f, window in enumerate(sliding_windows(cmd)):
        kp = scene.keypoints()
        fingers = d.qpos[scene.hand_q]
        closure = np.clip(np.sum(fingers * closed, axis=1) / scale, 0, 1)
        rot = d.xmat[scene.body_ids[0]].reshape(3, 3)
        twist = d.qvel[scene.root_vadr : scene.root_vadr + 6]
        engagement = compute_impel_engagement(
            scene,
            _contacts(scene),
            groups,
            prev_kp,
            kp,
            prev_hand,
            closure,
            hand[f],
            dt=1.0 / CONTROL_HZ,
        )
        prev_kp, prev_hand = kp, closure
        renderer.update_scene(d, camera="ego")
        writer.append_data(renderer.render())
        yield {
            "obs.proprio": np.r_[d.qpos[scene.q_indices], closure, -rot[2]],
            "obs.qvel": d.qvel[scene.v_indices],
            "obs.base_ang_vel_b": twist[3:].copy(),
            "obs.base_lin_vel_b": rot.T @ twist[:3],
            "obs.hand_q": fingers.ravel(),
            "obs.meas_pelvis_pose_w": kp[0],
            "obs.meas_kp_pose_w": kp.ravel(),
            "obs.meas_cam_pose_w": _camera_pose_world(scene, cam_id),
            "label.impel_engagement": engagement,
        }
        scene.step(controller.act(window), hand[f])
        if not np.array_equal(d.qpos, qpos[f]):
            raise RuntimeError(f"T2 replay diverged at frame {f}")


def _episode(run, report, root, index, task_id, onnx):
    scene = T2Scene(anchors=report["anchors"], **report.get("scene_kwargs", {}))
    initial, cmd, hand, witness, qpos, stages = load_reference(
        run / "reference_1d.npz", scene
    )
    if not _fk_certificate_1d(scene, cmd, witness)["passed"]:
        raise ValueError(f"Invalid FK witness in {run}")
    scene.restore(initial)
    controller = Sparse5Controller(onnx, scene)
    chunk = f"chunk-{index // 1000:03d}"
    stem = f"episode_{index:06d}"
    video = root / "videos" / chunk / VIDEO_KEY / f"{stem}.mp4"
    parquet = root / "data" / chunk / f"{stem}.parquet"
    video.parent.mkdir(parents=True, exist_ok=True)
    parquet.parent.mkdir(parents=True, exist_ok=True)

    with (
        mj.Renderer(scene.model, height=EGO_HEIGHT, width=EGO_WIDTH) as renderer,
        ego_video_writer(video) as writer,
    ):
        rows = list(_observations(scene, controller, cmd, hand, qpos, renderer, writer))
    n = len(cmd)
    with imageio.get_reader(str(video)) as reader:
        meta = reader.get_meta_data()
        if (
            reader.count_frames() != n
            or meta["fps"] != CONTROL_HZ
            or meta["size"] != (EGO_WIDTH, EGO_HEIGHT)
        ):
            raise RuntimeError(f"Invalid ego video shape or clock in {video}")
    frame = np.arange(n, dtype=np.int64)
    table = pa.table(
        {
            "episode_index": np.full(n, index, dtype=np.int64),
            "frame_index": frame,
            "timestamp": (frame / CONTROL_HZ).astype(np.float32),
            "task_index": np.full(n, task_id, dtype=np.int64),
            "meta.stage_id": stages,
            **{k: _fixed_list_array([row[k] for row in rows]) for k in rows[0]},
            "cmd.ref_kp_pose_w": _fixed_list_array(cmd.reshape(n, 42)),
            "cmd.hand_action": _fixed_list_array(hand),
        }
    )
    pq.write_table(table, parquet, compression="zstd")
    return {
        "episode_index": index,
        "case": run.name,
        "source_episode_index": report.get(
            "episode_index", report.get("randomization", {}).get("index", index)
        ),
        "seed": report.get("seed", report.get("randomization", {}).get("seed")),
        "length": n,
        "tasks": [report["instruction"].strip()],
        "task_index": task_id,
        "parquet": str(parquet.relative_to(root)),
        "video": str(video.relative_to(root)),
        "vla_50_15_passed": report["vla_replay"]["variants"]["50_15"]["passed"],
        "vla_50_20_passed": report["vla_replay"]["variants"]["50_20"]["passed"],
    }


def export_t2_dataset(
    run_dirs, *, out_root, onnx=DEFAULT_ONNX, dataset_name="huscale_t2_sparse5"
):
    """Publish a complete dataset only after all reference and video checks pass."""
    out = Path(out_root)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Expected an empty dataset directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as staging:
        root = Path(staging) / out.name
        tasks, episodes = {}, []
        for index, run in enumerate(map(Path, run_dirs)):
            report = json.loads((run / "report.json").read_text(encoding="utf-8"))
            require_accepted(report)
            prompt = report["instruction"].strip()
            if not prompt:
                raise ValueError(f"Missing T2 instruction in {run}")
            task_id = tasks.setdefault(prompt, len(tasks))
            episodes.append(_episode(run, report, root, index, task_id, onnx))
        if not episodes:
            raise ValueError("No T2 episodes to export")
        result = write_sparse5_metadata(
            root, dataset_name, episodes, tasks, task=TASK, stage_names=STAGE_NAMES
        )
        root.rename(out)
    return {**result, "out_root": str(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    args = parser.parse_args()
    result = export_t2_dataset(args.run_dirs, out_root=args.out, onnx=args.onnx)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
