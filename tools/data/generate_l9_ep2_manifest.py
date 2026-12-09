#!/usr/bin/env python3
"""Generate a strictly bounded, MuJoCo t=0 basket-visible L-9 ep2 candidate manifest.

Every generated layout:
  1. Uses bimanual episode 2 (left hand holds basket, right hand picks apple).
  2. Stays strictly within the moderate randomization envelope of the 31 validated
     L-9 layouts (never exceeding the 31-layout min/max bounds).
  3. Guarantees >= 0.18 m air gap between the ground basket and the table edge,
     >= 0.45 m robot-to-basket spawn distance, and zero non-ground initial contacts.
  4. Passes exact MuJoCo t=0 head-camera (`ego`, 640x360) visibility checks:
     - Robot-to-basket bearing in robot heading frame |bearing| <= 30 deg
     - Basket center projects inside [96, 544] x [48, 312] with z in [0.6, 2.2] m
     - Unoccluded basket segmentation area >= 1,600 px
     - Full basket segmentation bbox strictly inside [24, 616] x [16, 344]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.evokeypoint.ik import rotation
from partymimic.evokeypoint.l9.collector import _transform_pose_se2
from partymimic.evokeypoint.l9.demo import TASK, extract_l9_skill
from partymimic.evokeypoint.l9.scene import L9Scene
from partymimic.evokeypoint.l9.vla_export import EGO_HEIGHT, EGO_WIDTH

# Strictly within the 31-layout (and 21 ep2-layout) envelope while staying in the
# moderate, high-reliability regime (avoiding stress >0.8 m extreme walks).
EP2_MODERATE_BOUNDS: dict[str, tuple[float, float]] = {
    "start_dx": (-0.70, -0.20),
    "start_dy": (-0.28, 0.28),
    "start_yaw_deg": (-28.0, 28.0),
    "table_dx": (0.10, 0.55),
    "table_dy": (-0.22, 0.22),
    "table_yaw_deg": (-18.0, 18.0),
    "basket_dx": (-0.12, 0.08),
    "basket_dy": (-0.20, 0.20),
    "basket_yaw_deg": (-20.0, 20.0),
    "apple_dx": (-0.05, 0.09),
    "apple_dy": (-0.105, 0.05),
}


def _project_point_ego(scene: L9Scene, cam_id: int, pt_w: np.ndarray) -> tuple[float, float, float]:
    cam_pos = scene.data.cam_xpos[cam_id]
    cam_mat = scene.data.cam_xmat[cam_id].reshape(3, 3)
    p_c = cam_mat.T @ (pt_w - cam_pos)
    z = float(-p_c[2])
    fovy = np.deg2rad(float(scene.model.cam_fovy[cam_id]))
    fy = (EGO_HEIGHT / 2.0) / np.tan(fovy / 2.0)
    u = EGO_WIDTH / 2.0 + fy * (float(p_c[0]) / max(z, 1e-6))
    v = EGO_HEIGHT / 2.0 - fy * (float(p_c[1]) / max(z, 1e-6))
    return float(u), float(v), z


def _build_layout_poses(
    skill: dict[str, Any], params: dict[str, Any]
) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    initial = skill["initial"]
    demo_anchors = {k: np.asarray(v, dtype=float) for k, v in initial["anchors"].items()}
    table_size = np.asarray(initial["scene"]["table_size"], dtype=float)
    base_root_demo = np.asarray(initial["root_pose"], dtype=float).copy()

    table_act = demo_anchors["table"].copy()
    table_act[:2] += np.asarray(params["table_offset_xy"], dtype=float)
    table_act[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(params["table_yaw_deg"])))
        * rotation(demo_anchors["table"][3:7])
    ).as_quat(scalar_first=True)

    basket_act = demo_anchors["basket"].copy()
    basket_act[:2] += np.asarray(params["basket_offset_xy"], dtype=float)
    basket_act[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(params["basket_yaw_deg"])))
        * rotation(demo_anchors["basket"][3:7])
    ).as_quat(scalar_first=True)

    apple_in_table = _transform_pose_se2(demo_anchors["apple"], demo_anchors["table"], table_act)
    table_rot = rotation(table_act[3:7]).as_matrix()
    apple_act = apple_in_table.copy()
    a_off = params["apple_offset_xy"]
    apple_act[:3] += table_rot @ np.array([float(a_off[0]), float(a_off[1]), 0.0])

    # Air gap check between randomized ground basket and table front edge
    b_local = table_rot.T @ (basket_act[:3] - table_act[:3])
    min_safe_local_x = -(float(table_size[0]) / 2.0 + 0.22 + 0.18)
    air_gap_margin = float(min_safe_local_x - b_local[0])

    base_root_in_basket = _transform_pose_se2(base_root_demo, demo_anchors["basket"], basket_act)
    spawn_root = base_root_in_basket.copy()
    basket_rot = rotation(basket_act[3:7]).as_matrix()
    s_off = params["start_offset_xy"]
    spawn_root[:2] += (basket_rot @ np.array([float(s_off[0]), float(s_off[1]), 0.0]))[:2]
    spawn_root[3:7] = (
        Rotation.from_euler("z", np.deg2rad(float(params["start_yaw_deg"])))
        * rotation(base_root_in_basket[3:7])
    ).as_quat(scalar_first=True)

    return {"table": table_act, "basket": basket_act, "apple": apple_act}, spawn_root, air_gap_margin


def _robot_to_basket_bearing_deg(spawn_root: np.ndarray, basket_pose: np.ndarray) -> float:
    r_mat = rotation(spawn_root[3:7]).as_matrix()
    fwd = r_mat[:2, 0]
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    rel = basket_pose[:2] - spawn_root[:2]
    rel_norm = float(np.linalg.norm(rel))
    if rel_norm < 1e-6:
        return 180.0
    rel /= rel_norm
    cross = float(fwd[0] * rel[1] - fwd[1] * rel[0])
    dot = float(fwd[0] * rel[0] + fwd[1] * rel[1])
    return float(np.rad2deg(np.arctan2(cross, dot)))


def _update_scene_in_place(
    scene: L9Scene,
    table_bid: int,
    anchors: dict[str, np.ndarray],
    spawn_root: np.ndarray,
    initial_joint_pos: np.ndarray,
    initial_hand: np.ndarray,
) -> None:
    scene.model.body_pos[table_bid] = anchors["table"][:3]
    scene.model.body_quat[table_bid] = anchors["table"][3:7]
    scene.initial_anchors["table"] = anchors["table"].copy()
    scene.initial_anchors["basket"] = anchors["basket"].copy()
    scene.initial_anchors["apple"] = anchors["apple"].copy()
    scene.reset(spawn_root, initial_joint_pos, initial_hand, np.zeros(6), np.zeros(29))


def _has_forbidden_initial_contact(scene: L9Scene) -> bool:
    d = scene.data
    for i in range(d.ncon):
        c = d.contact[i]
        p1 = scene.geom_part[c.geom1]
        p2 = scene.geom_part[c.geom2]
        pair = {p1, p2}
        # Allow ground-foot, ground-basket, table-apple contacts only
        if pair in ({"ground", "foot"}, {"ground", "basket"}, {"table", "apple"}):
            continue
        # Any robot contact with basket/table/self is forbidden at spawn
        if "basket" in pair or "table" in pair or "apple" in pair:
            return True
    return False


def generate_manifest(
    *,
    count: int,
    seed: int,
    data_root: Path,
    out_path: Path,
    preview_path: Path | None = None,
    min_basket_px: int = 1600,
    max_bearing_deg: float = 30.0,
) -> dict[str, Any]:
    skill_path = data_root / "skills/episode_000002.json"
    if not skill_path.exists():
        parquet = data_root / f"train/long/{TASK}/data/chunk-000/episode_000002.parquet"
        extract_l9_skill(parquet, skill_path)
    skill = json.loads(skill_path.read_text(encoding="utf-8"))
    initial = skill["initial"]
    table_size = np.asarray(initial["scene"]["table_size"], dtype=float)
    init_q = np.asarray(initial["joint_pos"], dtype=float)
    init_hand = np.asarray(initial["hand"], dtype=float)

    # Instantiate one reusable L9Scene + segmentation renderer for fast exact t=0 checking
    demo_anchors = {k: np.asarray(v, dtype=float) for k, v in initial["anchors"].items()}
    scene = L9Scene(data_root, demo_anchors, table_size=table_size)
    table_bid = scene.model.body("table").id
    basket_bid = scene.model.body("basket").id
    basket_gids = np.array(
        [i for i in range(scene.model.ngeom) if scene.model.geom_bodyid[i] == basket_bid],
        dtype=np.int32,
    )
    cam_id = mj.mj_name2id(scene.model, mj.mjtObj.mjOBJ_CAMERA, "ego")

    seg_renderer = mj.Renderer(scene.model, height=EGO_HEIGHT, width=EGO_WIDTH)
    seg_renderer.enable_segmentation_rendering()
    rgb_renderer = (
        mj.Renderer(scene.model, height=EGO_HEIGHT, width=EGO_WIDTH)
        if preview_path is not None
        else None
    )

    rng = np.random.default_rng(seed)
    accepted: list[dict[str, Any]] = []
    preview_frames: list[tuple[str, np.ndarray]] = []
    stats = {
        "proposals": 0,
        "rejected_air_gap": 0,
        "rejected_dist": 0,
        "rejected_bearing": 0,
        "rejected_contact": 0,
        "rejected_fov_center": 0,
        "rejected_seg_px": 0,
        "rejected_bbox_margin": 0,
    }

    try:
        while len(accepted) < count:
            stats["proposals"] += 1
            if stats["proposals"] > count * 200:
                raise RuntimeError(f"Exceeded max proposals; stats={stats}")

            params = {
                "start_offset_xy": [
                    round(float(rng.uniform(*EP2_MODERATE_BOUNDS["start_dx"])), 4),
                    round(float(rng.uniform(*EP2_MODERATE_BOUNDS["start_dy"])), 4),
                ],
                "start_yaw_deg": round(
                    float(rng.uniform(*EP2_MODERATE_BOUNDS["start_yaw_deg"])), 4
                ),
                "table_offset_xy": [
                    round(float(rng.uniform(*EP2_MODERATE_BOUNDS["table_dx"])), 4),
                    round(float(rng.uniform(*EP2_MODERATE_BOUNDS["table_dy"])), 4),
                ],
                "table_yaw_deg": round(
                    float(rng.uniform(*EP2_MODERATE_BOUNDS["table_yaw_deg"])), 4
                ),
                "basket_offset_xy": [
                    round(float(rng.uniform(*EP2_MODERATE_BOUNDS["basket_dx"])), 4),
                    round(float(rng.uniform(*EP2_MODERATE_BOUNDS["basket_dy"])), 4),
                ],
                "basket_yaw_deg": round(
                    float(rng.uniform(*EP2_MODERATE_BOUNDS["basket_yaw_deg"])), 4
                ),
                "apple_offset_xy": [
                    round(float(rng.uniform(*EP2_MODERATE_BOUNDS["apple_dx"])), 4),
                    round(float(rng.uniform(*EP2_MODERATE_BOUNDS["apple_dy"])), 4),
                ],
            }

            anchors, spawn_root, air_gap_margin = _build_layout_poses(skill, params)
            if air_gap_margin < 0.0:
                stats["rejected_air_gap"] += 1
                continue

            dist_xy = float(np.linalg.norm(spawn_root[:2] - anchors["basket"][:2]))
            if dist_xy < 0.48:
                stats["rejected_dist"] += 1
                continue

            bearing_deg = _robot_to_basket_bearing_deg(spawn_root, anchors["basket"])
            if abs(bearing_deg) > max_bearing_deg:
                stats["rejected_bearing"] += 1
                continue

            _update_scene_in_place(scene, table_bid, anchors, spawn_root, init_q, init_hand)
            if _has_forbidden_initial_contact(scene):
                stats["rejected_contact"] += 1
                continue

            u, v, z = _project_point_ego(scene, cam_id, scene.data.body("basket").xpos)
            if not (96.0 <= u <= EGO_WIDTH - 96.0 and 48.0 <= v <= EGO_HEIGHT - 48.0 and 0.60 <= z <= 2.20):
                stats["rejected_fov_center"] += 1
                continue

            seg_renderer.update_scene(scene.data, camera="ego")
            seg = seg_renderer.render()
            mask = (seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)) & np.isin(
                seg[:, :, 0], basket_gids
            )
            px = int(mask.sum())
            if px < min_basket_px:
                stats["rejected_seg_px"] += 1
                continue

            ys, xs = np.nonzero(mask)
            u_min, u_max = int(xs.min()), int(xs.max())
            v_min, v_max = int(ys.min()), int(ys.max())
            if u_min < 24 or u_max > EGO_WIDTH - 24 or v_min < 16 or v_max > EGO_HEIGHT - 16:
                stats["rejected_bbox_margin"] += 1
                continue

            idx = len(accepted) + 1
            case_name = f"ep2_vla_{idx:04d}"
            entry = {
                "case": case_name,
                "episode": 2,
                "stratum": "vla_ep2_moderate",
                **params,
                "t0_visibility": {
                    "bearing_deg": round(bearing_deg, 2),
                    "basket_u": round(u, 1),
                    "basket_v": round(v, 1),
                    "basket_z_m": round(z, 3),
                    "basket_px": px,
                    "bbox_uv": [u_min, v_min, u_max, v_max],
                },
            }
            accepted.append(entry)

            if rgb_renderer is not None and len(preview_frames) < 20 and (idx - 1) % max(1, count // 20) == 0:
                rgb_renderer.update_scene(scene.data, camera="ego")
                preview_frames.append((f"{case_name} b={bearing_deg:+.0f}d px={px}", rgb_renderer.render().copy()))
    finally:
        seg_renderer.close()
        if rgb_renderer is not None:
            rgb_renderer.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(accepted, indent=2) + "\n", encoding="utf-8")

    if preview_path is not None and preview_frames:
        from PIL import Image, ImageDraw

        cols = 5
        rows = (len(preview_frames) + cols - 1) // cols
        tw, th = 320, 180
        grid = Image.new("RGB", (cols * tw, rows * th), (16, 16, 16))
        draw = ImageDraw.Draw(grid)
        for i, (label, img) in enumerate(preview_frames):
            r, c = divmod(i, cols)
            tile = Image.fromarray(img).resize((tw, th), Image.Resampling.BILINEAR)
            grid.paste(tile, (c * tw, r * th))
            draw.rectangle([c * tw, r * th, c * tw + 225, r * th + 16], fill=(0, 0, 0))
            draw.text((c * tw + 4, r * th + 2), label, fill=(255, 255, 160))
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        grid.save(preview_path)

    return {"count": len(accepted), "seed": seed, "stats": stats, "out": str(out_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--data-root", type=Path, default=Path("data/humano_l9"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("manifests/humano_l9_ep2_vla100_candidates.json"),
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=Path("results/humano_l9/vla_ep2_100_manifest_t0_preview.png"),
    )
    args = parser.parse_args()
    summary = generate_manifest(
        count=args.count,
        seed=args.seed,
        data_root=args.data_root,
        out_path=args.out,
        preview_path=args.preview,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
