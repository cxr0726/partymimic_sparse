"""Synchronous non-RTC closed-loop MuJoCo evaluator for Lambda0 Sparse5 (id=6) policies."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ..controller import Sparse5Controller
from ..gait_metrics import interfoot_force
from ..ik import rotation
from ..openlambda_adapter import compose_humano46_proprio
from ..skill import _interpolate
from ..vla_chunk import CHUNK_FRAMES, decode_queued_chunk
from .collector import DEFAULT_TABLE_OFFSET_XY, FUTURE, _sample_random_scene, _sample_random_spawn, _transform_pose_se2
from .demo import TASK, extract_l9_skill
from .scene import L9Scene
from .vla_export import CONTROL_HZ, EGO_HEIGHT, EGO_WIDTH, _measured_hand_closure

DEFAULT_L9_INSTRUCTION = (
    "put the basket from the ground onto the table, then put the apple on the table into the basket"
)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Worker pipe closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _write_packet(stream, header: dict[str, Any], payload: bytes = b"") -> None:
    if payload:
        header = {**header, "payload_bytes": len(payload)}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack(">I", len(raw)))
    stream.write(raw)
    if payload:
        stream.write(payload)
    stream.flush()


def _read_packet(stream) -> tuple[dict[str, Any], bytes]:
    (header_len,) = struct.unpack(">I", _read_exact(stream, 4))
    header = json.loads(_read_exact(stream, header_len).decode("utf-8"))
    payload_len = int(header.get("payload_bytes", 0))
    payload = _read_exact(stream, payload_len) if payload_len > 0 else b""
    return header, payload


class Lambda0Sparse5Client:
    """Persistent subprocess bridge to `openlambda/scripts/sparse5_eval_worker.py`."""

    def __init__(
        self,
        *,
        openlambda_root: Path | str = Path("/home/cxr0726/workspace/openlambda"),
        model: Path | str | None = None,
        stats: Path | str | None = None,
        dataset_name: str | None = None,
        device: str = "cuda",
        dtype: str = "auto",
        ode_steps: int = 10,
        require_fast_linear_attention: bool = False,
        mock_policy: bool = False,
    ):
        self.openlambda_root = Path(openlambda_root).resolve()
        python_bin = Path(os.environ.get("L9_OPENLAMBDA_PYTHON", self.openlambda_root / ".venv/bin/python"))
        worker_script = self.openlambda_root / "scripts/sparse5_eval_worker.py"
        if not python_bin.is_file() or not worker_script.is_file():
            raise FileNotFoundError(
                f"Expected openlambda venv and worker at {python_bin} / {worker_script}"
            )
        cmd = [
            str(python_bin),
            "-u",
            str(worker_script),
            "--device",
            device,
            "--dtype",
            dtype,
            "--ode-steps",
            str(int(ode_steps)),
        ]
        if model is not None:
            cmd += ["--model", str(Path(model).resolve())]
        if stats is not None:
            cmd += ["--stats", str(Path(stats).resolve())]
        if dataset_name is not None:
            cmd += ["--dataset-name", dataset_name]
        if require_fast_linear_attention:
            cmd.append("--require-fast-linear-attention")
        if mock_policy:
            cmd.append("--mock-policy")

        self._cmd = cmd
        self._proc: subprocess.Popen | None = None
        self.info: dict[str, Any] = {}

    def __enter__(self) -> "Lambda0Sparse5Client":
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        self._proc = subprocess.Popen(
            self._cmd,
            cwd=str(self.openlambda_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            ready, _ = _read_packet(self._proc.stdout)
        except Exception as exc:
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            self.close()
            raise RuntimeError(f"Lambda0 eval worker failed during startup: {exc}\n{err}") from exc
        if ready.get("status") != "ready":
            self.close()
            raise RuntimeError(f"Unexpected worker ready packet: {ready}")
        self.info = ready
        return self

    def predict(
        self,
        rgb_hwc_uint8: np.ndarray,
        proprio46: np.ndarray,
        instruction: str,
        *,
        ode_steps: int = 10,
        seed: int = 0,
    ) -> tuple[np.ndarray, float, float]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Lambda0Sparse5Client is not started.")
        rgb = np.ascontiguousarray(rgb_hwc_uint8, dtype=np.uint8)
        h, w, c = rgb.shape
        if c != 3:
            raise ValueError(f"Expected HxWx3 RGB frame, got {rgb.shape}")
        p46 = np.asarray(proprio46, dtype=np.float32).reshape(46)
        _write_packet(
            self._proc.stdin,
            {
                "cmd": "predict",
                "height": h,
                "width": w,
                "proprio46": p46.tolist(),
                "instruction": instruction,
                "ode_steps": int(ode_steps),
                "seed": int(seed),
            },
            payload=rgb.tobytes(),
        )
        resp, payload = _read_packet(self._proc.stdout)
        if resp.get("status") != "ok":
            raise RuntimeError(f"Lambda0 worker predict error: {resp}")
        action = np.frombuffer(payload, dtype=np.float32).reshape(CHUNK_FRAMES, 53).copy()
        return action, float(resp["infer_ms"]), float(resp.get("vram_gb", 0.0))

    def predict_batch(self, rgb, proprio, instruction: str, *, seeds, ode_steps=10):
        """One non-RTC query per independent simulator, in input order."""
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Lambda0Sparse5Client is not started.")
        images = np.ascontiguousarray(rgb, dtype=np.uint8)
        state = np.asarray(proprio, dtype=np.float32)
        batch = len(seeds)
        if (not batch or images.ndim != 4 or images.shape[0] != batch
                or images.shape[-1] != 3 or state.shape != (batch, 46)):
            raise ValueError("Expected one image and a 46D state per seed")
        _write_packet(
            self._proc.stdin,
            {
                "cmd": "predict_batch",
                "height": images.shape[1],
                "width": images.shape[2],
                "proprio46": state.tolist(),
                "instruction": instruction,
                "ode_steps": int(ode_steps),
                "seeds": [int(s) for s in seeds],
            },
            payload=images.tobytes(),
        )
        resp, payload = _read_packet(self._proc.stdout)
        if resp.get("status") != "ok":
            raise RuntimeError(f"Lambda0 batch prediction error: {resp}")
        action = np.frombuffer(payload, dtype=np.float32).reshape(batch, CHUNK_FRAMES, 53).copy()
        if not np.isfinite(action).all():
            raise ValueError("Non-finite teacher input from VLA")
        return action, float(resp["infer_ms"]), float(resp.get("vram_gb", 0.0))

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                _write_packet(self._proc.stdin, {"cmd": "shutdown"})
                self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()
        finally:
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self._proc = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def resolve_case_randomization(
    skill: dict[str, Any], case: dict[str, Any]
) -> dict[str, Any]:
    """Resolve explicit or seeded manifest case into exact layout offsets matching collector.py."""
    initial = skill["initial"]
    demo_anchors = {k: np.asarray(v, dtype=float) for k, v in initial["anchors"].items()}
    table_size = np.asarray(initial["scene"]["table_size"], dtype=float)
    base_root_demo = np.asarray(initial["root_pose"], dtype=float).copy()

    table_offset_xy = tuple(case.get("table_offset_xy", DEFAULT_TABLE_OFFSET_XY))
    table_yaw_deg = float(case.get("table_yaw_deg", 0.0))
    basket_offset_xy = tuple(case.get("basket_offset_xy", (0.0, 0.0)))
    basket_yaw_deg = float(case.get("basket_yaw_deg", 0.0))
    apple_offset_xy = tuple(case.get("apple_offset_xy", (0.0, 0.0)))
    start_offset_xy = tuple(case.get("start_offset_xy", (0.0, 0.0)))
    start_yaw_deg = float(case.get("start_yaw_deg", 0.0))

    if "seed" in case and case["seed"] is not None:
        rng = np.random.default_rng(int(case["seed"]))
        # Matches validate_humano_l9.py: cases with "seed" pass --randomize-scene
        if case.get("randomize_scene", True):
            sampled = _sample_random_scene(rng, demo_anchors, table_size)
            table_offset_xy = sampled["table_offset_xy"]
            table_yaw_deg = sampled["table_yaw_deg"]
            basket_offset_xy = sampled["basket_offset_xy"]
            basket_yaw_deg = sampled["basket_yaw_deg"]
            apple_offset_xy = sampled["apple_offset_xy"]
            start_offset_xy = sampled["start_offset_xy"]
            start_yaw_deg = sampled["start_yaw_deg"]
        elif start_offset_xy == (0.0, 0.0) and start_yaw_deg == 0.0:
            start_offset_xy, start_yaw_deg = _sample_random_spawn(
                rng, base_root_demo, demo_anchors["basket"][:2]
            )

    return {
        "table_offset_xy_m": list(map(float, table_offset_xy)),
        "table_yaw_deg": float(table_yaw_deg),
        "basket_offset_xy_m": list(map(float, basket_offset_xy)),
        "basket_yaw_deg": float(basket_yaw_deg),
        "apple_offset_xy_m": list(map(float, apple_offset_xy)),
        "start_offset_xy_m": list(map(float, start_offset_xy)),
        "start_yaw_deg": float(start_yaw_deg),
    }


def _build_legacy_l9_scene_model(robot, resources, anchors, table_size):
    """Build the pre-9787b76 visual XML (white Dex3 hands, grey floor, brown table, no shadow)
    for evaluating checkpoints trained on datasets exported before commit 9787b76."""
    import xml.etree.ElementTree as ET
    from mjlab.entity import Entity
    from ..scene import SIDES, _numbers
    from .scene import _add_l9_object

    spec = Entity(robot.robot_cfg()).spec
    root = ET.fromstring(spec.to_xml())
    root.remove(root.find("keyframe"))
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(Path(spec.modelfiledir) / spec.meshdir / mesh.get("file")))
    root.find("compiler").attrib.pop("meshdir", None)

    # Graft Dex3 with original white hand appearance (no dex3_graphite material).
    xml = resources / "robots/g1_sonic/g1_29dof_with_hand.xml"
    dex = ET.parse(xml)
    for geom in dex.iter("geom"):
        if "hand" in (geom.get("name") or geom.get("mesh") or ""):
            geom.set("solimp", "0.9 0.99 0.0001 0.5 2")
            geom.set("solref", "0.005 1")
    root.find("default").append(dex.find(".//default[@class='finger_motor']"))
    for mesh in dex.findall("asset/mesh"):
        if "_hand_" in mesh.get("name"):
            mesh.set("file", str(xml.parent / "meshes" / mesh.get("file")))
            root.find("asset").append(mesh)
    for side in SIDES:
        wrist = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        source_wrist = dex.find(f".//body[@name='{side}_wrist_yaw_link']")
        for elem in list(wrist):
            if (
                elem.tag == "inertial"
                or elem.get("name") == f"{side}_hand_collision"
                or elem.get("mesh") == f"{side}_rubber_hand"
            ):
                wrist.remove(elem)
        wrist.insert(0, source_wrist.find("inertial"))
        for elem in list(source_wrist):
            if elem.tag == "body" or elem.get("mesh") == f"{side}_hand_palm_link":
                if elem.get("mesh") and elem.get("contype") != "0":
                    elem.set("name", f"{side}_dex3_palm_collision")
                wrist.append(elem)
        for motor in dex.findall("actuator/motor"):
            if motor.get("joint").startswith(f"{side}_hand_"):
                root.find("actuator").append(motor)

    for name in ("apple", "basket"):
        _add_l9_object(root, name, resources, anchors[name])
    world = root.find("worldbody")
    ET.SubElement(
        world, "geom", name="ground", type="plane", size="0 0 1",
        rgba="0.48 0.5 0.48 1", friction="1 0.005 0.0001",
    )
    pose = anchors["table"]
    table = ET.SubElement(
        world, "body", name="table", pos=_numbers(pose[:3]), quat=_numbers(pose[3:])
    )
    ET.SubElement(
        table, "geom", name="table_geom", type="box",
        size=_numbers(np.asarray(table_size) / 2),
        condim="6", priority="10", friction="2 0.04 0.0005",
        rgba="0.42 0.27 0.16 1",
    )
    hand_camera = np.empty(4)
    mj.mju_mulQuat(
        hand_camera,
        np.array([0.91496, 0.0, 0.40355, 0.0]),
        np.array([0.5, 0.5, -0.5, -0.5]),
    )
    ET.SubElement(
        root.find(".//body[@name='torso_link']"), "camera", name="ego",
        pos="0.05762354 0.01752999 0.4298702", quat=_numbers(hand_camera),
        fovy=str(np.rad2deg(2 * np.arctan(180 / 224.06641222710718))),
    )
    ET.SubElement(
        world, "camera", name="overview", pos="-2.25 -1.85 1.65",
        xyaxes="0.62 -0.785 0 0.34 0.27 0.90", fovy="44",
    )
    ET.SubElement(
        world, "light", pos="-0.5 -1.5 3", dir="0.2 0.3 -1",
        directional="true", castshadow="false",
    )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = 0.005
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10
    model.opt.noslip_iterations = 2
    return model


def build_l9_scene_from_case(
    skill: dict[str, Any],
    case: dict[str, Any],
    asset_root: Path | str,
    *,
    legacy_appearance: bool = False,
) -> tuple[L9Scene, dict[str, Any]]:
    """Deterministically construct the exact L9Scene initial state for a manifest case."""
    initial = skill["initial"]
    demo_anchors = {k: np.asarray(v, dtype=float) for k, v in initial["anchors"].items()}
    table_size = np.asarray(initial["scene"]["table_size"], dtype=float)
    base_root_demo = np.asarray(initial["root_pose"], dtype=float).copy()
    rd = resolve_case_randomization(skill, case)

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

    apple_in_table = _transform_pose_se2(demo_anchors["apple"], demo_anchors["table"], table_act)
    table_rot = rotation(table_act[3:7]).as_matrix()
    apple_act = apple_in_table.copy()
    apple_off = rd["apple_offset_xy_m"]
    apple_act[:3] += table_rot @ np.array([float(apple_off[0]), float(apple_off[1]), 0.0])
    anchors = {"table": table_act, "basket": basket_act, "apple": apple_act}

    base_root_in_basket = _transform_pose_se2(base_root_demo, demo_anchors["basket"], basket_act)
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

    if legacy_appearance:
        from . import scene as l9_scene_mod

        orig_builder = l9_scene_mod._l9_scene_model
        l9_scene_mod._l9_scene_model = _build_legacy_l9_scene_model
        try:
            scene = L9Scene(asset_root, anchors, table_size=table_size)
        finally:
            l9_scene_mod._l9_scene_model = orig_builder
    else:
        scene = L9Scene(asset_root, anchors, table_size=table_size)
    scene.reset(
        spawn_root,
        initial["joint_pos"],
        initial["hand"],
        np.zeros(6),
        np.zeros(29),
    )
    return scene, rd


def extract_live_proprio46(scene: L9Scene) -> np.ndarray:
    """Extract live 46D HUMANO (`id=5`) canonical G1+Dex3 proprio matching training bit-for-bit."""
    d = scene.data
    q_body = d.qpos[scene.q_indices].astype(np.float32)
    cur_hand = _measured_hand_closure(scene)
    pelvis_rot = d.xmat[scene.body_ids[0]].reshape(3, 3)
    proj_grav_b = (-pelvis_rot[2]).astype(np.float32)
    obs_proprio_34 = np.concatenate((q_body, cur_hand, proj_grav_b))
    obs_hand_q_14 = d.qpos[scene.hand_q].ravel().astype(np.float32)
    return compose_humano46_proprio(obs_proprio_34, obs_hand_q_14)


def apply_chunk_handoff(
    labels_50x53: np.ndarray,
    measured_pelvis: np.ndarray,
    old_queue: np.ndarray | None,
    old_hands: np.ndarray | None,
    *,
    execute: int,
    blend: int = 4,
    ankle_z_min: float = 0.032,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Decode one predicted 50x53D chunk onto the continuous Sparse5 queue (non-RTC).

    Steps (exact parity with `l9/vla_check.py` + safety floor):
      1. Decode 6D->SO(3), lift by latched measured pelvis yaw, preserve world Z, clip hands [0, 1].
      2. Queue rebasing (`decode_queued_chunk`): subtract predicted frame-0 pelvis XY residual and
         anchor onto `old_queue[execute]` (or `measured_pelvis` on chunk 0) via one shared XY shift.
      3. Optional cross-chunk overlap blending (`blend >= 2`): cosine position + SLERP rotation +
         cosine hand transition over `[:blend]` between `old_queue[execute : execute + blend]` and
         the new chunk to suppress neural prediction discontinuity at chunk boundaries.
      4. Ankle floor protection: clamp commanded left/right ankle Z >= `ankle_z_min`.
    """
    if not 1 <= execute <= CHUNK_FRAMES - FUTURE:
        raise ValueError(f"execute={execute} must lie in [1, {CHUNK_FRAMES - FUTURE}]")
    if not 0 <= blend <= CHUNK_FRAMES - execute:
        raise ValueError(f"blend={blend} exceeds available overlap {CHUNK_FRAMES - execute}")

    raw_xy0_residual = float(np.linalg.norm(labels_50x53[0, :2]))
    old_overlap = None if old_queue is None else old_queue[execute:]
    old_hand_overlap = None if old_hands is None else old_hands[execute:]
    previous_pose = None if old_overlap is None else old_overlap[0]

    queue, hands = decode_queued_chunk(
        labels_50x53, measured_pelvis, previous_pose=previous_pose
    )

    unrebased_seam = 0.0
    pre_blend_limb_jump = 0.0
    if old_overlap is not None:
        unrebased_seam = float(np.linalg.norm(measured_pelvis[:2] - old_overlap[0, 0, :2]))
        pre_blend_limb_jump = float(
            np.linalg.norm(queue[0, [0, 2, 3, 4, 5], :3] - old_overlap[0, [0, 2, 3, 4, 5], :3], axis=-1).max()
        )
        overlap = min(blend, len(old_overlap), len(queue))
        if overlap >= 2:
            t = np.linspace(0.0, np.pi, overlap)
            w_pose = (0.5 * (1.0 - np.cos(t)))[:, None, None]
            queue[:overlap] = _interpolate(old_overlap[:overlap], queue[:overlap], w_pose)
            if old_hand_overlap is not None:
                w_hand = (0.5 * (1.0 - np.cos(t)))[:, None]
                hands[:overlap] = (1.0 - w_hand) * old_hand_overlap[:overlap] + w_hand * hands[:overlap]
                hands = np.clip(hands, 0.0, 1.0)

    ankle_clamped = 0
    if ankle_z_min > 0.0:
        below = queue[:, 4:6, 2] < ankle_z_min
        ankle_clamped = int(below.sum())
        if ankle_clamped:
            queue[:, 4:6, 2] = np.maximum(queue[:, 4:6, 2], ankle_z_min)

    return queue, hands, {
        "raw_xy0_residual_m": raw_xy0_residual,
        "unrebased_seam_m": unrebased_seam,
        "pre_blend_limb_jump_m": pre_blend_limb_jump,
        "ankle_z_clamped_count": float(ankle_clamped),
    }


def _pelvis_tilt_deg(pelvis_quat_wxyz: np.ndarray) -> float:
    rot = Rotation.from_quat(pelvis_quat_wxyz, scalar_first=True).as_matrix()
    up_z = float(np.clip(rot[2, 2], -1.0, 1.0))
    return float(np.rad2deg(np.arccos(up_z)))


def _compose_side_by_side(
    overview: np.ndarray, ego: np.ndarray, hud_text: str
) -> np.ndarray:
    from PIL import Image, ImageDraw

    frame = np.concatenate((overview, ego), axis=1)
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, frame.shape[1], 22], fill=(0, 0, 0))
    draw.text((8, 4), hud_text, fill=(255, 255, 180))
    return np.asarray(img)


def evaluate_l9_episode(
    case: dict[str, Any],
    policy: Lambda0Sparse5Client,
    *,
    data_root: Path | str,
    onnx: Path | str,
    execute: int = 15,
    blend: int = 4,
    ankle_z_min: float = 0.032,
    ode_steps: int = 10,
    max_steps: int = 1600,
    early_stop_hold: int = 30,
    instruction: str = DEFAULT_L9_INSTRUCTION,
    video_path: Path | None = None,
    seed_base: int = 0,
    trace: list | None = None,
    legacy_appearance: bool = False,
) -> dict[str, Any]:
    """Run one synchronous non-RTC closed-loop MuJoCo rollout and return full diagnostics."""
    data_root = Path(data_root)
    src_ep = int(case.get("episode", 2))
    skill_path = data_root / "skills" / f"episode_{src_ep:06d}.json"
    if not skill_path.exists():
        parquet = data_root / f"train/long/{TASK}/data/chunk-000/episode_{src_ep:06d}.parquet"
        extract_l9_skill(parquet, skill_path)
    skill = json.loads(skill_path.read_text(encoding="utf-8"))

    scene, rd = build_l9_scene_from_case(
        skill, case, data_root, legacy_appearance=legacy_appearance
    )
    controller = Sparse5Controller(onnx, scene)
    controller.reset()

    ego_renderer = mj.Renderer(scene.model, height=EGO_HEIGHT, width=EGO_WIDTH)
    ov_renderer = (
        mj.Renderer(scene.model, height=EGO_HEIGHT, width=EGO_WIDTH)
        if video_path is not None
        else None
    )
    writer = None
    if video_path is not None:
        import imageio.v2 as imageio

        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(video_path),
            fps=CONTROL_HZ,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-g", "15", "-pix_fmt", "yuv420p"],
        )

    basket_init_z = float(scene.data.body("basket").xpos[2])
    apple_init_z = float(scene.data.body("apple").xpos[2])

    old_queue: np.ndarray | None = None
    old_hands: np.ndarray | None = None
    queue: np.ndarray | None = None
    hands: np.ndarray | None = None

    infer_times_ms: list[float] = []
    max_xy0_res = 0.0
    max_seam_m = 0.0
    max_limb_jump_m = 0.0
    total_ankle_clamped = 0
    max_interfoot_N = 0.0
    max_robot_table_N = 0.0
    max_basket_lift_m = 0.0
    max_apple_lift_m = 0.0
    min_pelvis_z = 9.9
    max_tilt_deg = 0.0
    peak_vram_gb = 0.0

    reached_basket_on_table = False
    reached_apple_in_basket = False
    consecutive_both = 0
    max_consecutive_both = 0
    fall_streak = 0
    fell = False
    termination = "max_steps"
    chunk_idx = 0
    step = 0
    t_ep0 = time.monotonic()

    wrench = np.empty(6)
    step_interfoot = [0.0]

    def observe_substep(cur_scene, _substep):
        f = interfoot_force(cur_scene, wrench)
        if f > step_interfoot[0]:
            step_interfoot[0] = f

    try:
        for step in range(max_steps):
            tick = step % execute
            if tick == 0:
                ego_renderer.update_scene(scene.data, camera="ego")
                rgb = ego_renderer.render()
                p46 = extract_live_proprio46(scene)
                # Strictly real-robot-equivalent IMU-only heading (ZERO global world XYZ!):
                # chunk 0 anchors at arbitrary virtual origin (0, 0) + IMU yaw;
                # chunk n>=1 rebases onto in-memory old_queue[execute, 0, :2] + IMU yaw.
                imu_heading_pose = np.r_[0.0, 0.0, 0.0, scene.data.xquat[scene.body_ids[0]]]

                labels, infer_ms, vram_gb = policy.predict(
                    rgb,
                    p46,
                    instruction,
                    ode_steps=ode_steps,
                    seed=seed_base + chunk_idx,
                )
                infer_times_ms.append(infer_ms)
                peak_vram_gb = max(peak_vram_gb, vram_gb)

                queue, hands, seam = apply_chunk_handoff(
                    labels,
                    imu_heading_pose,
                    old_queue,
                    old_hands,
                    execute=execute,
                    blend=blend,
                    ankle_z_min=ankle_z_min,
                )
                old_queue = queue
                old_hands = hands
                chunk_idx += 1
                max_xy0_res = max(max_xy0_res, seam["raw_xy0_residual_m"])
                max_seam_m = max(max_seam_m, seam["unrebased_seam_m"])
                max_limb_jump_m = max(max_limb_jump_m, seam["pre_blend_limb_jump_m"])
                total_ankle_clamped += int(seam["ankle_z_clamped_count"])

            assert queue is not None and hands is not None
            idx = np.minimum(tick + np.arange(FUTURE + 1), len(queue) - 1)
            action = controller.act(queue[idx])
            step_interfoot[0] = 0.0
            scene.step(action, hands[tick], substep_observer=observe_substep)
            max_interfoot_N = max(max_interfoot_N, step_interfoot[0])

            c = scene.contacts()
            max_robot_table_N = max(max_robot_table_N, float(c["robot_table_N"]))
            b_ok = scene.basket_on_table(c)
            a_ok = scene.apple_in_basket(c)
            b_lift = float(scene.data.body("basket").xpos[2]) - basket_init_z
            a_lift = float(scene.data.body("apple").xpos[2]) - apple_init_z
            max_basket_lift_m = max(max_basket_lift_m, b_lift)
            max_apple_lift_m = max(max_apple_lift_m, a_lift)

            kp_all = scene.keypoints()
            kp0 = kp_all[0]
            if trace is not None:
                yaw_inv = Rotation.from_euler(
                    "z", Rotation.from_quat(kp0[3:7], scalar_first=True).as_euler("xyz")[2]
                ).inv()
                apple_w = scene.data.body("apple").xpos
                trace.append(
                    [
                        step,
                        float(hands[tick, 1]),
                        *yaw_inv.apply(apple_w - kp0[:3]),
                        *yaw_inv.apply(kp_all[3, :3] - kp0[:3]),
                        *(kp_all[3, :3] - apple_w),
                        float(apple_w[2]),
                    ]
                )
            pz = float(kp0[2])
            tilt = _pelvis_tilt_deg(kp0[3:])
            min_pelvis_z = min(min_pelvis_z, pz)
            max_tilt_deg = max(max_tilt_deg, tilt)

            if b_ok:
                reached_basket_on_table = True
            if a_ok:
                reached_apple_in_basket = True
            if reached_basket_on_table and b_ok and a_ok:
                consecutive_both += 1
                max_consecutive_both = max(max_consecutive_both, consecutive_both)
            else:
                consecutive_both = 0

            if writer is not None and ov_renderer is not None:
                ov_renderer.update_scene(scene.data, camera="overview")
                ego_renderer.update_scene(scene.data, camera="ego")
                hud = (
                    f"{case['case']} | t={step:4d} chk={chunk_idx:3d} ({infer_times_ms[-1]:.0f}ms) | "
                    f"pz={pz:.2f}m tilt={tilt:.0f}d | bsk={int(b_ok)} apl={int(a_ok)} hold={consecutive_both:2d} | "
                    f"hand=({hands[tick,0]:.2f},{hands[tick,1]:.2f})"
                )
                writer.append_data(
                    _compose_side_by_side(ov_renderer.render(), ego_renderer.render(), hud)
                )

            if pz < 0.35 or tilt > 75.0:
                fall_streak += 1
                if fall_streak >= 10:
                    fell = True
                    termination = "fell"
                    break
            else:
                fall_streak = 0

            if consecutive_both >= early_stop_hold:
                termination = "success"
                break
    finally:
        if writer is not None:
            writer.close()
        ego_renderer.close()
        if ov_renderer is not None:
            ov_renderer.close()

    success = bool((not fell) and reached_basket_on_table and max_consecutive_both >= 10)
    return {
        "case": case["case"],
        "episode": src_ep,
        "success": success,
        "termination": termination,
        "fell": fell,
        "steps_executed": step + 1,
        "chunks_queried": chunk_idx,
        "execute": execute,
        "blend": blend,
        "ankle_z_min_m": ankle_z_min,
        "ode_steps": ode_steps,
        "rtc": False,
        "milestones": {
            "basket_lifted": max_basket_lift_m >= 0.12,
            "basket_on_table": reached_basket_on_table,
            "apple_lifted": max_apple_lift_m >= 0.03,
            "apple_in_basket": reached_apple_in_basket,
            "max_consecutive_both_ticks": max_consecutive_both,
        },
        "physics": {
            "max_basket_lift_m": round(max_basket_lift_m, 4),
            "max_apple_lift_m": round(max_apple_lift_m, 4),
            "min_pelvis_z_m": round(min_pelvis_z, 4),
            "max_tilt_deg": round(max_tilt_deg, 2),
            "interfoot_peak_200hz_N": round(max_interfoot_N, 3),
            "robot_table_peak_50hz_N": round(max_robot_table_N, 3),
        },
        "handoff": {
            "max_raw_xy0_residual_m": round(max_xy0_res, 4),
            "max_unrebased_seam_m": round(max_seam_m, 4),
            "max_pre_blend_limb_jump_m": round(max_limb_jump_m, 4),
            "total_ankle_z_clamped": total_ankle_clamped,
        },
        "timing": {
            "mean_infer_ms": round(float(np.mean(infer_times_ms)), 2) if infer_times_ms else 0.0,
            "p95_infer_ms": round(float(np.percentile(infer_times_ms, 95)), 2) if infer_times_ms else 0.0,
            "wall_time_s": round(time.monotonic() - t_ep0, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
        },
        "randomization": rd,
        "video": str(video_path) if video_path is not None else None,
    }


def load_eval_cases(
    manifest_paths: Sequence[Path],
    *,
    selected_cases: Sequence[str] | None = None,
    ep2_only: bool = True,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen = set()
    for mp in manifest_paths:
        for item in json.loads(Path(mp).read_text(encoding="utf-8")):
            if ep2_only and int(item.get("episode", 2)) != 2:
                continue
            name = item["case"]
            if name in seen:
                continue
            seen.add(name)
            cases.append(item)
    if selected_cases:
        want = set(selected_cases)
        available = {c["case"] for c in cases}
        missing = sorted(want - available)
        if missing:
            raise ValueError(f"Unknown eval cases: {missing}")
        cases = [c for c in cases if c["case"] in want]
    return cases
