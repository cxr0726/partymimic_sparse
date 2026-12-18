"""Export verified L-9 Module 3 streams without changing the demonstration pool."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ...controller import Sparse5Controller
from ...openlambda_adapter import load_sparse5_parquet
from ..collector import _fk_certificate_1d
from ..vla_eval import build_l9_scene_from_case
from ..vla_export import (
    CONTROL_HZ,
    EGO_HEIGHT,
    EGO_WIDTH,
    VIDEO_KEY,
    _camera_pose_world,
    _fixed_list_array,
    _joint_groups,
    _measured_hand_closure,
    compute_impel_engagement,
    ego_video_feature,
    ego_video_writer,
)
from .delivery_contacts import DeliveryContacts
from .ik import replay_fk_certificate
from .stream import HANDOVER, LOOKAHEAD
from .terminal import Safety
from .verify import replay, write_json

NAME = "l9_recovery"
MIN_TEACHER = 5


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timeline(md):
    """Half-open B intervals, final C only. The last 10 rows are replay-only."""
    n = md["length"] - LOOKAHEAD
    segments = md["segments"]
    if not segments or n < MIN_TEACHER:
        raise ValueError("Missing repair or live trajectory")
    terminal = segments[-1].get("terminal", False)
    spans, physical_spans = [], []
    starts = []
    # 0 = rejected prefix / intermediate C, 1 = teacher, 2 = final C, 3 = preview.
    roles = np.zeros(md["length"], dtype=np.int8)
    roles[n:] = 3
    earliest = 0
    for i, s in enumerate(segments):
        a = s["takeover_t"]
        if s.get("terminal", False):
            if (
                i != len(segments) - 1
                or s["stage_id"] != "delivery"
                or s["handback_t"] is not None
                or s.get("end_t") != n
                or "handback_query" in s
                or "independent_t" in s
            ):
                raise ValueError("Terminal delivery cannot have a student continuation")
            b = n
        else:
            b = s["handback_t"]
            independent = s["independent_t"]
            if (
                type(b) is not int
                or type(independent) is not int
                or not b + LOOKAHEAD <= independent < n
                or not s.get("handback_query")
            ):
                raise ValueError("Missing independent student execution")
        if type(a) is not int or not earliest <= a <= b - MIN_TEACHER:
            raise ValueError("Invalid, short or overlapping repairs")
        physical_spans.append([a, b])
        if s.get("rung") == "post_miss":
            # Keep the true fork for physics. The first committed poses
            # and extrapolation are history, not positive regrasp labels.
            fork = s.get("fork_t", a)
            if (
                s["stage_id"] != "apple"
                or type(fork) is not int
                or fork < earliest
                or s.get("supervision_t") != fork + LOOKAHEAD + HANDOVER
                or a not in (fork, s["supervision_t"])
                or not 0
                <= s["first_close_t"]
                < fork
                < s["supervision_t"]
                < s["reclose_t"]
                < b
                or not fork <= s["reopen_t"] <= s["reclose_t"] - 5
                or b - s["supervision_t"] < MIN_TEACHER
            ):
                raise ValueError("Invalid post-miss supervision boundaries")
            a = s["supervision_t"]
        spans.append([a, b])
        roles[a:b] = 1
        starts.extend(range(a, b - MIN_TEACHER + 1))
        if b < n:
            earliest = independent + 1
    if not terminal:
        roles[b:n] = 2
        starts.extend(range(b, n))
    if physical_spans != md["repair_spans"] or md.get("terminal", False) != terminal:
        raise ValueError("Repair metadata does not match live segments")
    return roles, {
        "training_length": n,
        "terminal": terminal,
        "repair_spans": spans,
        "valid_sample_indices": starts,
    }


def training_segments(md, fields):
    """Match the OpenLambda reader's takeover_t to the supervised interval."""
    segments = [dict(s) for s in md["segments"]]
    for segment, (start, _) in zip(segments, fields["repair_spans"], strict=True):
        if start != segment["takeover_t"]:
            segment["fork_t"] = segment["takeover_t"]
            segment["takeover_t"] = start
    return segments


def check_candidate(md, case, stats_sha, onnx_sha, instruction):
    if not (
        md["split"] == "train"
        and md["case"] == case["case"]
        and md["instruction"] == instruction
        and md["stats_sha256"] == stats_sha
        and md["onnx_sha256"] == onnx_sha
        and md["mode"] == "certified_stream"
        and md["hz"] == CONTROL_HZ
        and md["p0_passed"] is True
        and md["outcome"] == "p0_passed"
        and not md["baseline"]["success"]
        and md["certified_stream"]
        and md["fk"]["passed"]
        and md["measured_fk"]["ok"]
        and md["max_pose_error"] < 1e-8
        and md["object_error_m"] < 1e-8
        and md["replay"]["ok"]
        and md["replay"]["force_closure"]
        and md["replay"]["hold"] >= 10
        and md["replay"]["foot_peak"] <= 1.0
    ):
        raise ValueError(f"Not an eligible certified training repair: {case['case']}")
    return timeline(md)


def check_replay(scene, onnx, md, z):
    """Reconstruct the complete stream at t=0 before exporting a single label."""
    if len(z["cmd"]) != md["length"]:
        raise ValueError("Archived length mismatch")
    checker = (
        (md["segments"][-1]["takeover_t"], Safety()) if md.get("terminal") else None
    )
    audit = DeliveryContacts()
    report, physical = replay(
        scene,
        Sparse5Controller(onnx, scene),
        z["cmd"],
        z["hands"],
        finish=checker,
        contacts=audit,
    )
    if audit.event or (
        "delivery_contacts" in md and md["delivery_contacts"] != audit.summary()
    ):
        raise ValueError("Unsafe or inconsistent delivery contacts in training replay")
    if report != md["replay"] or (checker and not checker[1].summary()["ok"]):
        raise ValueError("Independent physical replay failed")
    for k, v in physical.items():
        if not np.array_equal(v, z[k]):
            raise ValueError(f"Replay mismatch in {k}")
    if not (
        _fk_certificate_1d(scene, z["cmd"], z["witness"])["passed"]
        and replay_fk_certificate(scene, z["qpos"], z["measured"])["ok"]
    ):
        raise ValueError("Replay FK mismatch")


def _double(values):
    # Keep exact commands for bitwise replay. Sparse5 readers cast to float32
    # after loading, exactly as for the original demonstration columns.
    values = np.ascontiguousarray(values, dtype=np.float64).reshape(len(values), -1)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite command or witness")
    return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), values.shape[1])


def write_table(path, index, scene, md, z, roles):
    n = len(roles)
    groups = _joint_groups(scene.robot.joint_names)
    cam = scene.model.camera("ego").id
    columns = {
        key: []
        for key in (
            "obs.proprio",
            "obs.qvel",
            "obs.base_ang_vel_b",
            "obs.base_lin_vel_b",
            "obs.hand_q",
            "obs.meas_cam_pose_w",
            "label.impel_engagement",
        )
    }
    prior_kp = prior_hand = None
    for t, state in enumerate(z["state"]):
        # All observations refer to the same instant *before* action t.
        scene.restore(state)
        data = scene.data
        hand = _measured_hand_closure(scene)
        pelvis = data.xmat[scene.body_ids[0]].reshape(3, 3)
        v = scene.root_vadr
        columns["obs.proprio"].append(
            np.r_[data.qpos[scene.q_indices], hand, -pelvis[2]]
        )
        columns["obs.qvel"].append(data.qvel[scene.v_indices].copy())
        columns["obs.base_ang_vel_b"].append(data.qvel[v + 3 : v + 6].copy())
        columns["obs.base_lin_vel_b"].append(pelvis.T @ data.qvel[v : v + 3])
        columns["obs.hand_q"].append(data.qpos[scene.hand_q].ravel().copy())
        columns["obs.meas_cam_pose_w"].append(_camera_pose_world(scene, cam))
        kp = z["measured"][t]
        columns["label.impel_engagement"].append(
            compute_impel_engagement(
                scene,
                scene.contacts(),
                groups,
                prior_kp,
                kp,
                prior_hand,
                hand,
                z["hands"][t],
            )
        )
        prior_kp, prior_hand = kp, hand
    # Coarse task milestones are descriptive. Controller transitions live in
    # repair_spans and meta.recovery_role and must never be inferred from stage_id.
    marks = md["replay"]["milestones"]
    stages = np.zeros(n, dtype=np.int32)
    for milestone, stage in (("M1", 1), ("M2", 2), ("M3", 4)):
        if milestone in marks:
            stages[marks[milestone] :] = stage
    stages[md["segments"][-1].get("upright_t", n - LOOKAHEAD) :] = 5
    tick = np.arange(n, dtype=np.int64)
    table = pa.table(
        {
            "episode_index": np.full(n, index, dtype=np.int64),
            "frame_index": tick,
            "timestamp": (tick / CONTROL_HZ).astype(np.float32),
            "task_index": np.zeros(n, dtype=np.int64),
            "meta.stage_id": stages,
            "meta.recovery_role": roles,
            **{k: _fixed_list_array(np.asarray(arr)) for k, arr in columns.items()},
            "obs.meas_pelvis_pose_w": _fixed_list_array(z["measured"][:, 0]),
            "obs.meas_kp_pose_w": _fixed_list_array(z["measured"].reshape(n, -1)),
            "cmd.ref_kp_pose_w": _double(z["cmd"]),
            "cmd.hand_action": _double(z["hands"]),
            "audit.fk_witness": _double(z["witness"]),
        }
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    pq.write_table(table, path, compression="zstd")
    recovered = load_sparse5_parquet(path)
    if not np.array_equal(recovered["proprio"], z["proprio"].astype(np.float32)):
        raise ValueError("46D proprio roundtrip failed")
    for k, key in (
        ("cmd.ref_kp_pose_w", "cmd"),
        ("cmd.hand_action", "hands"),
        ("audit.fk_witness", "witness"),
    ):
        data = pq.read_table(path, columns=[k])[k].combine_chunks().values.to_numpy()
        if not np.array_equal(data, z[key].ravel()):
            raise ValueError(f"Lossy roundtrip for {k}")


def _frames(source, scene, states):
    """A previously rendered FM cache is optional. Stream raw frames straight to H.264."""
    if (source / "rgb.npy").is_file():
        frames = np.load(source / "rgb.npy", mmap_mode="r", allow_pickle=False)
        if (
            frames.shape != (len(states), EGO_HEIGHT, EGO_WIDTH, 3)
            or frames.dtype != np.uint8
        ):
            raise ValueError("Need one 640x360 RGB frame per input row")
        yield from frames
        return
    with mj.Renderer(scene.model, EGO_HEIGHT, EGO_WIDTH) as renderer:
        for state in states:
            scene.restore(state)
            renderer.update_scene(scene.data, camera="ego")
            yield renderer.render()


def write_video(path, frames, n, scored_ticks=()):
    scored = {}
    path.parent.mkdir(exist_ok=True, parents=True)
    with ego_video_writer(path) as writer:
        for tick, frame in enumerate(frames):
            if tick in scored_ticks:
                scored[tick] = frame.copy()
            writer.append_data(frame)
    with imageio.get_reader(str(path)) as reader:
        if reader.count_frames() != n or reader.get_meta_data()["fps"] != CONTROL_HZ:
            raise ValueError("Invalid encoded frame count or fps")
    return scored


def sampling_plan(start_counts, recovery_share=0.30):
    """Preserve the original frame-uniform distribution conditional on drawing a demo."""
    if (
        not 0 < recovery_share < 1
        or not start_counts
        or NAME in start_counts
        or any(type(n) is not int or n <= 0 for n in start_counts.values())
    ):
        raise ValueError(
            "Need positive original start counts and a recovery share in (0,1)"
        )

    def group(name, weight, datasets, episode_mode):
        return {
            "name": name,
            "action_space": "robot_partymimic_sparse5",
            "weight": weight,
            "datasets": {"mode": "explicit", "weights": datasets},
            "task": {"mode": "none", "key": None},
            "episode": {"mode": episode_mode},
            "timestep": {"mode": "uniform"},
        }

    return {
        "strategy": "hierarchical_iid",
        "groups": [
            group("original", 1 - recovery_share, start_counts, "valid_frames"),
            group("recovery", recovery_share, {NAME: 1.0}, "uniform"),
        ],
    }


def fm_annotation(row, meta_sha, trajectory_sha, rgb, *, rerendered=False):
    """FM is optional diagnostics, never an inclusion or sampling rule."""
    if row is None or "fm_loss_score" not in row:
        return {"fm_loss_score": None}
    if row["metadata_sha256"] != meta_sha or row["trajectory_sha256"] != trajectory_sha:
        raise ValueError("Stale FM score for a different trajectory")
    selected = np.stack([rgb[t] for t in row["block_starts"]])
    rgb_sha = hashlib.sha256(selected.tobytes()).hexdigest()
    # Independent EGL renders of the same states can differ by a few least
    # significant pixel bits. Never attest bitwise equality for those images.
    exact_rgb = rgb_sha == row["scored_rgb_sha256"]
    if not exact_rgb and not rerendered:
        raise ValueError("FM score was computed from different observations")
    score = row["fm_loss_score"]
    q95 = row.get("q95")
    return {
        "fm_loss_score": score,
        "fm_exact_rgb": exact_rgb,
        "fm_train_q95": q95,
        "fm_above_q95": None if q95 is None else score > q95,
        "fm_phase": row["phase"],
        "fm_block_starts": row["block_starts"],
        "fm_block_scores": row["block_scores"],
    }


def _export_episode(
    root, index, source, case, meta, onnx, assets, hashes, scores, cache
):
    md = read_json(source / "metadata.json")
    instruction = meta["datalist"][0]["tasks"][0]
    roles, fields = check_candidate(md, case, *hashes, instruction)
    skill = read_json(assets / "skills" / f"episode_{case['episode']:06d}.json")
    scene, layout = build_l9_scene_from_case(skill, case, assets)
    if layout != md["layout"]:
        raise ValueError(f"Manifest layout differs for {case['case']}")
    with np.load(source / "trajectory.npz", allow_pickle=False) as archive:
        z = dict(archive)
    check_replay(scene, onnx, md, z)
    keys = {
        "episode_index": index,
        "episode_chunk": index // meta["chunks_size"],
        "video_key": VIDEO_KEY,
    }
    write_table(root / meta["data_path"].format(**keys), index, scene, md, z, roles)
    score = scores.get(md["case"])
    ticks = set((score or {}).get("block_starts", ()))
    if cache is not None:
        ticks.update(cache[1])
    rgb = write_video(
        root / meta["video_path"].format(**keys),
        _frames(source, scene, z["state"]),
        len(roles),
        ticks,
    )
    meta_sha = digest(source / "metadata.json")
    file_sha = digest(source / "trajectory.npz")
    if cache is not None:
        folder, starts = cache
        np.savez_compressed(
            folder / f"{file_sha}.npz",
            ticks=starts,
            frames=np.stack([rgb[t] for t in starts]),
        )
    segments = training_segments(md, fields)
    item = {
        "episode_index": index,
        "length": len(roles),
        "tasks": [instruction],
        "case": md["case"],
        "source_episode_index": case["episode"],
        "layout": layout,
        "seed_base": md["seed_base"],
        "source_checkpoint": "/".join(Path(md["model"]).parts[-2:]),
        "source_execute": md["execute"],
        "source_batch_inference": md.get("batch_inference", False),
        "source_metadata_sha256": meta_sha,
        "source_trajectory_sha256": file_sha,
        "p0_passed": True,
        "table_peak_N": md["replay"]["table_peak"],
        "stage_id": md["segments"][0]["stage_id"],
        "segments": segments,
        **fields,
        **fm_annotation(
            score, meta_sha, file_sha, rgb, rerendered=not (source / "rgb.npy").exists()
        ),
    }
    if len(md["segments"]) == 1:
        item.update(takeover_t=segments[0]["takeover_t"], handback_t=md["handback_t"])
    return item


def _load_original(source, data_root):
    """Treat the frozen split and normalization files as immutable inputs."""
    manifest = read_json(source / "manifest.json")
    (p0,) = (source / "train").glob("*p0*.json")
    original = read_json(p0)
    stats = read_json(source / "stats" / p0.name)
    counts = {}
    for name, split in manifest["datasets"].items():
        frozen = read_json(source / "stats" / f"{name}.json")
        if (
            frozen != {**stats, "dataset_name": name}
            or frozen["training_episodes"][name] != split["train"]
        ):
            raise ValueError("Original stats or training split differ")
        if set(split["validation"]) & set(split["train"]):
            raise ValueError("Train/validation episode overlap")
        for key in ("train", "validation"):
            if not split[key]:
                continue
            meta = read_json(source / key / f"{name}.json")
            if [row["episode_index"] for row in meta["datalist"]] != split[key]:
                raise ValueError("Original split changed")
            for row in meta["datalist"]:
                parent = row.get("p1a", {}).get("parent_case", row["case"])
                if (parent in manifest["validation_parents"]) != (key == "validation"):
                    raise ValueError("Training and validation parents must be disjoint")
            if not (data_root / meta["root_path"]).is_dir():
                raise FileNotFoundError(meta["root_path"])
            if key == "train":
                counts[name] = sum(
                    len(row["valid_sample_indices"]) for row in meta["datalist"]
                )
    if sum(counts.values()) != manifest["valid_train_proprio_rows"]:
        raise ValueError("Frozen training start count differs from the original bundle")
    return manifest, original, stats, counts, digest(source / "stats" / p0.name)


def _include_previous(folder, root, original, sha, forbidden):
    """Copy immutable episode payloads without re-rendering or renumbering them."""
    if folder is None:
        return []
    manifest = read_json(folder / "manifest.json")
    meta = read_json(folder / "train" / f"{NAME}.json")
    if (
        manifest["recovery"]["frozen_p0_stats_sha256"] != sha
        or meta["dataset_name"] != NAME
        or any(
            meta[k] != original[k]
            for k in (
                "video_key",
                "data_path",
                "video_path",
                "chunks_size",
                "fps",
                "coordinate_contract",
            )
        )
        or manifest["datasets"][NAME]["validation"]
    ):
        raise ValueError("Incompatible recovery bundle")
    rows = meta["datalist"]
    if manifest["datasets"][NAME]["train"] != list(range(len(rows))) or len(
        {row["case"] for row in rows}
    ) != len(rows):
        raise ValueError("Invalid recovery split or duplicates")
    for i, row in enumerate(rows):
        _, fields = timeline(row)
        if (
            row["episode_index"] != i
            or row["case"] in forbidden
            or row.get("p0_passed") is not True
            or row["tasks"] != original["datalist"][0]["tasks"]
            or any(row[k] != v for k, v in fields.items())
        ):
            raise ValueError(f"Invalid existing episode {i}")
        for template in ("data_path", "video_path"):
            rel = original[template].format(
                episode_index=i,
                episode_chunk=i // original["chunks_size"],
                video_key=VIDEO_KEY,
            )
            target = root / rel
            target.parent.mkdir(exist_ok=True, parents=True)
            try:
                os.link(folder / rel, target)
            except OSError:
                shutil.copy2(folder / rel, target)
    return rows


def export_bundle(
    *,
    model,
    data_root,
    out,
    runs,
    cases,
    forbidden,
    assets,
    onnx,
    fm_report=None,
    fm_cache=None,
    recovery_share=0.30,
    base_bundle=None,
    workers=1,
):
    """Build one atomic training bundle next to (never inside) the two source datasets."""
    source = model / "data_bundle"
    manifest, original, stats, counts, sha = _load_original(source, data_root)
    if out.exists() or out.parent.resolve() != data_root.resolve():
        raise ValueError("Choose a new bundle directory directly below data-root")
    forbidden = set(forbidden) | set(manifest["validation_parents"])
    layouts = {item["case"]: item for item in cases}
    if len(layouts) != len(cases):
        raise ValueError("Repeated case in layout manifest")
    by_case = {}
    for path in runs:
        md = read_json(path / "metadata.json")
        name = md["case"]
        if (
            name in forbidden
            or name not in layouts
            or name in by_case
            or md.get("split") != "train"
            or md.get("parent_case") in forbidden
        ):
            raise ValueError(f"Unknown, repeated or held-out training parent: {name}")
        by_case[name] = path
    if not by_case:
        raise ValueError("No P0 training repairs")
    scores = {}
    if fm_report is not None:
        report = read_json(fm_report)
        if (
            report["stats_sha256"] != sha
            or Path(report["model"]).resolve() != model.resolve()
        ):
            raise ValueError("FM anchor differs from the training anchor")
        # Read every score, including high scores, independent of legacy gate flags.
        scores = {row["case"]: row for row in report["candidates"] if row.get("case")}
    plan = sampling_plan(counts, recovery_share)
    hashes = sha, digest(onnx)
    with TemporaryDirectory(dir=data_root, prefix=".recovery-") as temp:
        root = Path(temp) / "bundle"
        shutil.copytree(source, root)
        rows = _include_previous(base_bundle, root, original, sha, forbidden)
        if by_case.keys() & {row["case"] for row in rows}:
            raise ValueError("A new run duplicates a previously exported case")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            jobs = [
                executor.submit(
                    _export_episode,
                    root,
                    i,
                    path,
                    layouts[name],
                    original,
                    onnx,
                    assets,
                    hashes,
                    scores,
                    (fm_cache or {}).get(name),
                )
                for i, (name, path) in enumerate(
                    sorted(by_case.items()), start=len(rows)
                )
            ]
            for job in jobs:
                item = job.result()
                rows.append(item)
                print(
                    f"{item['case']}: {item['length']} rows, {len(item['valid_sample_indices'])} starts",
                    flush=True,
                )
        layouts_seen = {json.dumps(r["layout"], sort_keys=True) for r in rows}
        if len(layouts_seen) != len(rows):
            raise ValueError("Duplicate physical recovery layout")
        # P0 and P1-A stats remain byte-identical. DatasetNormalizer validates
        # the dataset key even when the two numerical transformations are shared.
        write_json(root / "stats" / f"{NAME}.json", {**stats, "dataset_name": NAME})
        train = {
            **original,
            "dataset_name": NAME,
            "root_path": out.name,
            "normalization_path": f"../stats/{NAME}.json",
            "episode_count": len(rows),
            "sparse5_recovery": True,
            "datalist": rows,
            "sparse5_sampling": {
                "teacher_weight": 3.0,
                "handback_weight": 2.0,
                "continuation_weight": 1.0,
                "grip_weight": 2.5,
                "idle_weight": 0.2,
                "handback_window": 25,
                "grip_window": 25,
            },
        }
        write_json(root / "train" / f"{NAME}.json", train)
        manifest["sampling"] = plan
        manifest["datasets"][NAME] = {
            "train": list(range(len(rows))),
            "validation": [],
            "normalization_group": stats["normalization_group"],
        }
        manifest["recovery"] = {
            "frozen_p0_stats_sha256": sha,
            "fm_policy": "diagnostic_only",
            "anchor": model.name,
            "preview_ticks": LOOKAHEAD,
            "min_teacher_ticks": MIN_TEACHER,
            "total_rows": sum(r["length"] for r in rows),
            "eligible_starts": sum(len(r["valid_sample_indices"]) for r in rows),
        }
        write_json(root / "manifest.json", manifest)
        meta = root / "meta"
        meta.mkdir()
        task = rows[0]["tasks"][0]
        (meta / "tasks.jsonl").write_text(
            json.dumps({"task_index": 0, "task": task}) + "\n"
        )
        (meta / "episodes.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
        )
        write_json(
            meta / "info.json",
            {
                "fps": CONTROL_HZ,
                "total_episodes": len(rows),
                "total_frames": manifest["recovery"]["total_rows"],
                "data_path": train["data_path"],
                "video_path": train["video_path"],
                "video_key": VIDEO_KEY,
                "features": {VIDEO_KEY: ego_video_feature()},
                "recovery_roles": ["excluded", "teacher", "final_student", "preview"],
            },
        )
        root.rename(out)
    return manifest["recovery"]
