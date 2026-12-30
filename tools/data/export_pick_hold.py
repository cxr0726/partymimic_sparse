"""Build a portable OpenLambda bundle from validated Pick-and-Hold triples.

Run from PartyMimic using its Python environment, after physics and rendering.
The output keeps the original frame clock. SelectiveTimeline limits supervision
to the planted segment, without copying, seeking forward or recoding any video.

    PYTHONPATH=src .venv/bin/python -m tools.data.export_pick_hold --root ROOT
    ../openlambda/.venv/bin/python tools/data/verify_pick_hold.py --root ROOT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from partymimic.evokeypoint.l9.vla_export import (
    CONTROL_HZ,
    VIDEO_KEY,
    _fixed_list_array,
    _quantile_stats,
    ego_video_feature,
)
from partymimic.evokeypoint.openlambda_adapter import (
    ACTION_DIM,
    ACTION_SPACE_NAME,
    CHUNK_FRAMES,
    COORDINATE_CONTRACT,
    DEX3_TO_HUMANO_FINGER_ORDER,
    NORMALIZATION_CONTRACT,
    PROPRIO_DIM,
    _quat_wxyz_to_matrix,
    compose_humano46_proprio,
    encode_chunk_numpy,
)
from partymimic.evokeypoint.pick_hold.layouts import FAR_EDGES, RIGHT_EDGES
from partymimic.evokeypoint.pick_hold.scene import ASSETS, SingleScene
from partymimic.evokeypoint.scene import FINGERS
from partymimic.evokeypoint.t2.replay import require_accepted
from partymimic.g1.g1_constants import G1_JOINT_NAMES

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.pick_hold_render.batch import check_manifest, episode, sha

DATASET = "pick_and_hold_sparse5"
CONTRACT = "lambda0_velocity_v1"
HOLD = 50
ENTRY_SETTLE = 20  # Planted IK blends for 15 ticks, walk-to-station IK for 20.
MIN_TARGET = 5  # OpenLambda SelectiveTimeline's minimum teacher suffix
NOUN = {"apple": "apple", "bottle": "bottle", "can": "can", "milk": "milk carton"}
STAGES = ["walk", "settle", "reach", "close_and_lift", "hold"]
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def split_cases(proposals, expected, validation, seed):
    """Select whole physical sources before expanding appearances."""
    groups = defaultdict(list)
    if len(proposals) != expected or expected <= 0 or validation < 0:
        raise ValueError("Wrong physical count or invalid validation quota")
    if len({p["source_index"] for p in proposals}) != expected:
        raise ValueError("Duplicate physical slot")
    if len({p["proposal_id"] for p in proposals}) != expected:
        raise ValueError("Duplicate proposal ID")
    for p in proposals:
        if p["asset"] not in ASSETS or p["group"] not in ("near", "far"):
            raise ValueError(f"Unknown source group: {p}")
        groups[p["asset"], p["group"]].append(p)
    strata = len(ASSETS) * 2
    if expected >= strata and (
        len(groups) != strata
        or any(len(g) * strata != expected for g in groups.values())
    ):
        raise ValueError("Uneven asset or near/far counts")
    held = set()
    for (_, group), rows in groups.items():
        if validation >= len(rows):
            raise ValueError("Every stratum needs at least one training trajectory")
        # Stable under input reordering, even if CPU retries finish out of order.
        rows.sort(
            key=lambda row: hashlib.sha256(
                f"{seed}/{row['proposal_id']}".encode()
            ).digest()
        )
        if validation == 3:
            rows = _thirds(rows, group)
        held.update(row["proposal_id"] for row in rows[:validation])
    return held


def _thirds(rows, group):
    """One source per lateral third. Prefer three distinct distance thirds too."""
    tiers = [[], [], []]
    for row in rows:
        index = np.searchsorted(RIGHT_EDGES[1:-1], row["right"], side="right")
        tiers[index].append(row)
    if not all(tiers):
        raise ValueError("Cannot hold out one source in every lateral third")
    if group == "near":
        return [tier[0] for tier in tiers]
    edges = np.linspace(FAR_EDGES[0], FAR_EDGES[-1], 4)

    # Only six assignments. Resolve ties by the seed-based ordering above.
    def best(order):
        def cost(row, desired):
            actual = np.searchsorted(edges[1:-1], row["gap"], side="right")
            return abs(desired - actual)

        chosen = [
            min((cost(row, desired), i) for i, row in enumerate(tier))
            for tier, desired in zip(tiers, order, strict=True)
        ]
        return sum(c for c, _ in chosen), tuple(i for _, i in chosen)

    _, indices = min(map(best, permutations(range(3))))
    return [tier[i] for tier, i in zip(tiers, indices, strict=True)]


def supervision(n, walk, reach, close, ready):
    """Source tick t remains video and Parquet row t. Intervals are half-open."""
    stop = ready + HOLD
    first = walk + ENTRY_SETTLE
    if not (0 <= walk < first < reach < close < ready < stop <= n):
        raise ValueError("Unordered events or incomplete hold")
    starts = np.arange(n)
    active = (starts >= first) & (starts <= stop - MIN_TARGET)
    mask = active[:, None] & (starts[:, None] + np.arange(CHUNK_FRAMES) < stop)
    stages = np.searchsorted([walk, reach, close, ready], starts, side="right")
    return stop, np.flatnonzero(active).tolist(), mask, stages.astype(np.int32)


@lru_cache(maxsize=len(ASSETS))
def _joint_map(asset):
    # Only target coordinates change within an asset. Read compiled addresses,
    # since MuJoCo joint order is different from both the SDK and HUMANO orders.
    scene = SingleScene(asset, 0.55, [-0.5, -0.15])
    return (
        scene.model.nq,
        scene.root_qadr,
        scene.q_indices,
        scene.hand_q,
        scene.hand_closed,
    )


def observation(asset, pre):
    nq, root, sdk, finger_idx, closed = _joint_map(asset)
    if pre.shape != (len(pre), nq) or not np.isfinite(pre).all():
        raise ValueError("Unexpected pre-action qpos")
    pelvis = pre[:, root : root + 7]
    gravity = -_quat_wxyz_to_matrix(pelvis[:, 3:])[:, 2]
    fingers = pre[:, finger_idx]
    closure = np.clip((fingers * closed).sum(-1) / (closed**2).sum(-1), 0, 1)
    raw = np.column_stack((pre[:, sdk], closure, gravity))
    hands = fingers.reshape(len(pre), 14)
    return raw, hands, pelvis, compose_humano46_proprio(raw, hands)


def _labels(source, report, first, task_id):
    winner = report["logs"][-1]
    require_accepted(winner["certificates"])
    walk = winner["station"]["walk_ticks"]
    proposal = report["proposal"]
    with np.load(source / "pick_hold.npz", allow_pickle=False) as data:
        pre, cmd, hand = data["pre"], data["cmd"], data["hand"]
        reach, close, ready = (int(data[k]) for k in ("reach", "close", "ready"))
        n = len(pre)
        if not (
            (walk > 0) == (proposal["group"] == "far")
            and ("walk_ticks" not in data or int(data["walk_ticks"]) == walk)
            and (reach, close) == (winner["reach"], winner["close"])
            and cmd.shape == (n, 6, 7)
            and np.allclose(np.linalg.norm(cmd[..., 3:], axis=-1), 1, atol=1e-6, rtol=0)
            and hand.shape == (n, 2)
            and np.all((hand >= 0) & (hand <= 1))
            and not hand[:close, 1].any()
            and hand[close, 1] > 0
            and (hand[ready:, 1] > 0.5).all()
        ):
            raise ValueError(f"Unexpected command or event timing in {source}")
    stop, valid, mask, stages = supervision(n, walk, reach, close, ready)
    raw, hands, pelvis, proprio = observation(proposal["asset"], pre)
    ticks = np.arange(n, dtype=np.int64)
    table = pa.table(
        {
            "episode_index": np.full(n, first, dtype=np.int64),
            "frame_index": ticks,
            "timestamp": (ticks / CONTROL_HZ).astype(np.float32),
            "task_index": np.full(n, task_id, dtype=np.int64),
            "meta.stage_id": stages,
            "meta.valid_mask": pa.FixedSizeListArray.from_arrays(
                pa.array(mask.ravel()), CHUNK_FRAMES
            ),
            "obs.proprio": _fixed_list_array(raw),
            "obs.hand_q": _fixed_list_array(hands),
            "obs.meas_pelvis_pose_w": _fixed_list_array(pelvis),
            "cmd.ref_kp_pose_w": _fixed_list_array(cmd.reshape(n, 42)),
            "cmd.hand_action": _fixed_list_array(hand),
        }
    )
    # One terminal teacher interval on the original clock. No student or
    # release suffix follows. The handler uses this to mask starts and targets.
    fields = {
        "length": n,
        "walk_ticks": walk,
        "reach": reach,
        "close": close,
        "ready": ready,
        "training_start": valid[0],
        "training_length": stop,
        "repair_spans": [[valid[0], stop]],
        "terminal": True,
        "valid_sample_indices": valid,
    }
    arrays = (
        proprio,
        cmd.astype(np.float32),
        hand.astype(np.float32),
        pelvis.astype(np.float32),
    )
    return fields, table, arrays


def _channels():
    fingers = [FINGERS[i] for i in DEX3_TO_HUMANO_FINGER_ORDER]
    state = [
        *G1_JOINT_NAMES[:22],
        *(f"left_hand_{f}" for f in fingers),
        *G1_JOINT_NAMES[22:],
        *(f"right_hand_{f}" for f in fingers),
        *(f"gravity_{axis}" for axis in "xyz"),
    ]
    action = []
    for part in (
        "pelvis",
        "torso",
        "left_wrist",
        "right_wrist",
        "left_ankle",
        "right_ankle",
    ):
        if part != "torso":
            action.extend(f"{part}.{axis}" for axis in "xyz")
        action.extend(f"{part}.R[{i},{j}]" for i in range(3) for j in range(2))
    return state, [*action, "left_hand_cmd", "right_hand_cmd"]


def _audit(values, stats, names, samples, *, actions):
    """Describe existing train-split labels. Do not adjust scales or clip."""
    widths = []
    for row, _ in samples:
        starts = row["valid_sample_indices"]
        widths.append(
            np.cumsum(
                [
                    min(CHUNK_FRAMES, row["training_length"] - t) if actions else 1
                    for t in starts
                ]
            )
        )
    boundaries = np.cumsum([w[-1] for w in widths])
    channels = []
    for i, name in enumerate(names):
        raw = values[:, i].astype(np.float32, copy=False)
        low, scale = np.float32(stats["q01"][i]), np.float32(stats["scale"][i])
        # Match DatasetNormalizer float32 arithmetic, including the lower anchor.
        magnitude = np.abs((raw - low) / (np.float32(2) * scale) * 2 - 1)
        peak = int(magnitude.argmax())
        source = int(np.searchsorted(boundaries, peak, side="right"))
        rel = peak - int(boundaries[source - 1] if source else 0)
        k = int(np.searchsorted(widths[source], rel, side="right"))
        tick = samples[source][0]["valid_sample_indices"][k]
        channels.append(
            {
                "index": i,
                "name": name,
                "scale": float(scale),
                "max_abs_normalized": float(magnitude[peak]),
                "count_abs_gt_5": int(np.count_nonzero(magnitude > 5)),
                "raw_at_peak": float(raw[peak]),
                "case": samples[source][0]["case"],
                "window_start": tick,
                "offset": rel - int(widths[source][k - 1] if k else 0),
            }
        )
    return {"rows": len(values), "channels": channels}


def _stats(samples, train):
    """Fit each physical training source once. Never include walking or padding."""
    count = sum(
        sum(
            min(CHUNK_FRAMES, row["training_length"] - a)
            for a in row["valid_sample_indices"]
        )
        for row, _ in samples
    )
    actions = np.empty((count, ACTION_DIM), dtype=np.float32, order="F")
    states = []
    offset = 0
    for row, (proprio, cmd, hand, pelvis) in samples:
        starts = row["valid_sample_indices"]
        states.append(proprio[starts])
        for t in starts:
            end = min(row["training_length"], t + CHUNK_FRAMES)
            actions[offset : offset + end - t] = encode_chunk_numpy(
                cmd[t:end], hand[t:end], pelvis[t]
            )
            offset += end - t
    if offset != count:
        raise ValueError("Missing training rows")
    states = np.concatenate(states)
    stats = {
        "schema_version": 1,
        "dataset_name": DATASET,
        "action_space": ACTION_SPACE_NAME,
        "coordinate_contract": COORDINATE_CONTRACT,
        "normalization_contract": NORMALIZATION_CONTRACT,
        "release_contract": CONTRACT,
        "method": "q01_q99",
        "clip": None,
        "normalization_group": DATASET,
        "training_episodes": {DATASET: train},
        "physical_sources": len(samples),
        "valid_action_rows": count,
        "valid_proprio_rows": len(states),
        "action_dim": ACTION_DIM,
        "proprio_dim": PROPRIO_DIM,
        "action": _quantile_stats(actions),
        "proprio": _quantile_stats(states),
    }
    state_names, action_names = _channels()
    audit = {
        "scope": "train, one copy per physical source, all valid starts and unpadded target rows",
        "proprio": _audit(
            states, stats["proprio"], state_names, samples, actions=False
        ),
        "action": _audit(actions, stats["action"], action_names, samples, actions=True),
    }
    return stats, audit


def _metadata(dest, rows, tasks, samples, seed):
    common = {
        "dataset_name": DATASET,
        "release_contract": CONTRACT,
        "action_space": ACTION_SPACE_NAME,
        "coordinate_contract": COORDINATE_CONTRACT,
        "fps": CONTROL_HZ,
        "chunks_size": 1000,
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "video_key": VIDEO_KEY,
    }
    bundle = dest / "bundle"
    split = {}
    for name in ("train", "validation"):
        records = [row for row in rows if row["split"] == name]
        split[name] = [row["episode_index"] for row in records]
        if records:
            dump(
                bundle / name / f"{DATASET}.json",
                dict(
                    **common,
                    handler="lambda0.data.domain_handler.sparse5:Sparse5EpisodeHandler",
                    embodiment_id=1,
                    root_path="sparse5",
                    episode_count=len(records),
                    normalization_path=f"../stats/{DATASET}.json",
                    normalization_contract=NORMALIZATION_CONTRACT,
                    sparse5_sampling={"grip_weight": 1.0, "idle_weight": 1.0},
                    sample_weight=1.0,
                    datalist=records,
                ),
            )
    stats, audit = _stats(samples, split["train"])
    dump(dest / "meta/normalization_audit.json", audit)
    dump(bundle / "stats" / f"{DATASET}.json", stats)
    plan = {
        "strategy": "hierarchical_iid",
        "groups": [
            {
                "name": "pick_and_hold",
                "action_space": ACTION_SPACE_NAME,
                "weight": 1.0,
                "datasets": {"mode": "explicit", "weights": {DATASET: 1.0}},
                "task": {"mode": "none", "key": None},
                "episode": {"mode": "uniform"},
                "timestep": {"mode": "uniform"},
            }
        ],
    }
    dump(
        bundle / "manifest.json",
        {
            "contract": CONTRACT,
            "bundle_version": 2,
            "seed": seed,
            "sampling": plan,
            "split_unit": "physical_source",
            "validation_fraction": len(split["validation"]) / len(rows),
            "datasets": {DATASET: {"normalization_group": DATASET, **split}},
        },
    )
    info = dict(
        **common,
        total_episodes=len(rows),
        total_frames=sum(row["length"] for row in rows),
        physical_sources=len(rows) // 3,
        training_sources=len(samples),
        validation_sources=len(split["validation"]) // 3,
        total_tasks=len(tasks),
        hold_ticks=HOLD,
        entry_settle_ticks=ENTRY_SETTLE,
        stage_names=STAGES,
        video=ego_video_feature(),
        training_starts=stats["valid_proprio_rows"],
        training_action_rows=stats["valid_action_rows"],
    )
    meta = dest / "meta"
    dump(meta / "info.json", info)
    for name, items in (("episodes", rows), ("tasks", tasks)):
        with (meta / f"{name}.jsonl").open("w") as f:
            for row in items:
                print(json.dumps(row, allow_nan=False), file=f)
    (dest / "README.md").write_text(
        f"""# Pick-and-Hold · OpenLambda

保留整个数据根目录 ROOT，包括 episodes、videos、sparse5。复制时使用保留相对软链接的工具。sparse5/videos 下的索引指向 ROOT/videos，视频只存一份。

物理源 {info["physical_sources"]} 条，训练 {info["training_sources"]}、验证 {info["validation_sources"]}。每条有 3 种外观，按同一物理源分组。验证按物体和近远组分别留出布局。每组留 3 条时按右偏三档各选 1 条，远组优先覆盖近、中、远三个距离区间。

- 时间轴从 0 起，50 Hz。第 t 帧和本体均取自 pre[t]，对应手指与参考命令 t。meta/episodes.jsonl 记录动作事件与视频摘要。
- 保留完整补步和持稳过程。walk_ticks 为程序补步时长，原地示范取 0。原地起势的 IK 过渡为 15 拍，补步后为 20 拍。统一取 training_start = walk_ticks + {ENTRY_SETTLE}，距伸手事件仍有 28 拍。训练教师段为 [training_start, ready+{HOLD})。程序步行、起势混合与多余保持段不参与监督和统计。这里使用离线事件切点，部署时仍需确认驻稳和可交接状态。
- repair_spans 用于复用 SelectiveTimeline 的教师区间逻辑。没有混入失败恢复轨迹。剩余至少 {MIN_TARGET} 拍才可采样。Parquet 的 meta.valid_mask 是每个起点对应的 {CHUNK_FRAMES} 拍掩码，加载器按区间生成相同的目标掩码。
- stats 仅用训练物理源的合法起点和未填充标签拟合，每种外观的动作相同，每个物理源只计一次。验证集复用训练统计。
- 训练前检查 meta/normalization_audit.json。它单独列出归一化后各通道的最大绝对值、超过 5 的行数和峰值来源。动作按每个合法预测窗逐行统计，重叠窗中的同一时刻可重复计入。window_start 和 offset 从 0 开始，二者之和对应原控制拍。窄量程可能放大踝姿和手指通道，审计不修改分位数或原始值。

## 加载

使用支持 SelectiveTimeline 的 OpenLambda。训练配置 data_root 指向 ROOT，data 指向 ROOT/sparse5/bundle。直接使用包内 hierarchical_iid 采样与统一 q01/q99，避免重新按外观分割。首版可从 midtrain 初始化，action space ID 为 6，num_actions 为 50，关闭旧 L9、T2 评测回调与重抓入口采样。已有整程策略的归一化与此包不同。

在 PartyMimic 仓库中运行以下校验命令，ROOT 替换成数据根目录。

    ../openlambda/.venv/bin/python tools/data/verify_pick_hold.py --root ROOT
"""
    )
    return info


def export(root, *, expected=480, validation_per_group=3, seed=297):
    root = Path(root).resolve()
    published = root / "sparse5"
    if published.exists() or published.is_symlink():
        raise FileExistsError(published)
    reports = {}
    for path in sorted((root / "episodes").glob("*/report.json")):
        report = json.loads(path.read_text())
        prop = report["proposal"]
        if (
            path.parent.name != prop["proposal_id"]
            or report["layout"]["asset"] != prop["asset"]
            or not report["accepted"]
        ):
            raise ValueError(f"Unexpected source: {path}")
        reports[path.parent.name] = report
    proposals = sorted(
        (r["proposal"] for r in reports.values()), key=lambda p: p["source_index"]
    )
    held = split_cases(proposals, expected, validation_per_group, seed)
    rows, samples, tasks, seen = [], [], [], set()
    prompts = {}
    with TemporaryDirectory(dir=root, prefix=".sparse5-") as temp:
        dest = Path(temp)
        for proposal in proposals:
            case = proposal["proposal_id"]
            source, videos = root / "episodes" / case, root / "videos" / case
            report = reports[case]
            facts = episode(source)
            check_manifest(videos, facts)
            layout, seeds, n, pre_sha, archive_sha = facts
            if (
                pre_sha in seen
                or report.get("source_npz_sha256", archive_sha) != archive_sha
            ):
                raise ValueError(f"Duplicate or changed source {case}")
            seen.add(pre_sha)
            manifest = json.loads((videos / "manifest.json").read_text())
            asset = proposal["asset"]
            prompt = (
                f"pick up the {NOUN[asset]} with your right hand and hold it steady"
            )
            if prompt not in prompts:
                prompts[prompt] = len(tasks)
                tasks.append({"task_index": len(tasks), "task": prompt})
            first = len(rows)
            fields, table, arrays = _labels(source, report, first, prompts[prompt])
            if case not in held:
                samples.append(({**fields, "case": case}, arrays))
            for appearance in seeds:
                i = len(rows)
                key = {
                    "episode_index": i,
                    "episode_chunk": i // 1000,
                    "video_key": VIDEO_KEY,
                }
                pq_path, video = DATA_PATH.format(**key), VIDEO_PATH.format(**key)
                original = f"{appearance}/ego.mp4"
                path = dest / pq_path
                path.parent.mkdir(exist_ok=True, parents=True)
                indexed = table.set_column(
                    0, "episode_index", pa.array(np.full(n, i, dtype=np.int64))
                )
                pq.write_table(indexed, path, compression="zstd")
                link = dest / video
                link.parent.mkdir(exist_ok=True, parents=True)
                link.symlink_to(os.path.relpath(videos / original, link.parent))
                rows.append(
                    dict(
                        **fields,
                        episode_index=i,
                        source_episode_index=proposal["source_index"],
                        case=case,
                        group=proposal["group"],
                        asset=asset,
                        layout=layout,
                        teacher_candidate=report["logs"][-1]["name"],
                        skill="pick_and_hold",
                        hand="right",
                        split="validation" if case in held else "train",
                        seed=appearance,
                        tasks=[prompt],
                        task_index=prompts[prompt],
                        parquet=pq_path,
                        video=video,
                        parquet_sha256=sha(path),
                        source_npz_sha256=archive_sha,
                        states_sha256=pre_sha,
                        video_sha256=manifest["videos"][original]["sha256"],
                    )
                )
        info = _metadata(dest, rows, tasks, samples, seed)
        dest.rename(published)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=480)
    parser.add_argument("--validation-per-group", type=int, default=3)
    parser.add_argument("--seed", type=int, default=297, help="Holdout seed only")
    args = parser.parse_args()
    print(json.dumps(export(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
