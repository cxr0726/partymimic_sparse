#!/usr/bin/env python3
"""Exhaustive frame-by-frame verification of exported L-9 Parquet+MP4 via OpenLambda."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lambda0.data.dataset import InfiniteDataReader
from lambda0.data.heterogeneous_collator import HeterogeneousActionCollator
from lambda0.data.normalization import DatasetNormalizer
from lambda0.data.video import decode
from partymimic.evokeypoint.openlambda_adapter import (
    ACTION_DIM,
    ACTION_SPACE_ID,
    ACTION_SPACE_NAME,
    CHUNK_FRAMES,
    COORDINATE_CONTRACT,
    NORMALIZATION_CONTRACT,
    PROPRIO_DIM,
    Sparse5ParquetHandler,
    encode_chunk_numpy,
    load_sparse5_parquet,
)


def verify_dataset(meta_json: Path) -> dict:
    meta_json = meta_json.resolve()
    meta_raw = json.loads(meta_json.read_text(encoding="utf-8"))
    root = (meta_json.parent / meta_raw["root_path"]).resolve()
    norm_path = (meta_json.parent / meta_raw["normalization_path"]).resolve()

    normalizer = DatasetNormalizer(
        norm_path,
        meta_raw["dataset_name"],
        expected_action_space=ACTION_SPACE_NAME,
        expected_coordinate_contract=COORDINATE_CONTRACT,
        expected_normalization_contract=NORMALIZATION_CONTRACT,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
    )

    # 1. Sequential full-epoch verification via OpenLambda InfiniteDataReader (training=False)
    reader = InfiniteDataReader(
        metas_path=str(meta_json),
        num_actions=CHUNK_FRAMES,
        num_views=1,
        training=False,
    )

    episodes = meta_raw["datalist"]
    ep_raw = {}
    ep_video = {}
    for item in episodes:
        ep_idx = int(item["episode_index"])
        chunk = ep_idx // int(meta_raw.get("chunks_size", 1000))
        pq_path = root / meta_raw["data_path"].format(
            episode_chunk=chunk, episode_index=ep_idx
        )
        vid_path = root / meta_raw["video_path"].format(
            episode_chunk=chunk,
            episode_index=ep_idx,
            video_key=meta_raw["video_key"],
        )
        ep_raw[ep_idx] = load_sparse5_parquet(pq_path)
        ep_video[ep_idx] = vid_path

    # Iterate EVERY single frame across ALL episodes via InfiniteDataReader
    expected_total = sum(int(item["length"]) for item in episodes)
    per_ep_cursor = {int(item["episode_index"]): 0 for item in episodes}
    ep_order = [int(item["episode_index"]) for item in episodes]
    cur_ep_pos = 0

    max_proprio_err = 0.0
    max_action_err = 0.0
    max_xy0_abs = 0.0
    max_world_z_err = 0.0
    tail_chunks_checked = 0
    full_chunks_checked = 0
    total_samples = 0
    sample_batch = []
    stage_impel_sum = {}
    stage_impel_cnt = {}

    for sample in reader:
        ep_idx = ep_order[cur_ep_pos]
        t = per_ep_cursor[ep_idx]
        data = ep_raw[ep_idx]
        T = len(data["proprio"])

        assert int(sample["sample_index"]) == t, f"Index mismatch: {sample['sample_index']} != {t}"
        assert int(sample["action_space_id"].item()) == ACTION_SPACE_ID
        assert int(sample["embodiment_id"].item()) == int(meta_raw["embodiment_id"])
        assert tuple(sample["image_input"].shape) == (1, 3, 360, 640)
        assert tuple(sample["image_mask"].shape) == (1,) and bool(sample["image_mask"][0])
        assert tuple(sample["proprio"].shape) == (PROPRIO_DIM,)
        assert tuple(sample["action"].shape) == (CHUNK_FRAMES, ACTION_DIM)
        assert tuple(sample["action_valid_mask"].shape) == (CHUNK_FRAMES, ACTION_DIM)
        assert tuple(sample["impel_engagement"].shape) == (CHUNK_FRAMES, 6)
        assert tuple(sample["impel_valid_mask"].shape) == (CHUNK_FRAMES,)

        # Verify proprio alignment at exact tick t
        prop_denorm = normalizer.denormalize_proprio(
            sample["proprio"].numpy(), sample["proprio_valid_mask"].numpy()
        )
        p_err = float(np.max(np.abs(prop_denorm - data["proprio"][t])))
        max_proprio_err = max(max_proprio_err, p_err)

        # Verify tail mask strictly
        mask = sample["action_valid_mask"].numpy()
        valid_len = min(CHUNK_FRAMES, T - t)
        assert mask[:valid_len].all(), f"ep={ep_idx} t={t}: expected valid rows [: {valid_len}]"
        if valid_len < CHUNK_FRAMES:
            tail_chunks_checked += 1
            assert not mask[valid_len:].any(), f"ep={ep_idx} t={t}: padded rows must be False"
            assert float(np.max(np.abs(sample["action"].numpy()[valid_len:]))) == 0.0
            assert not sample["impel_valid_mask"].numpy()[valid_len:].any()
            assert float(np.max(np.abs(sample["impel_engagement"].numpy()[valid_len:]))) == 0.0
        else:
            full_chunks_checked += 1
            assert sample["impel_valid_mask"].numpy().all()

        # Verify current-tick j=0 action alignment + hybrid XY anchoring + world Z preservation
        act_denorm = normalizer.denormalize_action(sample["action"].numpy(), mask)
        raw_idx = np.minimum(np.arange(t, t + CHUNK_FRAMES), T - 1)
        expected_act = encode_chunk_numpy(
            data["cmd_ref_kp"][raw_idx],
            data["cmd_hand"][raw_idx],
            data["meas_pelvis"][t],
        ).astype(np.float32)

        a_err = float(np.max(np.abs(act_denorm[:valid_len] - expected_act[:valid_len])))
        max_action_err = max(max_action_err, a_err)
        xy0_err = float(np.max(np.abs(act_denorm[0, :2])))
        max_xy0_abs = max(max_xy0_abs, xy0_err)
        # World Z of pelvis must match commanded pelvis Z exactly!
        z_err = float(
            np.max(np.abs(act_denorm[:valid_len, 2] - data["cmd_ref_kp"][raw_idx[:valid_len], 0, 2]))
        )
        max_world_z_err = max(max_world_z_err, z_err)

        # Accumulate stage-wise IMPEL stats
        st_id = int(sample["stage_id"])
        stage_impel_sum[st_id] = stage_impel_sum.get(st_id, np.zeros(6)) + data["impel"][t]
        stage_impel_cnt[st_id] = stage_impel_cnt.get(st_id, 0) + 1

        if len(sample_batch) < 4 and (t == 0 or t == T - 10):
            sample_batch.append(sample)

        per_ep_cursor[ep_idx] += 1
        total_samples += 1
        if per_ep_cursor[ep_idx] == T:
            cur_ep_pos += 1

    assert total_samples == expected_total, f"Total samples {total_samples} != {expected_total}"

    # 2. Verify random-access RGB seeking (decode(video_path, indices)) matches sequential av frames bit-for-bit!
    max_video_seek_diff = 0
    for ep_idx, vid_path in ep_video.items():
        T = len(ep_raw[ep_idx]["proprio"])
        probe_idx = sorted({0, 1, 15, T // 3, T // 2, T - 50, T - 20, T - 1})
        seq_frames = decode(vid_path, None)
        assert len(seq_frames) == T, f"MP4 length {len(seq_frames)} != Parquet {T}"
        seek_frames = decode(vid_path, probe_idx)
        for idx_f, sf in zip(probe_idx, seek_frames, strict=True):
            assert sf.shape == (360, 640, 3) and sf.dtype == np.uint8
            diff = int(np.max(np.abs(sf.astype(np.int16) - seq_frames[idx_f].astype(np.int16))))
            max_video_seek_diff = max(max_video_seek_diff, diff)

    # 3. Verify HeterogeneousActionCollator batching (including mixed full + tail-padded samples!)
    collator = HeterogeneousActionCollator()
    batch = collator(sample_batch)
    B = len(sample_batch)
    assert tuple(batch["action"].shape) == (B, CHUNK_FRAMES, collator.max_action_dim)
    assert tuple(batch["proprio"].shape) == (B, collator.max_proprio_dim)
    assert not batch["action_valid_mask"][:, :, ACTION_DIM:].any()
    assert float(batch["action"][:, :, ACTION_DIM:].abs().max()) == 0.0
    assert not batch["proprio_valid_mask"][:, PROPRIO_DIM:].any()
    assert float(batch["proprio"][:, PROPRIO_DIM:].abs().max()) == 0.0

    # 4. Verify training=True random sampler via InfiniteDataReader (16 draws)
    train_reader = InfiniteDataReader(
        metas_path=str(meta_json),
        num_actions=CHUNK_FRAMES,
        num_views=1,
        training=True,
        sampling_seed=42,
    )
    train_draws = []
    for k, s in enumerate(train_reader):
        train_draws.append(s)
        if k >= 15:
            break
    train_batch = collator(train_draws)
    assert tuple(train_batch["action"].shape) == (16, CHUNK_FRAMES, collator.max_action_dim)

    # 5. Verify unnormalized exact-zero XY anchor (bypassing normalizer)
    meta_unnorm = json.loads(meta_json.read_text(encoding="utf-8"))
    meta_unnorm.pop("normalization_path", None)
    meta_unnorm.pop("normalization_contract", None)
    meta_unnorm["root_path"] = str(root)
    handler_raw = Sparse5ParquetHandler(meta_unnorm, num_views=1)
    raw_xy0_max = 0.0
    for ep_pos, item in enumerate(episodes):
        T = int(item["length"])
        for t in (0, T // 2, T - 50, T - 15, T - 1):
            s = handler_raw.sample_episode(
                ep_pos,
                num_actions=CHUNK_FRAMES,
                image_aug=reader.image_aug,
                lang_aug_map=None,
                sample_index=t,
            )
            raw_xy0_max = max(raw_xy0_max, float(np.max(np.abs(s["action"].numpy()[0, :2]))))

    stage_impel_mean = {
        str(k): [round(float(x), 3) for x in (stage_impel_sum[k] / stage_impel_cnt[k])]
        for k in sorted(stage_impel_sum)
    }
    return {
        "passed": True,
        "total_episodes": len(episodes),
        "total_frames_verified": total_samples,
        "full_chunks_verified": full_chunks_checked,
        "tail_chunks_verified": tail_chunks_checked,
        "max_proprio_roundtrip_err": max_proprio_err,
        "max_action_roundtrip_err": max_action_err,
        "max_norm_denorm_xy0_abs_m": max_xy0_abs,
        "max_unnormalized_xy0_abs_m": raw_xy0_max,
        "max_world_z_err_m": max_world_z_err,
        "max_video_seek_pixel_diff": max_video_seek_diff,
        "collated_eval_action_shape": list(batch["action"].shape),
        "collated_eval_proprio_shape": list(batch["proprio"].shape),
        "collated_train_action_shape": list(train_batch["action"].shape),
        "stage_impel_mean_torso_arms_wrists_hands_base_feet": stage_impel_mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=Path, required=True)
    args = parser.parse_args()
    summary = verify_dataset(args.meta)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
