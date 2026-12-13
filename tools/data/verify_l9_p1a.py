#!/usr/bin/env python3
"""Audit exported P1-A family links, synchronization and the grasp supervision signal."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from partymimic.evokeypoint.l9.tabletop import TABLETOP_MODE
from partymimic.evokeypoint.openlambda_adapter import (
    encode_chunk_numpy,
    load_sparse5_parquet,
)


def episodes(root):
    rows = (root / "meta/episodes.jsonl").read_text().splitlines()
    return [json.loads(row) for row in rows]


def encoded(data, start):
    frames = slice(start, start + 50)
    return encode_chunk_numpy(
        data["cmd_ref_kp"][frames],
        data["cmd_hand"][frames],
        data["meas_pelvis"][start],
    )


def _separation(deltas, parent):
    a, b = deltas
    norms = np.linalg.norm(deltas, axis=1)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError(f"Missing object motion for {parent}")
    cosine = np.dot(a, b) / np.prod(norms)
    if cosine > -0.5 + 1e-9:
        raise ValueError(f"Insufficient angular separation for {parent}")
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), float(
        np.linalg.norm(a - b)
    )


def _verify_commands(cmd, base, info, wrist):
    """The old format is a full replay. A warm-start episode owns its first window."""
    release = info["apple_release_frame"]
    if info.get("mode") != TABLETOP_MODE:
        other = [body for body in range(6) if body != wrist]
        np.testing.assert_array_equal(cmd[:11], base[:11])
        np.testing.assert_array_equal(cmd[:, other], base[:, other])
        np.testing.assert_array_equal(cmd[release:], base[release:])
        return
    np.testing.assert_array_equal(cmd[0], base[0])
    np.testing.assert_array_equal(cmd[:, [0, 4, 5]], base[:, [0, 4, 5]])
    end = min(release + 46, len(cmd) - 1)
    np.testing.assert_array_equal(cmd[end:], base[end:])
    events = [info["apple_grasp_frame"], release]
    shifts = np.asarray(info["target_shifts_cmd_m"])
    if shifts.shape != (2, 3) or not np.isfinite(shifts).all():
        raise ValueError("Malformed grasp and release targets")
    distances = [
        np.linalg.norm(info[key])
        for key in ("apple_delta_table_xy_m", "basket_delta_table_xy_m")
    ]
    np.testing.assert_allclose(np.linalg.norm(shifts, axis=1), distances, atol=1e-7)
    actual = cmd[events, wrist, :3] - base[events, wrist, :3]
    if np.max(np.linalg.norm(actual - shifts, axis=1)) > 0.010001:
        raise ValueError("Exported wrist misses a tabletop target")


def verify(parents, variants):
    full, children = episodes(parents), episodes(variants)
    groups = defaultdict(list)
    for child in children:
        groups[child["p1a"]["parent_episode_index"]].append(child)
    if not groups or any(len(group) != 2 for group in groups.values()):
        raise ValueError("Every selected parent must have two variants")
    families = []
    for i, pair in sorted(groups.items()):
        parent = full[i]
        parent_path = parents / parent["parquet"]
        start = pair[0]["p1a"]["parent_frame"]
        grasp = pair[0]["p1a"]["apple_grasp_frame"]
        base = load_sparse5_parquet(parent_path)
        first_block = encoded(base, start)
        parent_table = pq.read_table(parent_path).slice(start)
        deltas, commands, measured, block_shift = [], [], [], []
        baskets, drops = [], []
        for child in pair:
            info = child["p1a"]
            path = variants / child["parquet"]
            data = load_sparse5_parquet(path)
            table = pq.read_table(path)
            if (
                info["parent_case"] != parent["case"]
                or info["parent_frame"] != start
                or info["apple_grasp_frame"] != grasp
                or len(table) != len(parent_table)
                or len(table) != child["length"]
                or child["tasks"] != parent["tasks"]
            ):
                raise ValueError(f"Parent identity or cut mismatch for {child['case']}")
            if not child["vla_50_15_passed"] or not child["vla_50_20_passed"]:
                raise ValueError(f"Uncertified child {child['case']}")
            np.testing.assert_array_equal(
                table["frame_index"].to_numpy(), np.arange(len(table))
            )
            np.testing.assert_array_equal(
                table["timestamp"].to_numpy(),
                (np.arange(len(table)) / 50).astype(np.float32),
            )
            np.testing.assert_array_equal(
                table["episode_index"].to_numpy(), child["episode_index"]
            )
            np.testing.assert_array_equal(data["stage_id"], base["stage_id"][start:])
            np.testing.assert_array_equal(np.unique(data["stage_id"]), [4, 5])
            np.testing.assert_array_equal(data["proprio"][0], base["proprio"][start])
            for name in table.column_names:
                if name.startswith("obs."):
                    np.testing.assert_array_equal(
                        table[name][0].as_py(), parent_table[name][0].as_py()
                    )
            np.testing.assert_array_equal(data["cmd_hand"], base["cmd_hand"][start:])
            cmd = data["cmd_ref_kp"]
            side = ("left", "right").index(info["apple_hand"])
            wrist = 2 + side
            _verify_commands(cmd, base["cmd_ref_kp"][start:], info, wrist)
            if info.get("mode") == TABLETOP_MODE:
                baskets.append(np.asarray(info["basket_delta_table_xy_m"]))
                drops.append(cmd[info["apple_release_frame"], wrist, :3])
            deltas.append(np.asarray(info["apple_delta_table_xy_m"]))
            commands.append(cmd[grasp, wrist, :3])
            actual = np.asarray(table["obs.meas_kp_pose_w"][grasp - 1].as_py()).reshape(
                6, 7
            )
            measured.append(actual[wrist, :3])
            xyz = slice(15 + 9 * side, 18 + 9 * side)
            signal = np.linalg.norm((encoded(data, 0) - first_block)[:, xyz], axis=1)
            if signal.max() < 0.001:
                raise ValueError(
                    f"Indistinguishable first-block wrist targets for {child['case']}"
                )
            block_shift.append(float(signal.max()))
        angle, separation = _separation(deltas, parent["case"])
        drop_metrics = {}
        if baskets:
            if len(baskets) != 2:
                raise ValueError("Mixed legacy and tabletop siblings")
            b_angle, b_separation = _separation(baskets, parent["case"])
            drop_metrics = {
                "basket_direction_gap_deg": b_angle,
                "basket_separation_m": b_separation,
                "release_wrist_separation_m": float(
                    np.linalg.norm(drops[1] - drops[0])
                ),
            }
        families.append(
            {
                "parent_case": parent["case"],
                "parent_episode_index": i,
                "parent_frame": start,
                "variant_episode_indices": [c["episode_index"] for c in pair],
                "direction_gap_deg": angle,
                "apple_separation_m": separation,
                **drop_metrics,
                "first_chunk_wrist_shifts_m": block_shift,
                "commanded_wrist_separation_m": float(
                    np.linalg.norm(commands[1] - commands[0])
                ),
                "measured_wrist_separation_m": float(
                    np.linalg.norm(measured[1] - measured[0])
                ),
            }
        )
    return {
        "parents": len(groups),
        "variants": len(children),
        "matched_cut_states": len(children),
        "omitted_prefix_frames": sum(c["p1a"]["parent_frame"] for c in children),
        "operation_frames": sum(c["length"] for c in children),
        "families": families,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", required=True, type=Path)
    parser.add_argument("--variants", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.parents, args.variants)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "families"}))
