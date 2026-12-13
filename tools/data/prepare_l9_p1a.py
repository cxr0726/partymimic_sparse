#!/usr/bin/env python3
"""Prepare OpenLambda train/validation metadata with one split per L-9 physical family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def split_families(full, parts, seed):
    from lambda0.data.release_data import split_episodes

    lookup = {item["episode_index"]: item["case"] for item in full}
    counts = {}
    for child in parts:
        pair = child["p1a"]
        parent = pair["parent_case"]
        if lookup.get(pair["parent_episode_index"]) != parent:
            raise ValueError(f"Invalid parent mapping for {child['case']}")
        counts[parent] = counts.get(parent, 0) + 1
    if len(counts) < 2 or set(counts.values()) != {2}:
        raise ValueError("Need at least two complete pairs for a grouped holdout")
    # Hold out from the paired subset so the validation set has both clip lengths.
    _, held = split_episodes([item for item in full if item["case"] in counts], seed)
    return {item["case"] for item in held}


def prepare(root, out, seed):
    from lambda0.data.domain_handler.sparse5 import sparse5_valid_action_row_count
    from lambda0.data.prepare import raw_episode
    from lambda0.data.release_data import CONTRACT, quantile_parameters

    sources = []
    for name in ("l9_v2", "l9_v2_p1a"):
        folder = root / name
        meta = json.loads((folder / "meta/prepare_metadata.json").read_text())
        meta["root_path"] = str(folder)
        sources.append(meta)
    full, parts = sources
    if (
        full["dataset_name"] == parts["dataset_name"]
        or full["coordinate_contract"] != parts["coordinate_contract"]
        or full["action_space"] != parts["action_space"]
    ):
        raise ValueError("Expected distinct datasets with matching Sparse5 contracts")
    held = split_families(full["datalist"], parts["datalist"], seed)
    group = "humano_l9_ep2_sparse5_v2_p0_p1a"
    manifest = {
        "contract": CONTRACT,
        "bundle_version": 2,
        "seed": seed,
        "sampling": None,
        "split_unit": "parent_layout",
        "validation_fraction": len(held) / len(full["datalist"]),
        "validation_parents": sorted(held),
        "datasets": {},
    }
    splits = {}
    n_action = n_state = 0
    for meta in sources:
        name = meta["dataset_name"]
        splits[name] = {"train": [], "validation": []}
        for item in meta["datalist"]:
            case = item.get("p1a", {}).get("parent_case", item["case"])
            split = "validation" if case in held else "train"
            item["valid_sample_indices"] = list(range(item["length"]))
            splits[name][split].append(item)
            if split == "train":
                n_action += sparse5_valid_action_row_count(item["length"])
                n_state += item["length"]
        manifest["datasets"][name] = {
            "normalization_group": group,
            **{
                k: [item["episode_index"] for item in items]
                for k, items in splits[name].items()
            },
        }
    # OpenLambda counts only valid future rows, excluding all repeated tail padding.
    state = np.empty((n_state, 46), dtype=np.float32)
    action = np.empty((n_action, 53), dtype=np.float32)
    i = j = 0
    for meta in sources:
        for item in splits[meta["dataset_name"]]["train"]:
            s, a, sm, am = raw_episode(meta, item)
            if not sm.all() or not am.all():
                raise ValueError(
                    "Expected dense Sparse5 observations and non-padded actions"
                )
            state[i : i + len(s)] = s
            action[j : j + len(a)] = a
            i += len(s)
            j += len(a)
    if (i, j) != (n_state, n_action):
        raise ValueError("Sparse5 normalization row count mismatch")
    proprio = quantile_parameters(state, np.broadcast_to(True, state.shape))
    actions = quantile_parameters(action, np.broadcast_to(True, action.shape))
    manifest.update(valid_train_action_rows=n_action, valid_train_proprio_rows=n_state)
    train_ids = {k: v["train"] for k, v in manifest["datasets"].items()}
    for sub in ("stats", "train", "validation"):
        (out / sub).mkdir()
    for meta in sources:
        name = meta["dataset_name"]
        params = {
            "schema_version": 1,
            "dataset_name": name,
            "action_space": meta["action_space"],
            "coordinate_contract": meta["coordinate_contract"],
            "normalization_contract": "quantile_q01_q99_v1",
            "release_contract": CONTRACT,
            "method": "q01_q99",
            "clip": None,
            "normalization_group": group,
            "training_episodes": train_ids,
            "action": actions,
            "proprio": proprio,
        }
        (out / "stats" / f"{name}.json").write_text(json.dumps(params, indent=2) + "\n")
        for split, items in splits[name].items():
            selected = {
                **meta,
                "datalist": items,
                "episode_count": len(items),
                "release_contract": CONTRACT,
                "root_path": Path(meta["root_path"]).name,
                "normalization_path": f"../stats/{name}.json",
                "normalization_contract": params["normalization_contract"],
            }
            (out / split / f"{name}.json").write_text(
                json.dumps(selected, indent=2) + "\n"
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260920)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output bundle already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        dest = Path(scratch) / "bundle"
        dest.mkdir()
        prepare(args.data_root.resolve(), dest, args.seed)
        dest.rename(args.out)
    print(f"Prepared {args.out}")
