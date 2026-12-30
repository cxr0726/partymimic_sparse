"""Compare Sparse5 training transforms offline, without altering any bundle.

Run from PartyMimic after the 480-source export:
    PYTHONPATH=src .venv/bin/python -m tools.data.audit_pick_hold_normalization \
        --output results/pick_hold_480/normalization_audit.json

Temporary column files use about 4.5 GB next to the report. The fit reads only
training rows. Validation is evaluated afterwards, once per physical source.
Use --include-entry with a second output path to start at walk_ticks. This
counterfactual also verifies the published +20 mask and training transform.
Use --from-reset to include every start from tick 0, including program walking.
The stop stays at ready + 50 with at least five unpadded targets per start.
After publishing, pass --pick-source results/pick_and_hold_480_source to
refit from the preserved original Parquet and Pick-only training transform.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pyarrow.parquet as pq

from partymimic.evokeypoint.openlambda_adapter import (
    ACTION_DIM,
    ACTION_SPACE_NAME,
    CHUNK_FRAMES,
    COORDINATE_CONTRACT,
    NORMALIZATION_CONTRACT,
    PROPRIO_DIM,
    _list_col,
    compose_humano46_proprio,
    encode_chunk_numpy,
)

T2 = "huscale_t2_sparse5"
P0 = "humano_l9_ep2_sparse5_v2_p0_100"
P1A = "humano_l9_ep2_sparse5_v2_p1a_100"
PICK = "pick_and_hold_sparse5"
ENTRY = "extra_pick_starts"
HOLDOUT = {T2: [41, 95], P0: [71], P1A: [98, 99]}
WIDTH = {"proprio": PROPRIO_DIM, "action": ACTION_DIM}
LEFT = list(range(22, 29))
TILT = [40, 41, 49, 50]  # Left and right ankle R[2,0:2], not angles in radians.
WRIST = [24, 25, 26]
ANKLES = [*range(36, 42), *range(45, 51)]
GROUPS = {
    "proprio": {
        "proprio": range(PROPRIO_DIM),
        "left_fingers": LEFT,
        "other_proprio": [i for i in range(PROPRIO_DIM) if i not in LEFT],
    },
    "action": {
        "action": range(ACTION_DIM),
        "ankle_R2": TILT,
        "ankle_rot6d": ANKLES,
        "other_action": [i for i in range(ACTION_DIM) if i not in ANKLES],
        "right_wrist_xyz": WRIST,
    },
}
PARAMS = ("q01", "q99", "scale", "location")


def read(path):
    return json.loads(path.read_text())


def metadata(bundle, name, split="train"):
    meta = read(bundle / split / f"{name}.json")
    ids = read(bundle / "manifest.json")["datasets"][name][split]
    if (
        meta["dataset_name"] != name
        or meta["fps"] != 50
        or meta["action_space"] != ACTION_SPACE_NAME
        or meta["coordinate_contract"] != COORDINATE_CONTRACT
        or meta["normalization_contract"] != NORMALIZATION_CONTRACT
        or [row["episode_index"] for row in meta["datalist"]] != ids
    ):
        raise ValueError(
            f"Unexpected split or Sparse5 contract in {bundle}/{split}/{name}"
        )
    return meta


def pick_sources(splits):
    """Check the 480 physical identities before choosing one representative each."""
    sources = defaultdict(list)
    ids = []
    for split, rows in splits.items():
        for row in rows:
            if row["split"] != split:
                raise ValueError("Pick split mismatch")
            sources[row["source_episode_index"]].append(row)
            ids.append(row["episode_index"])
    if sorted(ids) != list(range(1440)) or len(sources) != 480:
        raise ValueError(
            "Expected 480 Pick sources and 1,440 unique appearance episodes"
        )
    reps = {"train": [], "validation": []}
    for triple in sources.values():
        first = triple[0]
        if len(triple) != 3 or len({row["seed"] for row in triple}) != 3:
            raise ValueError("Expected three Pick appearances per source")
        for key in (
            "split",
            "asset",
            "group",
            "case",
            "source_npz_sha256",
            "states_sha256",
            "training_start",
            "training_length",
            "valid_sample_indices",
        ):
            if any(row[key] != first[key] for row in triple):
                raise ValueError(f"Pick appearances differ in {key}")
        start, stop = first["training_start"], first["training_length"]
        if not (
            start == first["walk_ticks"] + 20
            and start < first["reach"] < first["close"] < first["ready"]
            and stop == first["ready"] + 50 <= first["length"]
            and first["valid_sample_indices"] == list(range(start, stop - 4))
            and first["repair_spans"] == [[start, stop]]
            and first["terminal"] is True
        ):
            raise ValueError(f"Unexpected Pick teacher window for {first['case']}")
        reps[first["split"]].append(first)
    for key in ("case", "source_npz_sha256", "states_sha256"):
        if len({triple[0][key] for triple in sources.values()}) != 480:
            raise ValueError(f"Repeated Pick physical source by {key}")
    for split, count in (("train", 57), ("validation", 3)):
        expected = {
            (asset, group): count
            for asset in ("apple", "bottle", "can", "milk")
            for group in ("near", "far")
        }
        if Counter((r["asset"], r["group"]) for r in reps[split]) != expected:
            raise ValueError(f"Unbalanced Pick {split} sources")
    return reps


def load_sources(root, pick_source=None):
    pick = root / "pick_and_hold_480" if pick_source is None else pick_source.resolve()
    bundle = pick / "sparse5/bundle"
    train, val = (metadata(bundle, PICK, s) for s in ("train", "validation"))
    selections = pick_sources(
        {"train": train["datalist"], "validation": val["datalist"]}
    )
    stats = read(bundle / "stats" / f"{PICK}.json")
    if stats["training_episodes"] != {
        PICK: [r["episode_index"] for r in train["datalist"]]
    }:
        raise ValueError("Pick stats were fitted on a different split")
    references = {"pick_only": stats}
    training, episodes = {}, {}
    for folder, names, label in (
        ("t2_v1/t2_120_bundle", (T2,), "t2"),
        ("l9_v2_new/l9_v2_p1a_stage3_bundle", (P0, P1A), "l9"),
    ):
        path = root / folder
        datasets = read(path / "manifest.json")["datasets"]
        expected = {
            name: [
                i for i in range(120 if name == T2 else 100) if i not in HOLDOUT[name]
            ]
            for name in names
        }
        for name in names:
            meta = metadata(path, name)
            rows = meta["datalist"]
            original = read(path / "stats" / f"{name}.json")
            if (
                datasets[name]["train"] != expected[name]
                or datasets[name]["validation"] != HOLDOUT[name]
                or original["training_episodes"] != expected
                or any(
                    r["valid_sample_indices"] != list(range(r["length"])) for r in rows
                )
                or (
                    name == P1A
                    and any(
                        r["p1a"]["parent_episode_index"] not in expected[P0]
                        for r in rows
                    )
                )
            ):
                raise ValueError(f"Unexpected legacy training split for {name}")
            training[name] = (path.parent, meta, rows)
            references[label] = original
        episodes.update(expected)
    references["legacy"] = read(
        root / "t2_v1/t2_120_l9norm_bundle/stats" / f"{T2}.json"
    )
    if references["legacy"]["training_episodes"] != episodes:
        raise ValueError("Unexpected L9+T2 baseline split")
    training[PICK] = (pick, train, selections["train"])
    return training, (pick, val, selections["validation"]), references


def entry_starts(row, *, from_reset=False):
    """Additional disjoint starts before the original local policy window."""
    return list(range(0 if from_reset else row["walk_ticks"], row["training_start"]))


def episode(root, meta, row, starts=None):
    """Match OpenLambda's per-start xy/yaw anchoring and unpadded target rows."""
    index = row["episode_index"]
    path = (
        root
        / meta["root_path"]
        / meta["data_path"].format(
            episode_index=index, episode_chunk=index // meta["chunks_size"]
        )
    )
    columns = {
        "obs.proprio": 34,
        "obs.hand_q": 14,
        "obs.meas_pelvis_pose_w": 7,
        "cmd.ref_kp_pose_w": 42,
        "cmd.hand_action": 2,
    }
    pick = meta["dataset_name"] == PICK
    names = ["episode_index", *columns]
    if pick:
        names.append("meta.valid_mask")
    table = pq.ParquetFile(path).read(columns=names, use_threads=False)
    if len(table) != row["length"] or not np.all(
        table["episode_index"].to_numpy() == index
    ):
        raise ValueError(f"Incorrect episode or length in {path}")
    raw, fingers, pelvis, cmd, hand = (
        _list_col(table[k], w, k) for k, w in columns.items()
    )
    published = row["valid_sample_indices"]
    stop = row.get("training_length", len(table))
    if pick:
        active = np.zeros(len(table), dtype=bool)
        active[published] = True
        target_ticks = np.arange(len(table))[:, None] + np.arange(CHUNK_FRAMES)
        mask = _list_col(table["meta.valid_mask"], CHUNK_FRAMES, "meta.valid_mask")
        if not np.array_equal(mask, active[:, None] & (target_ticks < stop)):
            raise ValueError(f"Published Pick mask mismatch in {path}")
    if starts is None:
        starts = published
    sizes = [min(CHUNK_FRAMES, stop - t) for t in starts]
    action = np.empty((sum(sizes), ACTION_DIM), dtype=np.float32)
    cmd = cmd.reshape(-1, 6, 7)
    pos = 0
    for t, n in zip(starts, sizes, strict=True):
        action[pos : pos + n] = encode_chunk_numpy(
            cmd[t : t + n], hand[t : t + n], pelvis[t]
        )
        pos += n
    return {"proprio": compose_humano46_proprio(raw, fingers)[starts], "action": action}


def spool(training, scratch, include_entry, *, from_reset=False):
    """Use column files so quantile computation never copies a full action matrix."""
    # Append only the added windows, keeping the published rows contiguous for
    # exact verification, without ever counting the same prediction start twice.
    if include_entry or from_reset:
        training = {**training, ENTRY: training[PICK]}
    counts = {}
    with ExitStack() as stack:
        files = {
            k: [stack.enter_context((scratch / f"{k}{i}").open("xb")) for i in range(w)]
            for k, w in WIDTH.items()
        }
        for name, (root, meta, rows) in training.items():
            count = counts[name] = {"episodes": len(rows), "proprio": 0, "action": 0}
            for row in rows:
                starts = (
                    entry_starts(row, from_reset=from_reset) if name == ENTRY else None
                )
                for key, values in episode(root, meta, row, starts).items():
                    count[key] += len(values)
                    for f, col in zip(files[key], values.T.copy(), strict=True):
                        f.write(col)
            print(name, count, flush=True)
    return counts


def parameters(values):
    # Same float64 interpolation and epsilon as l9.vla_export._quantile_stats.
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite training rows")
    low, high = np.quantile(
        values.astype(np.float64), [0.01, 0.99], overwrite_input=True
    )
    scale = (high - low + 1e-6) / 2
    return low, high, scale, low + scale


def fit(counts, scratch, references):
    order = [T2, P0, P1A, PICK]
    if ENTRY in counts:
        order.append(ENTRY)
        references = references.copy()
        references["published_pick_plus20"] = references.pop("pick_only")
    if list(counts) != order:
        raise ValueError(
            "Training columns must contain T2, L9 P0, L9 P1A, Pick in order"
        )
    fitted = {name: {} for name in (*references, "pick_only", "pooled")}
    bounds, checks = {}, {name: {} for name in references}
    for key, width in WIDTH.items():
        boundaries = np.cumsum([c[key] for c in counts.values()])
        t2, _, legacy, published = boundaries[:4]
        total = boundaries[-1]
        spans = {
            "t2": slice(t2),
            "l9": slice(t2, legacy),
            "legacy": slice(legacy),
            "pick_only": slice(legacy, total),
            "pooled": slice(total),
        }
        if ENTRY in counts:
            spans["published_pick_plus20"] = slice(legacy, published)
        limits = []
        for result in fitted.values():
            result[key] = {k: [] for k in PARAMS}
        for i in range(width):
            values = np.fromfile(scratch / f"{key}{i}", dtype=np.float32)
            if len(values) != total:
                raise ValueError(f"Incomplete column {key}[{i}]")
            pick = values[spans["pick_only"]]
            limits.append([float(pick.min()), float(pick.max())])
            for name, span in spans.items():
                for k, v in zip(PARAMS, parameters(values[span]), strict=True):
                    fitted[name][key][k].append(float(v))
        bounds[key] = np.asarray(limits).T
        for name, ref in references.items():
            got, expected = (
                np.asarray([stats[key][k] for k in PARAMS])
                for stats in (fitted[name], ref)
            )
            if got.shape != expected.shape or not np.allclose(
                got, expected, rtol=1e-6, atol=1e-10
            ):
                raise ValueError(f"Cannot reproduce archived {name} {key} transform")
            checks[name][key] = float(np.max(np.abs(got - expected)))
        print(key, "reproduced published transforms", flush=True)
    return fitted, bounds, checks


def variants(fitted):
    methods = {k: fitted[k] for k in ("pick_only", "legacy", "pooled")}
    pick, pooled = methods["pick_only"], methods["pooled"]
    methods["pooled_state"] = {"proprio": pooled["proprio"], "action": pick["action"]}
    left = methods["pooled_left_state"] = deepcopy(pick)
    for k in PARAMS:
        for i in LEFT:
            left["proprio"][k][i] = pooled["proprio"][k][i]
    return methods


def abs_normalized(values, stats):
    return np.abs((values - np.float32(stats["q01"])) / np.float32(stats["scale"]) - 1)


def update_group(item, matrix, indices, row, starts, boundaries, by_dim):
    """Find the source control tick even when one target occurs in many windows."""
    maximum = matrix.max(axis=1)
    peak = float(maximum.max())
    item["rows"] += len(matrix)
    for threshold in (3, 5, 10):
        item[f"rows_gt{threshold}"] += int(np.count_nonzero(maximum > threshold))
        item[f"sources_gt{threshold}"] += int(peak > threshold)
        item[f"dims_gt{threshold}"] = [i for i in indices if by_dim[i] > threshold]
    if peak > item["peak_abs"]:
        r = int(maximum.argmax())
        dim = indices[matrix[r].argmax()]
        window = int(np.searchsorted(boundaries, r, side="right")) - 1
        start = starts[window]
        offset = r - int(boundaries[window])
        item.update(
            peak_abs=peak,
            peak_dim=dim,
            worst_case=row["case"],
            window_start=start,
            offset=offset,
            source_tick=start + offset,
            walk_ticks=row["walk_ticks"],
            tick_after_walk=start + offset - row["walk_ticks"],
        )


def diagnostics(methods, bounds, validation, include_entry, *, from_reset=False):
    """A fixed normalized increment is a sensitivity probe, not model accuracy."""
    report = {}
    for name, stats in methods.items():
        scale = np.asarray(stats["action"]["scale"])
        pick = methods["pick_only"]["action"]
        report[name] = {
            "pick_train_max_abs_by_dim": {
                k: abs_normalized(v.astype(np.float32), stats[k]).max(axis=0).tolist()
                for k, v in bounds.items()
            },
            "right_wrist_xyz_mm_per_0.01_normalized": (10 * scale[WRIST]).tolist(),
            "ankle_R2_per_0.01_normalized": (0.01 * scale[TILT]).tolist(),
            "hand_commands_per_0.01_normalized": (0.01 * scale[51:53]).tolist(),
            "pick_action_q99_minus_q01_normalized": (
                (np.asarray(pick["q99"]) - pick["q01"]) / scale
            ).tolist(),
            "left_fingers_abs_delta_for_0.03_deg": (
                np.deg2rad(0.03) / np.asarray(stats["proprio"]["scale"])[LEFT]
            ).tolist(),
            "pick_validation_max_abs_by_dim": {
                key: [0.0] * w for key, w in WIDTH.items()
            },
            "pick_validation": {},
        }
    root, meta, rows = validation
    for row in rows:
        starts = row["valid_sample_indices"]
        if include_entry or from_reset:
            starts = entry_starts(row, from_reset=from_reset) + starts
        data = episode(root, meta, row, starts)
        sizes = np.minimum(CHUNK_FRAMES, row["training_length"] - np.asarray(starts))
        boundaries = {
            "proprio": np.arange(len(starts) + 1),
            "action": np.r_[0, sizes.cumsum()],
        }
        for name, stats in methods.items():
            peaks = report[name]["pick_validation_max_abs_by_dim"]
            for key, groups in GROUPS.items():
                values = abs_normalized(data[key], stats[key])
                if len(values) != boundaries[key][-1]:
                    raise ValueError(f"Incorrect {key} clock for {row['case']}")
                peaks[key] = np.maximum(peaks[key], values.max(axis=0)).tolist()
                for group, indices in groups.items():
                    item = report[name]["pick_validation"].setdefault(
                        group, defaultdict(int, peak_abs=-1)
                    )
                    matrix = values if group == key else values[:, indices]
                    update_group(
                        item, matrix, indices, row, starts, boundaries[key], peaks[key]
                    )
    return report


def audit(root, output, *, include_entry=False, from_reset=False, pick_source=None):
    if include_entry and from_reset:
        raise ValueError("Choose either --include-entry or --from-reset")
    root, output = root.resolve(), output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if (
        output.suffix != ".json"
        or output.resolve().is_relative_to(root)
        or (
            pick_source is not None
            and output.resolve().is_relative_to(pick_source.resolve())
        )
    ):
        raise ValueError("Use a separate .json report outside the input datasets")
    training, validation, refs = load_sources(root, pick_source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".norm-", dir=output.parent) as temp:
        counts = spool(training, Path(temp), include_entry, from_reset=from_reset)
        for key in WIDTH:
            if counts[PICK][key] != refs["pick_only"][f"valid_{key}_rows"]:
                raise ValueError(f"Pick {key} count differs from release")
        fitted, bounds, checks = fit(counts, Path(temp), refs)
        methods = variants(fitted)
        extra = counts.pop(ENTRY, {})
        for key in WIDTH:
            counts[PICK][key] += extra.get(key, 0)
        result = {
            "training_counts": counts,
            "include_entry": include_entry,
            "pick_start_offset_from_walk_ticks": 0 if include_entry else 20,
            "additional_pick_training_rows": {k: extra.get(k, 0) for k in WIDTH},
            "pick_validation_sources": len(validation[2]),
            "fit_rule": "q01/q99 from pooled raw training rows, one appearance per physical source, unpadded targets from each valid start",
            "published_max_abs_difference": checks,
            "indices_zero_based": {
                "proprio_left_fingers": LEFT,
                "action_ankle_R2": TILT,
                "action_ankle_rot6d": ANKLES,
                "action_right_wrist_xyz": WRIST,
            },
            "transforms": methods,
            "diagnostics": diagnostics(
                methods, bounds, validation, include_entry, from_reset=from_reset
            ),
        }
        if from_reset:
            result.update(
                from_reset=True,
                pick_start_tick=0,
                pick_start_offset_from_walk_ticks=None,
                pick_train_bounds_by_dim={
                    key: {"min": low.tolist(), "max": high.tolist()}
                    for key, (low, high) in bounds.items()
                },
            )
        path = Path(temp) / "report.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        output.hardlink_to(path)  # Atomic publish without replacing an existing file.
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data_vla"))
    parser.add_argument(
        "--pick-source",
        type=Path,
        help="Original collection root containing sparse5/bundle",
    )
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--include-entry",
        action="store_true",
        help="Refit and probe with the first 20 post-walk starts restored in memory",
    )
    mode.add_argument(
        "--from-reset",
        action="store_true",
        help="Refit and probe from tick 0, including the walk and entry transition",
    )
    args = parser.parse_args()
    if args.from_reset and args.pick_source is None:
        args.pick_source = Path("results/pick_and_hold_480_source")
    audit(
        args.data_root,
        args.output,
        include_entry=args.include_entry,
        from_reset=args.from_reset,
        pick_source=args.pick_source,
    )


if __name__ == "__main__":
    main()
