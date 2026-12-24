"""Fixed T2 physics panels, disjoint from the two offline validation episodes."""

import json
from pathlib import Path

import numpy as np

from . import EXTENDED_SLOTS
from .demo import TASK
from .layouts import moderate_layout

DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[4] / "manifests/huscale_t2_eval.json"
)
DATASET = "huscale_t2_sparse5"
L9_NORM = "huscale_t2_v1_l9_v2_p0_p1a"
GROUPS = ("train", "val", "unseen")
PANEL_SIZES = {"train": 118, "val": 12, "unseen": 30}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _bundle_layouts(bundle):
    """Cross-check the prepared split, the actual sampler lists and fit-only stats."""
    root = Path(bundle)
    release = _read_json(root / "manifest.json")
    if set(release["datasets"]) != {DATASET}:
        raise ValueError("Expected the T2-only OpenLambda bundle")
    split = release["datasets"][DATASET]
    episodes = {}
    for key in ("train", "validation"):
        meta = _read_json(root / key / f"{DATASET}.json")
        rows = meta["datalist"]
        if (
            meta["dataset_name"] != DATASET
            or [r["episode_index"] for r in rows] != split[key]
        ):
            raise ValueError(f"T2 {key} metadata disagrees with the bundle manifest")
        for row in rows:
            episode = row["episode_index"]
            source = row["source_episode_index"]
            if (
                episode in episodes
                or source < 0
                or source % EXTENDED_SLOTS != episode
                or row["case"] != f"case_{source:04d}"
                or len(row["tasks"]) != 1
                or not row["vla_50_15_passed"]
                or not row["vla_50_20_passed"]
            ):
                raise ValueError(f"Invalid or repeated T2 episode {episode}")
            episodes[episode] = row
    stats = _read_json(root / "stats" / f"{DATASET}.json")
    # Only T2 is sampled. The optional v1 calibration also fits two L9
    # training partitions, excluding layout 71 and both of its P1a derivatives.
    group = split.get("normalization_group", DATASET)
    expected = {DATASET: split["train"]}
    if group == L9_NORM:
        expected["humano_l9_ep2_sparse5_v2_p0_100"] = [i for i in range(100) if i != 71]
        expected["humano_l9_ep2_sparse5_v2_p1a_100"] = list(range(98))
    if (
        group not in (DATASET, L9_NORM)
        or stats.get("normalization_group", DATASET) != group
        or stats["training_episodes"] != expected
    ):
        raise ValueError("T2 normalization does not match the training split")
    if set(episodes) != set(range(EXTENDED_SLOTS)):
        raise ValueError("Expected all 120 T2 source episodes")
    seeds = {ep["seed"] for ep in episodes.values()}
    tasks = {ep["tasks"][0] for ep in episodes.values()}
    if len(seeds) != 1 or len(tasks) != 1:
        raise ValueError("Expected a single T2 layout seed and instruction")
    return {
        "split_seed": release["seed"],
        "offline_validation": split["validation"],
        "instruction": tasks.pop(),
        "train_seed": seeds.pop(),
        "source_indices": [
            episodes[i]["source_episode_index"] for i in range(EXTENDED_SLOTS)
        ],
    }


def build_manifest(skill, bundle, *, val_seed=2026122302, unseen_seed=2026122303):
    """Store initial pose inputs only. No demonstration keyframes enter a rollout."""
    data = _bundle_layouts(bundle)
    if data["instruction"] != skill["provenance"]["instruction"].strip():
        raise ValueError("The skill and dataset instructions disagree")
    manifest = {
        "schema_version": 1,
        "task": TASK,
        "profile": "extended",
        **data,
        "val_seed": val_seed,
        "unseen_seed": unseen_seed,
        "origin": {k: skill[k] for k in ("anchors", "root_pose")},
    }
    _panels(manifest)
    return manifest


def _panels(manifest):
    if (
        manifest["schema_version"] != 1
        or manifest["task"] != TASK
        or manifest["profile"] != "extended"
        or not manifest["instruction"].strip()
    ):
        raise ValueError("Invalid T2 evaluation manifest")
    seeds = [manifest[f"{key}_seed"] for key in GROUPS]
    if any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(
        GROUPS
    ):
        raise ValueError("Train, val and unseen must use distinct nonnegative seeds")
    sources = manifest["source_indices"]
    held_out = set(manifest["offline_validation"])
    if (
        len(sources) != EXTENDED_SLOTS
        or len(held_out) != len(manifest["offline_validation"])
        or len(held_out) != EXTENDED_SLOTS - PANEL_SIZES["train"]
        or not held_out.issubset(range(EXTENDED_SLOTS))
    ):
        raise ValueError("Invalid T2 offline validation split")

    # Check all original layouts, including offline holdouts, before slicing.
    panels = {key: [] for key in GROUPS}
    seen = set()
    for group, seed in zip(GROUPS, seeds, strict=True):
        indices = sources if group == "train" else range(PANEL_SIZES[group])
        for i, index in enumerate(indices):
            if type(index) is not int or index < 0 or index % EXTENDED_SLOTS != i:
                raise ValueError(f"Invalid layout index for slot {i}")
            anchors, spawn, params = moderate_layout(
                manifest["origin"], seed, index, profile="extended"
            )
            pose = np.r_[
                anchors["bottle"][:2], spawn[:2], params["spawn_delta_yaw_deg"]
            ]
            key = tuple(pose.round(9))
            if not np.isfinite(pose).all() or key in seen:
                raise ValueError("Non-finite or duplicate T2 layout")
            seen.add(key)
            if group == "train" and i in held_out:
                continue
            panels[group].append(
                {
                    "case": f"case_{index:04d}"
                    if group == "train"
                    else f"{group}_{i:04d}",
                    "split": group,
                    "episode_index": i if group == "train" else None,
                    "instruction": manifest["instruction"],
                    "randomization": params,
                    "anchors": {name: pose.tolist() for name, pose in anchors.items()},
                    "spawn": spawn.tolist(),
                }
            )
    return panels


def load_eval_cases(
    path=DEFAULT_MANIFEST, *, groups=("val", "train"), limit=None, bundle=None
):
    """Return cases in fixed order. Limit each requested group independently."""
    manifest = _read_json(path)
    if bundle is not None:
        for key, expected in _bundle_layouts(bundle).items():
            if manifest[key] != expected:
                raise ValueError(f"T2 evaluation manifest disagrees with bundle: {key}")
    if isinstance(groups, str):
        groups = groups.split(",")
    if not groups or len(set(groups)) != len(groups) or not set(groups) <= set(GROUPS):
        raise ValueError("Expected unique T2 groups from train,val,unseen")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("Expected a positive per-group limit")
    panels = _panels(manifest)
    return [case for group in groups for case in panels[group][:limit]]
