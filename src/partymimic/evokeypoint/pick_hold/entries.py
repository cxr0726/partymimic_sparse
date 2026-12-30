"""Validation panel and causal S0 handoff for the local Pick-and-Hold policy."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from ..l9.strict_eval.projection import replay_fk_certificate
from ..l9.strict_eval.stream import BLEND, LOOKAHEAD, Queue
from ..t2.checkpoint_eval import History
from .scene import ASSETS

DATASET = "pick_and_hold_sparse5"
NORMALIZATION = "pick_hold_480_t2_v1_l9_v2_p0_p1a"
ENTRY = Path("pick_hold_480/meta/eval")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_panel(root, bundle):
    """Check the checkpoint's physical split independently of file names."""
    path = root / ENTRY
    panel = read(path / "manifest.json")
    cases = panel["cases"]
    require(
        panel["dataset_name"] == DATASET
        and panel["entry_offset"] == 20
        and panel["lookahead"] == LOOKAHEAD,
        "Unexpected entry protocol",
    )
    groups = Counter((case["asset"], case["group"]) for case in cases)
    require(
        groups == Counter({(a, g): 3 for a in ASSETS for g in ("near", "far")}),
        "Expected 3 validation cases per stratum",
    )
    train, val = (
        read(bundle / split / f"{DATASET}.json") for split in ("train", "validation")
    )
    train_ids = {row["source_episode_index"] for row in train["datalist"]}
    val_rows = {
        row["source_episode_index"]: row for row in val["datalist"] if row["seed"] == 0
    }
    require(
        len(train_ids) == 456
        and len(val_rows) == 24
        and not train_ids.intersection(val_rows)
        and set(val_rows) == {c["source_episode_index"] for c in cases}
        and len({c["case"] for c in cases}) == 24,
        "Unexpected or overlapping physical split",
    )
    for case in cases:
        r = val_rows[case["source_episode_index"]]
        key = case["case"]
        require(
            key
            and Path(key).name == key
            and all(
                case[k] == r[k]
                for k in (
                    "case",
                    "episode_index",
                    "training_start",
                    "walk_ticks",
                    "asset",
                    "group",
                    "source_npz_sha256",
                )
            )
            and r["split"] == "validation"
            and r["tasks"] == [case["instruction"]]
            and case["training_start"] == case["walk_ticks"] + 20
            and (case["walk_ticks"] > 0) == (case["group"] == "far")
            and case["training_start"] + LOOKAHEAD < r["reach"]
            and digest(path / (key + ".npz")) == case["prefix_sha256"],
            f"Invalid or mismatched validation entry: {key}",
        )
    stats = bundle / "stats" / f"{DATASET}.json"
    meta = read(stats)
    require(
        meta["dataset_name"] == DATASET
        and meta["action_space"] == "robot_partymimic_sparse5"
        and meta["normalization_group"] == NORMALIZATION
        and meta["coordinate_contract"] == "sparse5_chunk_xy_quotient_v1"
        and meta["normalization_contract"] == "quantile_q01_q99_v1"
        and meta["training_episodes"][DATASET]
        == [r["episode_index"] for r in train["datalist"]]
        and meta == read(root / "pick_hold_480_bundle/stats" / stats.name),
        "Expected the same three-dataset +20 normalization as the published release",
    )
    for key, width in (("action", 53), ("proprio", 46)):
        lo, scale = [np.asarray(meta[key][k], dtype=float) for k in ("q01", "scale")]
        require(
            lo.shape == scale.shape == (width,)
            and np.isfinite([lo, scale]).all()
            and np.all(scale > 0),
            f"Invalid {key} normalization",
        )
    return cases, stats


def entry_queue(commands, hands, locked_q):
    # Pad the *already consumed* preview with its last stationary pose, solely
    # for the 4-frame splice. No extra teacher targets are opened at handoff.
    def extend(x):
        return np.concatenate([x, np.repeat(x[-1:], BLEND, axis=0)])

    return History(
        Queue(extend(commands[-LOOKAHEAD:]), extend(hands[-LOOKAHEAD:])),
        locked_q.copy(),
    )


def enter(scene, controller, root, case):
    path = root / ENTRY / (case["case"] + ".npz")
    n = case["training_start"]
    require(
        controller.future == LOOKAHEAD and np.isclose(scene.model.opt.timestep, 0.005),
        "Expected Sparse5 with 10-tick preview and 200 Hz MuJoCo",
    )
    with np.load(path, allow_pickle=False) as data:
        initial, cmd, hand, q, expected = (
            data[k]
            for k in ("initial", "commands", "hands", "locked_q", "expected_entry_qpos")
        )
    for a, shape in (
        (initial, (mj.mj_stateSize(scene.model, scene.state_spec),)),
        (cmd, (n + LOOKAHEAD, 6, 7)),
        (hand, (n + LOOKAHEAD, 2)),
        (q, (LOOKAHEAD, 36)),
        (expected, (scene.model.nq,)),
    ):
        require(
            a.shape == shape and np.isfinite(a).all(), f"Invalid entry array in {path}"
        )
    require(
        not hand.any() and replay_fk_certificate(scene, q, cmd[n:])["ok"],
        "Invalid open-hand S0 entry or preview witness",
    )
    scene.restore(initial)
    controller.reset()
    for t in range(n):
        scene.step(controller.act(cmd[t : t + LOOKAHEAD + 1]), hand[t])
    # Compare the robot only. The held-out reference is never assigned into
    # the live scene. Small cross-host ONNX numerical differences are logged.
    body = np.r_[
        scene.root_qadr : scene.root_qadr + 7, scene.q_indices, scene.hand_q.ravel()
    ]
    err = float(np.abs(scene.data.qpos[body] - expected[body]).max())
    require(
        np.isfinite(err) and err < 0.05, f"Entry diverged for {case['case']}: {err}"
    )
    return entry_queue(cmd, hand, q), err
