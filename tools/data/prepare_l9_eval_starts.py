"""Build small post-placement starts for the original L9 v2 P1-A train clips, once."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from partymimic.evokeypoint.controller import Sparse5Controller
from partymimic.evokeypoint.l9.vla_eval import extract_live_proprio46
from partymimic.evokeypoint.l9.vla_export import build_l9_scene_from_report
from partymimic.evokeypoint.openlambda_adapter import compose_humano46_proprio
from partymimic.evokeypoint.vla_chunk import ReplayChunkSource


def prepare(row, *, runs, dataset, root, onnx):
    case, pair = row["case"], row["p1a"]
    run = runs / case
    report = json.loads((run / "report.json").read_text())
    start = pair["parent_frame"]
    source = ReplayChunkSource(run / "reference_1d.npz")
    if (
        start != report["p1a"]["start_frame"]
        or start + row["length"] != len(source.hand)
        or any(report["p1a"][key] != pair[key] for key in ("parent_case", "apple_delta_table_xy_m"))
    ):
        raise ValueError(f"{case}: expected the original full-reference P1-A export")
    skill = json.loads((root / "skills/episode_000002.json").read_text())
    scene = build_l9_scene_from_report(skill, report, root)
    controller = Sparse5Controller(onnx, scene)
    # Same Sparse5 lookahead as the original exporter until the observation at start.
    # No past/future action queue or reference labels are serialized.
    for t in range(start):
        scene.step(controller.act(source.command[t : t + controller.future + 1]), source.hand[t])
    history, orientations, previous, fresh = controller.snapshot()
    state = scene.snapshot()
    scene.restore(state)
    columns = ["obs.proprio", "obs.hand_q", "obs.meas_kp_pose_w", "obs.qvel"]
    obs = next(pq.ParquetFile(dataset / row["parquet"]).iter_batches(batch_size=1, columns=columns))
    proprio, hand, kp, qvel = (np.array(col[0].as_py(), np.float32) for col in obs.columns)
    np.testing.assert_array_equal(scene.keypoints().astype(np.float32), kp.reshape(6, 7))
    np.testing.assert_array_equal(scene.data.qvel[scene.v_indices].astype(np.float32), qvel)
    np.testing.assert_array_equal(extract_live_proprio46(scene), compose_humano46_proprio(proprio, hand))
    if fresh or not scene.basket_on_table(scene.contacts()):
        raise ValueError(f"{case}: no controller history or basket not on table")
    path = root / "p1a_starts" / f"{case}.npz"
    np.savez_compressed(
        path,
        case=case,
        parent=pair["parent_case"],
        frame=start,
        delta=pair["apple_delta_table_xy_m"],
        state=state,
        history=history,
        orientations=orientations,
        previous=previous,
        keypoints=scene.keypoints(),
        **scene.anchors(),
    )
    return case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data/humano_l9"))
    p.add_argument("--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    (args.data_root / "p1a_starts").mkdir(parents=True, exist_ok=True)
    train = [json.loads(f.read_text()) for f in (args.bundle / "train").glob("*.json")]
    (clips,) = [x for x in train if "p1a" in x["datalist"][0]]
    dataset = args.bundle.parent / clips["root_path"]
    episodes = {
        r["case"]: r for r in map(json.loads, (dataset / "meta/episodes.jsonl").read_text().splitlines())
    }
    rows = []
    for row in clips["datalist"]:
        record = episodes[row["case"]]
        if any(record[key] != row[key] for key in ("p1a", "episode_index", "length")):
            raise ValueError(f"Dataset and train split disagree for {row['case']}")
        rows.append(record)
    task = partial(prepare, runs=args.runs, dataset=dataset, root=args.data_root, onnx=args.onnx)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, case in enumerate(pool.map(task, rows), 1):
            print(f"[{i}/{len(rows)}] {case} verified", flush=True)


if __name__ == "__main__":
    main()
