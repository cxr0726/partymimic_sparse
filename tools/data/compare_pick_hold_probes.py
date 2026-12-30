"""Compare reset-object and late wrist offsets on the same 24 frozen teachers."""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from partymimic.evokeypoint.pick_hold import replay
from partymimic.evokeypoint.pick_hold.plan import Layout, Plan
from partymimic.evokeypoint.pick_hold.scene import ASSETS

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results/pick_and_hold_480_source"
CONTROLLER = ROOT / "results/humano_a3/sparse5.onnx"
DEFAULT_OUT = ROOT / "results/pick_and_hold_480_review/wrist_object_validation.json"
DIRECTIONS = ("front", "back", "left", "right")


def require(value, message):
    if not value:
        raise ValueError(message)


def checksum(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(case):
    episode_dir = ARCHIVE / "episodes" / case["case"]
    report = json.loads((episode_dir / "report.json").read_text())
    label = report["logs"][-1]
    path = episode_dir / "pick_hold.npz"
    require(
        case["source_npz_sha256"] == report["source_npz_sha256"] == checksum(path),
        f"Mismatched archive {path}",
    )
    layout = Layout(**case["layout"])
    scene = replay.SingleScene(
        case["asset"], layout.height, layout.object_xy(), layout.yaw
    )
    ctrl = replay.Sparse5Controller(CONTROLLER, scene)
    require(
        ctrl.future == 10 and ctrl.session.get_providers() == ["CPUExecutionProvider"],
        "Expected CPU ONNX with 10-frame preview",
    )
    center, span = replay.apple_grasp_span_geometry(scene, 1)
    if case["asset"] == "bottle":
        center = center + 0.036 * span
    with np.load(path, allow_pickle=False) as data:
        plan = Plan(
            data["cmd"],
            data["witness"],
            data["hand"],
            int(data["reach"]),
            int(data["close"]),
            int(data["ready"]),
            center,
            data["relative_wrist"],
        )
        initial, post = data["initial"], data["post"]
    callbacks = replay.monitor(scene)
    sim = replay.FrozenTrials(scene, ctrl, initial, *callbacks)
    nominal = sim.run(plan.cmd, plan.hand, checkpoints=(plan.close - 25 - ctrl.future,))
    err = float(np.max(np.abs(post - np.stack([r["state"] for r in nominal.rows]))))
    require(err == 0.0, f"Nominal qpos changed by {err} for {path}")
    original = replay._probe_report(replay.metrics(scene, plan, nominal))
    require(original["retained"], f"Nominal retention failed for {path}")
    wrist = replay.wrist_probes(
        sim, plan, nominal, {k: replay.AXES[k] for k in DIRECTIONS}, 0.02
    )
    # Translate the free object before settling. Keep the S0 reference unchanged.
    objects = {}
    for xy in ((-0.02, 0.0), (0.02, 0.0), (0.0, -0.02), (0.0, 0.02)):
        scene.restore(initial)
        i, v = scene.object_qadr, scene.object_vadr
        scene.data.qpos[i : i + 2] += scene.table_rot[:2, :2] @ np.asarray(xy)
        scene.data.qvel[v : v + 6] = 0.0
        t = replay.FrozenTrials(scene, ctrl, scene.snapshot(), *callbacks).run(
            plan.cmd, plan.hand
        )
        objects[str(list(xy))] = replay._probe_report(replay.metrics(scene, plan, t))
    measured = objects if case["asset"] == "apple" else wrist
    # The apple archive formats signed zero as -0.0 on some axes.
    expected = label["probes_2cm"]
    if case["asset"] == "apple":
        expected = {
            str([a or 0.0, b or 0.0]): m
            for key, m in expected.items()
            for a, b in [json.loads(key)]
        }
    require(set(expected) == set(measured), f"Probe directions changed for {path}")
    mismatch = {
        k: [f for f in m if m[f] != expected[k][f]] for k, m in measured.items()
    }
    summary = {k: case[k] for k in ("asset", "case", "group")}
    return {
        **summary,
        "nominal_max_qpos_error": err,
        "original": original,
        "object": objects,
        "wrist": wrist,
        "archive_method": label["probe_kind"],
        "archive_mismatch": {k: v for k, v in mismatch.items() if v},
    }


def score(rows):
    res = {
        "cases": len(rows),
        "archive_mismatch": sum(len(r["archive_mismatch"]) for r in rows),
    }
    for k in ("object", "wrist"):
        probes = [(r["case"], name, p) for r in rows for name, p in r[k].items()]
        res[k] = {
            "ok4": sum(all(p["retained"] for p in r[k].values()) for r in rows),
            "ok": sum(p["retained"] for _, _, p in probes),
            "hold_100": sum(p["hold"] >= 100 for _, _, p in probes),
            "n": len(probes),
            "failure_counts": Counter(
                reason for _, _, p in probes for reason in p["failures"]
            ),
            "failed": [
                (case, direction, p)
                for case, direction, p in probes
                if not p["retained"]
            ],
        }
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cfg = json.loads((ARCHIVE / "collection/settings.json").read_text())
    require(
        checksum(CONTROLLER) == cfg["onnx"]
        and checksum(CONTROLLER.with_suffix(".yaml")) == cfg["yaml"],
        "Wrong CPU model or YAML",
    )
    panel = (
        ROOT
        / "data_vla/pick_and_hold_480/pick_hold_480_bundle/validation/pick_and_hold_sparse5.json"
    )
    cases = [
        r
        for r in json.loads(panel.read_text())["datalist"]
        if r["episode_index"] % 3 == 0
    ]
    require(
        len(cases) == 24 and len({case["case"] for case in cases}) == 24,
        "Expected 24 held-out entries",
    )
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run, cases):
            rows.append(r)
            print(
                len(rows),
                r["case"],
                {
                    k: [name for name, p in r[k].items() if not p["retained"]]
                    for k in ("object", "wrist")
                },
                flush=True,
            )
    summary = {
        "all": score(rows),
        **{
            g: score([r for r in rows if g in (r["asset"], r["group"])])
            for g in (*ASSETS, "near", "far")
        },
    }
    report = {
        "panel_sha256": checksum(panel),
        "controller_sha256": cfg["onnx"],
        "description": "Independent 20 mm table XY offsets from reset, or 20 mm pelvis-frame wrist offsets ramped from close-25 to close-5. Same frozen plan and retention metrics.",
        "wall_time_s": time.monotonic() - start,
        "summary": summary,
        "rows": rows,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    require(
        summary["all"]["archive_mismatch"] == 0,
        f"Archived probes disagree. Inspect {args.out}",
    )


if __name__ == "__main__":
    main()
