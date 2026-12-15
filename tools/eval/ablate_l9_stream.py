"""Closed-loop Sparse5 overlap and FK ablation. No teacher, retries or recovery.

The 2x2 uses native cosine blending throughout. 'strict' additionally reproduces
the actual module-3 quintic seam. Every arm queries the policy on its own RGB
and proprioception. Keep the consumed queues for an independent replay audit.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.controller import Sparse5Controller
from partymimic.evokeypoint.gait_metrics import interfoot_force
from partymimic.evokeypoint.l9.recovery_utils.ik import project_reference
from partymimic.evokeypoint.l9.recovery_utils.monitor import Monitor
from partymimic.evokeypoint.l9.recovery_utils.rollout import project_queue, seed_qpos
from partymimic.evokeypoint.l9.recovery_utils.stream import EXECUTE, LOOKAHEAD, Queue
from partymimic.evokeypoint.l9.recovery_utils.verify import write_json
from partymimic.evokeypoint.l9.vla_eval import (
    DEFAULT_L9_INSTRUCTION,
    Lambda0Sparse5Client,
    apply_chunk_handoff,
    build_l9_scene_from_case,
    extract_live_proprio46,
)
from partymimic.evokeypoint.skill import _interpolate


@dataclass(frozen=True)
class Mode:
    lock: bool
    fk: bool
    quintic: bool = False


MODES = {
    "native": Mode(False, False),
    "lock": Mode(True, False),
    "fk": Mode(False, True),
    "both_cos": Mode(True, True),
    "strict": Mode(True, True, True),
}
BLEND = 4
TRACKED = [0, 2, 3, 4, 5]  # Torso position has no label, only its orientation.
OUTCOMES = ("lifted", "placed", "touched", "apple_up", "success", "fell")


def decode(labels, heading, prev, mode):
    """Shift the 4-row crossfade past the locked rows, without time-shifting the prediction."""
    pose, hands, _ = apply_chunk_handoff(
        labels,
        heading,
        None if prev is None else prev.pose,
        None if prev is None else prev.hands,
        execute=EXECUTE,
        blend=0 if mode.lock else BLEND,
        ankle_z_min=0.0 if mode.lock and not mode.quintic else 0.032,
    )
    if not mode.lock:
        return Queue(pose, hands)
    if mode.quintic:
        q = Queue(pose, hands)
        return q if prev is None else prev.tail(EXECUTE).splice(q, blend=BLEND)
    start = 0
    if prev is not None:
        old = prev.tail(EXECUTE)
        start = LOOKAHEAD
        pose[:start] = old.pose[:start]
        hands[:start] = old.hands[:start]
        sl = slice(start, start + BLEND)
        weight = 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, BLEND)))
        pose[sl] = _interpolate(old.pose[sl], pose[sl], weight[:, None, None])
        hands[sl] = (1 - weight[:, None]) * old.hands[sl] + weight[:, None] * hands[sl]
    pose[start:, 4:6, 2] = np.maximum(0.032, pose[start:, 4:6, 2])
    return Queue(pose, hands)


def project(scene, q, previous_q, count, mode):
    if not mode.fk:
        return q, None
    if mode.lock:
        return project_queue(
            scene, q, None if previous_q is None else previous_q[EXECUTE:], count
        )
    # When overlap can change, solve it again. Start from the last executed
    # configuration, not the old prediction 10 ticks in the future.
    last = None if previous_q is None else previous_q[:EXECUTE]
    stop = count + LOOKAHEAD
    pose = q.pose.copy()
    pose[:stop], w, audit = project_reference(
        scene, pose[:stop], start_qpos=seed_qpos(scene, last)
    )
    if not audit["ok"]:
        raise ValueError(audit)
    return Queue(pose, q.hands), w


def make_scene(args, case):
    skill = json.loads(
        (args.data_root / "skills" / f"episode_{case['episode']:06d}.json").read_text()
    )
    scene, layout = build_l9_scene_from_case(skill, case, args.data_root)
    ctl = Sparse5Controller(args.onnx, scene)
    if ctl.future != LOOKAHEAD:
        raise ValueError("Sparse5 lookahead does not match this experiment")
    return scene, layout, ctl


def run(args, client, guard, index, case, arm):
    mode = MODES[arm]
    folder = args.out / arm / case["case"]
    folder.mkdir(parents=True, exist_ok=True)
    seed = index * 10000 + args.seed_offset
    started = time.monotonic()
    scene, layout, ctl = make_scene(args, case)
    monitor = Monitor(scene)
    prev = previous_q = None
    states, packets, hand_packets, labels_all, obs_hashes, proprio = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    lifts, stats, witness, changes, proj = [], [], [], [], []
    poses, apples, baskets = [], [], []
    peak = 0.0
    wrench = np.empty(6)

    def observe(s, _):
        nonlocal peak
        peak = max(peak, interfoot_force(s, wrench))

    print("start", arm, case["case"], seed, flush=True)
    with mj.Renderer(scene.model, height=360, width=640) as renderer:
        for t in range(0, 1600, EXECUTE):
            renderer.update_scene(scene.data, camera="ego")
            rgb = renderer.render()
            p = extract_live_proprio46(scene)
            obs_hashes.append(
                (sha256(rgb.tobytes()).hexdigest(), sha256(p.tobytes()).hexdigest())
            )
            proprio.append(p)
            with guard:
                labels, _, _ = client.predict(
                    rgb,
                    p,
                    DEFAULT_L9_INSTRUCTION,
                    ode_steps=10,
                    seed=seed + t // EXECUTE,
                )
            labels_all.append(labels)
            original = decode(
                labels,
                np.r_[np.zeros(3), scene.data.xquat[scene.body_ids[0]]],
                prev,
                mode,
            )
            count = min(EXECUTE, 1600 - t)
            q, previous_q = project(scene, original, previous_q, count, mode)
            if previous_q is not None:
                witness.extend(previous_q[:count])
            if prev is not None:
                a = prev.pose[EXECUTE : EXECUTE + LOOKAHEAD]
                b = q.pose[:LOOKAHEAD]
                changes.append(np.linalg.norm(a[..., :3] - b[..., :3], axis=-1))
                if mode.lock:
                    np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(
                        prev.hands[EXECUTE : EXECUTE + LOOKAHEAD], q.hands[:LOOKAHEAD]
                    )
            first = LOOKAHEAD if mode.lock and prev is not None else 0
            sl = slice(first, count + LOOKAHEAD)
            proj.extend(
                np.linalg.norm(original.pose[sl, :, :3] - q.pose[sl, :, :3], axis=-1)
            )
            packets.append(q.pose)
            hand_packets.append(q.hands)
            prev = q
            for i in range(count):
                states.append(scene.snapshot())
                poses.append(scene.keypoints())
                apples.append(scene.data.body("apple").xpos.copy())
                baskets.append(scene.data.body("basket").xpos.copy())
                peak = 0.0
                scene.step(
                    ctl.act(q.pose[i : i + LOOKAHEAD + 1]),
                    q.hands[i],
                    substep_observer=observe,
                )
                monitor.step(scene, t + i, q.hands[i], peak)
                c = scene.contacts()
                stats.append(
                    (
                        scene.basket_on_table(c),
                        scene.apple_in_basket(c),
                        c["apple_right"],
                        c["robot_table_N"],
                        peak,
                    )
                )
                lifts.append(
                    [
                        scene.data.body(k).xpos[2] - scene.initial_anchors[k][2]
                        for k in ("basket", "apple")
                    ]
                )
                if monitor.hold >= 30 or monitor.fell:
                    break
            if monitor.hold >= 30 or monitor.fell:
                break
    T = len(states)
    packets = np.asarray(packets)
    hand_packets = np.asarray(hand_packets)
    cmd = packets[:, :EXECUTE].reshape(-1, 6, 7)[:T]
    hands = hand_packets[:, :EXECUTE].reshape(-1, 2)[:T]
    stats = np.asarray(stats)
    lifts = np.asarray(lifts)
    proj = np.asarray(proj)
    changes = np.asarray(changes).reshape(-1, LOOKAHEAD, 6)
    out = monitor.summary()
    out.update(
        case=case["case"],
        mode=arm,
        seed_base=seed,
        layout=layout,
        steps=T,
        lock=mode.lock,
        fk=mode.fk,
        quintic=mode.quintic,
        repair=False,
        lifted=bool(lifts[:, 0].max() >= 0.12),
        placed=bool(stats[:, 0].any()),
        touched=bool(stats[:, 2].max() > 0.05),
        apple_up=bool(lifts[:, 1].max() >= 0.03),
        max_change_m=float(changes[:, :, TRACKED].max(initial=0)),
        max_project_m=float(proj[:, TRACKED].max()),
        seconds=round(time.monotonic() - started, 2),
    )
    np.savez_compressed(
        folder / "trace.npz",
        state=states,
        actual=poses,
        apple=apples,
        basket=baskets,
        hands=hands,
        cmd=cmd,
        stats=stats,
        lifts=lifts,
        packets=packets,
        hand_packets=hand_packets,
        labels=labels_all,
        obs_hashes=obs_hashes,
        proprio=proprio,
        proj=proj,
        changes=changes,
        witness=witness[:T],
        final_state=scene.snapshot(),
    )
    write_json(folder / "metadata.json", out)
    print(
        "done",
        arm,
        case["case"],
        [int(out[k]) for k in ("lifted", "placed", "touched", "apple_up", "success")],
        out["seconds"],
        flush=True,
    )
    return out


def flatten(packets, steps):
    """Keep the last policy packet's **real** ten future rows, even for short chunks."""
    last = steps - (len(packets) - 1) * EXECUTE
    if not 1 <= last <= EXECUTE or packets.shape[1] < EXECUTE + LOOKAHEAD:
        raise ValueError("Inconsistent packet history")
    rows = packets[:, :EXECUTE].reshape((-1, *packets.shape[2:]))
    return np.concatenate((rows[:steps], packets[-1, last : last + LOOKAHEAD]))


def replay_audit(args, case, arm):
    """Replay T controls twice from reset. Do not execute the last ten lookahead rows."""
    folder = args.out / arm / case["case"]
    with np.load(folder / "trace.npz") as trace:
        states, final, packets, hands = (
            trace[k] for k in ("state", "final_state", "packets", "hands")
        )
        flat = flatten(packets, len(states))
        np.testing.assert_array_equal(flat[:-LOOKAHEAD], trace["cmd"])
        np.testing.assert_array_equal(
            flatten(trace["hand_packets"], len(states))[:-LOOKAHEAD], hands
        )
    result = {}
    for source in ("packets", "flat"):
        scene, _, ctl = make_scene(args, case)
        monitor = Monitor(scene)
        np.testing.assert_array_equal(scene.snapshot(), states[0])
        first = None
        for t, hand in enumerate(hands):
            k, i = divmod(t, EXECUTE)
            packet = (
                packets[k, i : i + LOOKAHEAD + 1]
                if source == "packets"
                else flat[t : t + LOOKAHEAD + 1]
            )
            scene.step(ctl.act(packet), hand)
            # Only task success is evaluated here, not collection contact gates.
            monitor.step(scene, t, hand, 0.0)
            target = states[t + 1] if t + 1 < len(states) else final
            if first is None and not np.array_equal(scene.snapshot(), target):
                first = t
        result[source] = {
            "exact": first is None,
            "first_diff_t": first,
            "success": monitor.success,
        }
    write_json(folder / "replay.json", result)
    if not result["packets"]["exact"] or (
        MODES[arm].lock and not result["flat"]["exact"]
    ):
        raise RuntimeError(f"Replay mismatch in {folder}: {result}")


def summarize(out, names, modes):
    """Use paired comparisons within this run, even when resuming a subset."""
    rows = []
    totals = {}
    passed = {}
    for arm in modes:
        passed[arm] = set()
        for name in names:
            folder = out / arm / name
            metadata = json.loads((folder / "metadata.json").read_text())
            row = {
                k: metadata[k]
                for k in (
                    "case",
                    "mode",
                    "seed_base",
                    "steps",
                    *OUTCOMES,
                    "max_change_m",
                    "max_project_m",
                    "seconds",
                )
            }
            if (folder / "replay.json").exists():
                for source, audit in json.loads(
                    (folder / "replay.json").read_text()
                ).items():
                    row.update({f"{source}_{k}": x for k, x in audit.items()})
            rows.append(row)
            if row["success"]:
                passed[arm].add(name)
        group = rows[-len(names) :]
        totals[arm] = {
            "n": len(names),
            **{k: sum(r[k] for r in group) for k in OUTCOMES},
        }
        if all("flat_exact" in r for r in group):
            for k in ("packets_exact", "flat_exact", "flat_success"):
                totals[arm][k] = sum(r[k] for r in group)
    pairs = {}
    for a, b in (
        ("native", "lock"),
        ("native", "fk"),
        ("lock", "both_cos"),
        ("fk", "both_cos"),
        ("native", "strict"),
        ("both_cos", "strict"),
    ):
        if a in modes and b in modes:
            pairs[f"{a}_to_{b}"] = {
                "gains": sorted(passed[b] - passed[a]),
                "losses": sorted(passed[a] - passed[b]),
            }
    with (out / "outcomes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "summary.json", {"modes": totals, "comparisons": pairs})
    print(json.dumps(totals, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest", type=Path, default=Path("manifests/humano_l9_module3_val15.json")
    )
    ap.add_argument(
        "--openlambda", type=Path, default=Path.home() / "workspace/openlambda"
    )
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("data/humano_l9"))
    ap.add_argument("--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx"))
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument(
        "--workers",
        type=int,
        default=2,
        help="independent simulators sharing one serialized VLA",
    )
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument(
        "--audit",
        action="store_true",
        help="also replay full packet history and flattened rows on CPU",
    )
    args = ap.parse_args()
    cases = json.loads(args.manifest.read_text())
    index = {c["case"]: (i, c) for i, c in enumerate(cases, 1)}
    names = args.cases or list(index)
    if (
        not names
        or len(index) != len(cases)
        or len(set(names)) != len(names)
        or not set(names) <= index.keys()
        or any(not n or n != Path(n).name or n == ".." for n in names)
    ):
        ap.error("unknown or duplicate layout")
    if args.workers < 1 or len(set(args.modes)) != len(args.modes):
        ap.error("workers must be positive and modes unique")
    jobs = [(*index[n], arm) for n in names for arm in args.modes]
    args.out.mkdir(parents=True, exist_ok=True)
    (stats,) = (args.model / "data_bundle/stats").glob("*p0*.json")
    cfg = {
        "stats_sha256": sha256(stats.read_bytes()).hexdigest(),
        "model": str(args.model.resolve()),
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "onnx_sha256": sha256(args.onnx.read_bytes()).hexdigest(),
        "seed_offset": args.seed_offset,
        "execute": EXECUTE,
        "blend": BLEND,
        "lookahead": LOOKAHEAD,
        "repair": False,
    }
    cfgfile = args.out / "config.json"
    if cfgfile.exists() and json.loads(cfgfile.read_text()) != cfg:
        ap.error("different experiment in this output directory")
    write_json(cfgfile, cfg)
    pending = [
        j
        for j in jobs
        if not (args.out / j[2] / j[1]["case"] / "metadata.json").exists()
    ]
    if pending:
        evaluate(args, stats, pending)
    if args.audit:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(lambda job: replay_audit(args, *job[1:]), jobs):
                gc.collect()
    summarize(args.out, names, args.modes)


def evaluate(args, stats, jobs):
    guard = Lock()
    with Lambda0Sparse5Client(
        model=args.model,
        stats=stats,
        openlambda_root=args.openlambda,
        device="cuda:0",
        require_fast_linear_attention=True,
    ) as client:
        if (
            client.info["mock"]
            or Path(client.info["stats"]).resolve() != stats.resolve()
        ):
            raise RuntimeError("Invalid worker")
        write_json(args.out / "worker.json", client.info)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(lambda job: run(args, client, guard, *job), jobs):
                # Python cycles can retain entire native MuJoCo allocations.
                gc.collect()


if __name__ == "__main__":
    main()
