"""Autonomous L-9 evaluation using strict 50/25 or a training-time RTC policy.

The original 75 training starts are fixed at seed 297, matching the legacy 50/15 panel.
The validation and final-test groups use the module 3 manifest order and seeds.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj

from partymimic.evokeypoint.l9.strict_eval.rollout import Engine
from partymimic.evokeypoint.l9.strict_eval.rtc_eval import (
    RTC_PROTOCOLS,
    ActionAudit,
    add_rtc_options,
    check_worker,
    resolve_rtc,
    rtc_manifest,
    summarize_rtc,
)
from partymimic.evokeypoint.l9.vla_eval import (
    Lambda0Sparse5Client,
    build_l9_scene_from_case,
    restore_p1a_start,
)

ROOT = Path(__file__).resolve().parents[2]
# Only non-Git assets may come from a previous evaluation installation.
RUNTIME = Path(os.environ.get("L9_RUNTIME_ROOT") or ROOT).expanduser().resolve()
DATA = RUNTIME / "data/humano_l9"
ONNX = RUNTIME / "results/humano_a3/sparse5.onnx"
MANIFESTS = ROOT / "manifests"
SKILL = DATA / "skills/episode_000002.json"


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fixed_panel():
    """Match the original two train groups and the separate Module 3 holdouts."""
    episodes = []
    for name, count, offset in (
        ("train50", 50, 0),
        ("p1a25", 25, 50),
        ("val15", 15, 0),
        ("unseen20", 20, 0),
    ):
        cases = load(MANIFESTS / f"humano_l9_module3_{name}.json")
        if len(cases) != count:
            raise ValueError(f"Unexpected size for {name}")
        for i, original in enumerate(cases, 1):
            case = dict(original)
            if name == "train50":
                case.pop("t0_visibility", None)
            if (
                case["episode"] != 2
                or ("p1a" in case) != (name == "p1a25")
                or Path(case["case"]).name != case["case"]
            ):
                raise ValueError(f"Invalid {name} case: {case}")
            episodes.append(
                {
                    "case": case,
                    "group": name,
                    "seed_base": (i + offset) * 10000,
                    "max_steps": 450 if name == "p1a25" else 1600,
                }
            )
    if len({r["case"]["case"] for r in episodes}) != len(episodes):
        raise ValueError("Overlapping evaluation cases")
    return {
        "stats": "humano_l9_ep2_sparse5_v2_p0_100.json",
        "sha256": "ea4d42415520219a967085ff8eee637bd5e9e9218e8db561e252122f7c7c7fe6",
        "episodes": episodes,
    }


def prepare(row):
    scene, _ = build_l9_scene_from_case(load(SKILL), row["case"], DATA)
    engine = Engine(scene, ONNX, seed=row["seed_base"])
    trace = engine.start()
    if row["group"] == "p1a25":
        # Restore the complete control history *after* start() resets the tracker.
        restore_p1a_start(scene, engine.controller, row["case"], DATA)
    return engine, trace


def check_bundle(path, panel):
    stats = path / "stats" / panel["stats"]
    if sha(stats) != panel["sha256"]:
        raise ValueError(f"Unexpected normalization: {stats}")
    anchor = load(stats)
    anchor.pop("dataset_name")
    for sibling in (path / "stats").glob("*.json"):
        other = load(sibling)
        other.pop("dataset_name")
        if other != anchor:
            raise ValueError(f"Normalization mismatch in {sibling}")
    meta = load(path / "manifest.json")
    originals = set(anchor["training_episodes"])
    names = set(meta["datasets"])
    if names not in (originals, originals | {"l9_recovery"}):
        raise ValueError("Expected original split or the same split plus recovery")
    training = set()
    for ds in names:
        if ds in originals and sorted(meta["datasets"][ds]["train"]) != sorted(
            anchor["training_episodes"][ds]
        ):
            raise ValueError(f"Train split changed for {ds}")
        rows = load(path / "train" / f"{ds}.json")["datalist"]
        if sorted(x["episode_index"] for x in rows) != sorted(
            meta["datasets"][ds]["train"]
        ):
            raise ValueError(f"Wrong index list for {ds}")
        training.update(x["case"] for x in rows)
    for row in panel["episodes"]:
        case = row["case"]["case"]
        if (case in training) != (row["group"] in ("train50", "p1a25")):
            raise ValueError(f"Train/holdout mismatch for {case}")
    return stats


class AuditPolicy(ActionAudit):
    """Record fingerprints, not frames, to localize stochastic differences."""

    def predict(self, rgb, state, prompt, *, seed, ode_steps, action_prefix_phys=None):
        kw = {} if action_prefix_phys is None else {"action_prefix_phys": action_prefix_phys}
        out = self.client.predict(rgb, state, prompt, seed=seed, ode_steps=ode_steps, **kw)
        self.queries.append(
            dict(
                seed=int(seed),
                action_backend=getattr(self.client, "last_backend", None),
                inference_ms=out[1],
                prefix_len=0 if action_prefix_phys is None else len(action_prefix_phys),
                **{
                    name: hashlib.sha256(v.tobytes()).hexdigest()
                    for name, v in zip(
                        ("rgb", "state", "command"), (rgb, state, out[0]), strict=True
                    )
                },
            )
        )
        self.record_scale(out[0], action_prefix_phys)
        return out


def run(args):
    rtc = resolve_rtc(args)
    panel = fixed_panel()
    selected = args.groups.split(",")
    if len(set(selected)) != len(selected) or not set(selected) <= {
        r["group"] for r in panel["episodes"]
    }:
        raise ValueError("Expected groups from val15,train50,p1a25,unseen20")
    rows = [row for g in selected for row in panel["episodes"] if row["group"] == g]
    stats = check_bundle(args.check_bundle or args.model / "data_bundle", panel)
    if args.check_bundle:
        for i, row in enumerate(rows, 1):
            engine, _ = prepare(row)
            with mj.Renderer(engine.scene.model, 360, 640) as renderer:
                renderer.update_scene(engine.scene.data, camera="ego")
                if not renderer.render().any():
                    raise ValueError(f"Blank image at {i}")
            if i % 10 == 0:
                print("Checked", i, flush=True)
        print("Ready", len(rows), "starts,", rtc or "strict 50/25")
        return
    state = load(args.model / "state.json")
    if state["num_actions"] != 50 or args.model.name != f"ckpt-{state['global_step']}":
        raise ValueError("Use a published 50-frame checkpoint")
    protocol = args.protocol if rtc else "strict50/25_L10_blend4_FK_ode10"
    manifest = rtc_manifest(rtc, state, args.openlambda_root)
    if not rtc and state["rtc_max_delay"]:
        print("RTC checkpoint evaluated with P=0 (strict25). Use --protocol rtc_sync for P=10.")
    action_stats = load(stats)["action"] if rtc else None
    if args.smoke:
        rows = [next(r for r in rows if r["group"] == g) for g in selected]
        args.output = args.output / "smoke"
    if (args.output / "panel.json").exists():
        raise ValueError(
            "Found a legacy 50/15 panel. Choose a separate strict 50/25 output."
        )
    out = args.output / args.model.name
    out.mkdir(parents=True, exist_ok=True)
    pinned = {
        "protocol": protocol,
        **manifest,
        "teacher": False,
        "groups": selected,
        "smoke": args.smoke,
        "stats": sha(stats),
        "panel": hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest(),
        "model": {p.name: sha(p) for p in args.model.glob("model*.safetensors")},
        "onnx": sha(ONNX),
        "yaml": sha(ONNX.with_suffix(".yaml")),
        "skill": sha(SKILL),
        "snapshots": {
            r["case"]["case"]: sha(DATA / "p1a_starts" / (r["case"]["case"] + ".npz"))
            for r in rows
            if r["group"] == "p1a25"
        },
    }
    if rtc:
        pinned.update(evaluator=sha(Path(__file__)), config=sha(args.model / "config.json"),
                      device=args.device, mujoco=mj.__version__)
    if not pinned["model"]:
        raise ValueError("No model.safetensors")
    with (args.output / "eval.log").open("a", buffering=1) as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def emit(t):
            print(t, file=log, flush=True)
            print(t, flush=True)

        inputs = out / "inputs.json"
        if inputs.exists() and load(inputs) != pinned:
            raise ValueError("Evaluation inputs changed. Choose a new output.")
        save(inputs, pinned)
        if (out / "summary.json").exists():
            emit(f"{out.name} already evaluated")
            return
        start = time.monotonic()
        results = []
        emit(f"{out.name} {rtc or 'strict 50/25'}, autonomous only, {len(rows)} episodes")
        with Lambda0Sparse5Client(
            openlambda_root=args.openlambda_root,
            model=args.model,
            stats=stats,
            device=args.device,
            ode_steps=rtc.ode_steps if rtc else 10,
            require_fast_linear_attention=True,
        ) as policy:
            if policy.info["mock"] or sha(Path(policy.info["stats"])) != sha(stats):
                raise ValueError("Unexpected policy or stats")
            check_worker(policy.info, pinned)
            save(out / "worker.json", policy.info)
            for i, row in enumerate(rows, 1):
                case = row["case"]["case"]
                g = row["group"]
                path = out / (case + ".json")
                if path.exists():
                    result = load(path)
                else:
                    engine, trace = prepare(row)
                    with mj.Renderer(engine.scene.model, 360, 640) as renderer:
                        audited = AuditPolicy(policy, action_stats)
                        if rtc:
                            audit = []
                            engine.student_rtc(trace, audited, renderer, row["max_steps"], rtc, audit)
                        else:
                            engine.student(trace, audited, renderer, row["max_steps"])
                    result = {
                        "case": case,
                        "group": g,
                        "seed": row["seed_base"],
                        "ticks": trace.ticks,
                        "queries": audited.queries,
                        **({"rtc_audit": audit} if rtc else {}),
                        "baseline": trace.monitor.summary(),
                    }
                    save(path, result)
                results.append(result)
                m = result["baseline"]
                emit(
                    f"{out.name} [{i}/{len(rows)}] {g} {case} success={int(m['success'])} stage={m['stage']} hold={m['hold']} fell={m['fell']}"
                )
        summary = {
            "protocol": pinned["protocol"],
            "teacher": False,
            "elapsed_s": time.monotonic() - start,
            "groups": {},
        }
        if rtc:
            summary.update(manifest, rtc_audit=summarize_rtc(results))
        for g in selected:
            group = [x["baseline"] for x in results if x["group"] == g]
            wins = sum(m["success"] for m in group)
            metrics = {
                "successes": wins,
                "count": len(group),
                "rate": wins / len(group),
                "still_success_at_end": sum(
                    m["success"] and m["hold"] >= 10 for m in group
                ),
                "hold30": sum(m["success"] and m["hold"] >= 30 for m in group),
                "fell": sum(m["fell"] for m in group),
                "basket_lifted": None
                if g == "p1a25"
                else sum(m["basket_lift_m"] >= 0.12 for m in group),
                "apple_lifted": sum(m["apple_lift_m"] >= 0.03 for m in group),
                "opposed_apple_lift": sum("M4" in m["milestones"] for m in group),
            }
            summary["groups"][g] = metrics
            emit(
                f"{out.name} {g} autonomous {wins}/{len(group)} ({wins / len(group):.2%})"
            )
        save(out / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--model", type=Path)
    sel.add_argument("--check-bundle", type=Path)
    p.add_argument(
        "--groups", default=os.environ.get("L9_GROUPS", "val15,train50,p1a25")
    )
    p.add_argument("--device", default=os.environ.get("L9_EVAL_DEVICE", "cuda:0"))
    p.add_argument(
        "--openlambda-root",
        type=Path,
        default=Path(
            os.environ.get(
                "L9_OPENLAMBDA_ROOT",
                ROOT.parent / "openlambda",
            )
        ),
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--protocol", choices=("strict25", "legacy15", *RTC_PROTOCOLS),
        default=os.getenv("L9_EVAL_PROTOCOL"),
        help="Default strict25 for old models, rtc_sync for RTC models. legacy15 uses the old panel.",
    )
    add_rtc_options(p, "L9")
    opts = p.parse_args()
    if opts.model:
        opts.model = opts.model.resolve()
        if opts.protocol is None and load(opts.model / "state.json")["rtc_max_delay"]:
            opts.protocol = "rtc_sync"
        if not opts.output:
            opts.output = opts.model.parent / (
                opts.protocol if opts.protocol in RTC_PROTOCOLS else "strict_eval"
            )
    if opts.protocol is None:
        opts.protocol = "strict25"
    if opts.protocol not in ("strict25", *RTC_PROTOCOLS):
        p.error(f"Unknown L9_EVAL_PROTOCOL={opts.protocol!r}")
    # Match the launch directory of the training callback, including manual runs.
    for key in ("check_bundle", "output", "openlambda_root"):
        if getattr(opts, key):
            setattr(opts, key, getattr(opts, key).resolve())
    os.chdir(ROOT)
    run(opts)


if __name__ == "__main__":
    dispatch = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    dispatch.add_argument("--protocol", default=os.getenv("L9_EVAL_PROTOCOL"))
    selection, rest = dispatch.parse_known_args()
    if selection.protocol == "legacy15":
        # Existing training callbacks always invoke this filename. Explicit
        # opt-in also allows a two-source 30k baseline to run under strict25.
        import runpy
        import sys

        sys.argv[1:] = rest

        runpy.run_path(
            str(Path(__file__).with_name("eval_l9_checkpoint_legacy.py")),
            run_name="__main__",
        )
    else:
        main()
