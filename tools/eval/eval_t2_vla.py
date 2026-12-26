"""Closed-loop T2 checkpoint evaluation, runnable inside or outside Lambda0 training."""

import argparse
import fcntl
import hashlib
import json
import os
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.controller import Sparse5Controller
from partymimic.evokeypoint.l9.strict_eval.rtc_eval import (
    RTC_PROTOCOLS,
    add_rtc_options,
    check_worker,
    resolve_rtc,
    rtc_manifest,
    summarize_rtc,
)
from partymimic.evokeypoint.l9.vla_eval import (
    Lambda0Sparse5Client,
    extract_live_proprio46,
)
from partymimic.evokeypoint.l9.vla_export import EGO_HEIGHT, EGO_WIDTH
from partymimic.evokeypoint.t2 import DEFAULT_ONNX
from partymimic.evokeypoint.t2.checkpoint_eval import (
    PROTOCOLS,
    progress,
    reset_case,
    rollout,
    summarize,
)
from partymimic.evokeypoint.t2.eval_layouts import (
    DATASET,
    DEFAULT_MANIFEST,
    load_eval_cases,
)
from partymimic.evokeypoint.t2.scene import T2Scene

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inputs(args, cases, stats, onnx, rtc=None):
    state = load(args.model / "state.json")
    if (
        state["num_actions"] != 50
        or args.model.name != f"ckpt-{state['global_step']}"
        or state["state_conditioning_mode"] != "discrete_vlm"
        or state["state_discrete_bins"] != 256
    ):
        raise ValueError("Expected a published, discrete 50-frame checkpoint")
    weights = sorted(args.model.glob("model*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No published model weights at {args.model}")
    return {
        "task": DATASET,
        "teacher": False,
        "protocol": args.protocol,
        "ode_steps": 10 if rtc is None else rtc.ode_steps,
        **rtc_manifest(rtc, state, args.openlambda_root),
        "max_steps": args.max_steps,
        "device": args.device,
        "mujoco": mj.__version__,
        "cases": [c["case"] for c in cases],
        "panel": digest(args.manifest),
        "stats": digest(stats),
        "weights": {p.name: digest(p) for p in weights},
        "config": digest(args.model / "config.json"),
        "evaluator": digest(Path(__file__)),
        "task_code": {
            p.name: digest(p)
            for p in sorted((ROOT / "src/partymimic/evokeypoint/t2").glob("*.py"))
        },
        "worker": digest(args.openlambda_root / "scripts/sparse5_eval_worker.py"),
        "controller": digest(onnx),
        "yaml": digest(onnx.with_suffix(".yaml")),
    }


def print_groups(checkpoint, groups, emit):
    for split, values in groups.items():
        n = values["count"]
        emit(
            f"{checkpoint} {split}{n} autonomous "
            f"{values['success']}/{n} ({values['success_rate']:.2%})"
        )


def report_only(directory):
    """Format a completed evaluation, including pre-upgrade T2 JSON, read-only."""
    pinned = load(directory / "inputs.json")
    if pinned["task"] != DATASET or pinned["teacher"]:
        raise ValueError("Expected an autonomous T2 evaluation")
    rows = []
    for case in pinned["cases"]:
        if Path(case).name != case:
            raise ValueError("Invalid T2 case name")
        row = load(directory / (case + ".json"))
        if row["case"] != case:
            raise ValueError(f"Incorrect cached case {case}")
        rows.append(row)
    groups = summarize(rows)
    for index, row in enumerate(rows, 1):
        print(
            progress(
                directory.name, index, len(rows), groups[row["split"]]["count"], row
            )
        )
    print_groups(directory.name, groups, print)


def run(args):
    rtc = resolve_rtc(args)
    bundle = args.check_bundle or args.model / "data_bundle"
    cases = load_eval_cases(
        args.manifest, groups=args.groups, limit=args.limit or None, bundle=bundle
    )
    stats = bundle / "stats" / f"{DATASET}.json"
    meta = load(stats)
    if (
        meta["dataset_name"],
        meta["action_space"],
        meta["coordinate_contract"],
        meta["normalization_contract"],
    ) != (
        DATASET,
        "robot_partymimic_sparse5",
        "sparse5_chunk_xy_quotient_v1",
        "quantile_q01_q99_v1",
    ):
        raise ValueError("Unexpected T2 normalization contract")
    runtime = args.runtime_root.expanduser().resolve()
    huscale = runtime / "data/huscale/release-08b3c35"
    humano = runtime / "data/humano_l9"
    onnx = runtime / DEFAULT_ONNX
    print(f"T2 assets: scene={huscale} hands={humano} controller={onnx}", flush=True)
    scene = T2Scene(
        anchors=cases[0]["anchors"],
        asset_dir=humano,
        huscale_dir=huscale,
    )
    controller = Sparse5Controller(onnx, scene)
    with mj.Renderer(scene.model, EGO_HEIGHT, EGO_WIDTH) as renderer:
        if args.check_bundle:
            for case in cases:
                reset_case(scene, controller, case)
                renderer.update_scene(scene.data, camera="ego")
                obs = extract_live_proprio46(scene)
                if (
                    obs.shape != (46,)
                    or not np.isfinite(obs).all()
                    or not renderer.render().any()
                ):
                    raise ValueError(f"Invalid initial observation for {case['case']}")
            print(
                f"Ready: T2 {args.protocol}, {len(cases)} resets, RGB + proprio, Sparse5 ONNX"
            )
            return
        out = args.output / args.model.name
        out.mkdir(parents=True, exist_ok=True)
        with (args.output / "eval.log").open("a", buffering=1) as log:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def emit(message):
                print(message, file=log, flush=True)
                print(message, flush=True)

            pinned = inputs(args, cases, stats, onnx, rtc)
            path = out / "inputs.json"
            if path.exists() and load(path) != pinned:
                raise ValueError(
                    "T2 evaluation inputs changed. Choose a separate --output."
                )
            if not path.exists() and any(out.glob("*.json")):
                raise ValueError("Existing T2 results have no input manifest")
            save(path, pinned)
            results = {}
            for case in cases:
                result = out / (case["case"] + ".json")
                if result.is_file():
                    row = load(result)
                    if row["case"] != case["case"] or row["split"] != case["split"]:
                        raise ValueError(f"Incorrect cached case {result}")
                    results[row["case"]] = row
            counts = Counter(case["split"] for case in cases)
            emit(f"{out.name} T2 {args.protocol} | {len(results)}/{len(cases)} cached")
            session = nullcontext()
            if len(results) < len(cases):
                session = Lambda0Sparse5Client(
                    openlambda_root=args.openlambda_root,
                    model=args.model,
                    stats=stats,
                    dataset_name=DATASET,
                    device=args.device,
                    ode_steps=rtc.ode_steps if rtc else 10,
                    require_fast_linear_attention=True,
                )
            with session as client:
                if client is not None:
                    if (
                        client.info["mock"]
                        or digest(Path(client.info["stats"])) != pinned["stats"]
                    ):
                        raise ValueError("Unexpected T2 policy or statistics")
                    check_worker(client.info, pinned)
                    save(out / "worker.json", client.info)
                for index, case in enumerate(cases, 1):
                    key = case["case"]
                    if key not in results:
                        row = rollout(
                            scene,
                            controller,
                            renderer,
                            client,
                            case,
                            args.max_steps,
                            args.protocol,
                            action_stats=meta["action"],
                            rtc=rtc,
                        )
                        save(out / (key + ".json"), row)
                        results[key] = row
                    emit(
                        progress(
                            out.name,
                            index,
                            len(cases),
                            counts[case["split"]],
                            results[key],
                        )
                    )
            rows = [results[c["case"]] for c in cases]
            summary = {
                "checkpoint": out.name,
                "protocol": args.protocol,
                "teacher": False,
                "max_steps": args.max_steps,
                "groups": summarize(rows),
                "rollout_seconds": round(sum(r["elapsed_s"] for r in rows), 3),
            }
            if rtc:
                summary.update(rtc=pinned["rtc"], rtc_audit=summarize_rtc(rows))
            save(out / "summary.json", summary)
            print_groups(out.name, summary["groups"], emit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--check-bundle", type=Path)
    source.add_argument(
        "--report-only",
        type=Path,
        metavar="EVAL_CKPT_DIR",
        help="Print completed T2 per-case JSON in L9 format without loading weights or writing files",
    )
    parser.add_argument("--output", type=Path)
    project = ROOT.parent / "lambda_sparse"
    parser.add_argument(
        "--openlambda-root",
        type=Path,
        default=os.getenv("T2_OPENLAMBDA_ROOT")
        or (project if project.is_dir() else ROOT.parent / "openlambda"),
    )
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=os.getenv("T2_RUNTIME_ROOT") or ROOT,
        help="Root containing data/ and results/ (default: this PartyMimic checkout)",
    )
    parser.add_argument(
        "--manifest", type=Path, default=os.getenv("T2_MANIFEST", DEFAULT_MANIFEST)
    )
    parser.add_argument("--groups", default=os.getenv("T2_GROUPS", "val,train"))
    parser.add_argument(
        "--limit",
        type=int,
        default=os.getenv("T2_EVAL_LIMIT", "12"),
        help="Per group, 0 for all",
    )
    parser.add_argument(
        "--max-steps", type=int, default=os.getenv("T2_EVAL_MAX_STEPS", "1600")
    )
    parser.add_argument(
        "--protocol",
        choices=PROTOCOLS,
        default=os.getenv("T2_EVAL_PROTOCOL"),
    )
    add_rtc_options(parser, "T2")
    parser.add_argument("--device", default=os.getenv("T2_EVAL_DEVICE", "cuda:0"))
    args = parser.parse_args()
    if args.report_only:
        report_only(args.report_only)
        return
    if args.device == "cuda":
        args.device = "cuda:0"
    if args.model and not (
        args.device.startswith("cuda:") and args.device[5:].isdigit()
    ):
        parser.error(
            "T2 uses the deployed CUDA VLA worker. Specify --device cuda:0 or another visible CUDA device."
        )
    if args.protocol is None:
        args.protocol = (
            "rtc_sync" if args.model and load(args.model / "state.json")["rtc_max_delay"]
            else "strict25"
        )
    if args.model:
        args.model = args.model.resolve()
        if args.protocol not in RTC_PROTOCOLS and load(args.model / "state.json")["rtc_max_delay"]:
            print(f"RTC checkpoint evaluated with P=0 ({args.protocol}).")
        args.output = args.output or args.model.parent / (
            args.protocol if args.protocol in RTC_PROTOCOLS else "vla_eval"
        )
    if args.limit < 0 or args.max_steps < 1 or args.protocol not in PROTOCOLS:
        parser.error(
            "Expected a nonnegative limit, positive horizon and known protocol"
        )
    run(args)


if __name__ == "__main__":
    main()
