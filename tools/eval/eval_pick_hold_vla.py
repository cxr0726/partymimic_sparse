"""Evaluate a saved Pick-and-Hold checkpoint online or check the 50 cold-start scenes."""

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import mujoco as mj

from partymimic.evokeypoint.l9.vla_eval import Lambda0Sparse5Client
from partymimic.evokeypoint.pick_hold.checkpoint_eval import (
    preflight,
    rollout,
    summarize,
)
from partymimic.evokeypoint.pick_hold.entries import (
    DATASET,
    PANEL,
    digest,
    load_panel,
    read,
    require,
)
from tools.eval.eval_t2_vla import save
from tools.eval.package_pick_hold_assets import FILES
from tools.pick_hold_render.online import OnlineRenderer


def use_runtime(runtime):
    binaries = runtime / "tools/deploy/pick_hold_480/runtime"
    if (binaries / "node").is_file():
        os.environ["PATH"] = str(binaries) + os.pathsep + os.environ["PATH"]
    chrome = binaries / "chrome/chrome-headless-shell"
    if chrome.is_file():
        os.environ.setdefault("CHROME_BIN", str(chrome))


def inputs(args, cases, stats, onnx, info):
    state = read(args.model / "state.json")
    require(
        state["num_actions"] == 50
        and args.model.name == f"ckpt-{state['global_step']}"
        and state["state_conditioning_mode"] == "discrete_vlm"
        and state["state_discrete_bins"] == 256
        and state["use_proprio"]
        and state.get("rtc_max_delay", 0) == 0,
        "Expected a non-RTC discrete Sparse5 checkpoint",
    )
    weights = sorted(args.model.glob("model*.safetensors"))
    require(weights, f"No published weights at {args.model}")
    src = ROOT / "src/partymimic/evokeypoint"
    render = ROOT / "tools/pick_hold_render"
    code = [
        Path(__file__).resolve(),
        *sorted((src / "pick_hold").glob("*.py")),
        *sorted((src / "l9/strict_eval").glob("*.py")),
        src / "l9/vla_eval.py",
        src / "t2/checkpoint_eval.py",
        src / "controller.py",
        src / "scene.py",
        src / "t2/scene.py",
        src / "l9/scene.py",
        render / "online.py",
        render / "online.mjs",
        render / "scene.mjs",
        render / "package-lock.json",
    ]
    return {
        "task": DATASET,
        "direct_vla_from_reset": True,
        "protocol": args.protocol,
        "ode_steps": 10,
        "max_steps": args.max_steps,
        "device": args.device,
        "mujoco": mj.__version__,
        "camera": info,
        "cases": [c["case"] for c in cases],
        "panel": digest(PANEL),
        "stats": digest(stats),
        "weights": {p.name: digest(p) for p in weights},
        "config": digest(args.model / "config.json"),
        "state": digest(args.model / "state.json"),
        "code": {str(p.relative_to(ROOT)): digest(p) for p in code},
        "assets": {str(p): digest(ROOT / p) for p in FILES if p.parts[0] == "data"},
        "worker": digest(args.openlambda_root / "scripts/sparse5_eval_worker.py"),
        "controller": digest(onnx),
        "yaml": digest(onnx.with_suffix(".yaml")),
    }


def evaluate(args, cases, stats, onnx, renderer):
    out = args.output / args.model.name
    out.mkdir(parents=True, exist_ok=True)
    with (args.output / "eval.log").open("a", buffering=1) as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def emit(message):
            print(message, file=log, flush=True)
            print(message, flush=True)

        # Resolve auto selection and browser version before reusing prior results.
        camera = preflight(args.data_root, onnx, cases[:1], renderer)["renderer"]
        pinned = inputs(args, cases, stats, onnx, camera)
        path = out / "inputs.json"
        if path.exists():
            require(
                read(path) == pinned,
                "Evaluation inputs changed. Use a separate --output",
            )
        else:
            require(
                not any(out.glob("*.json")),
                "Found evaluation results without inputs.json",
            )
            save(path, pinned)
        results = {}
        for case in cases:
            key = case["case"]
            target = out / (key + ".json")
            if target.is_file():
                row = read(target)
                require(
                    row["case"] == key
                    and row["split"] == "eval"
                    and row["policy_start_tick"] == 0
                    and row["seed_base"] == case["seed_base"],
                    f"Invalid cached result {key}",
                )
                results[key] = row
        emit(f"{out.name} Pick-and-Hold strict25 | {len(results)}/{len(cases)} cached")
        if len(results) < len(cases):
            meta = read(stats)
            with Lambda0Sparse5Client(
                openlambda_root=args.openlambda_root,
                model=args.model,
                stats=stats,
                dataset_name=DATASET,
                device=args.device,
                ode_steps=10,
                require_fast_linear_attention=True,
            ) as client:
                info = client.info
                require(
                    not info["mock"]
                    and digest(Path(info["stats"])) == pinned["stats"]
                    and Path(info["model"]).resolve() == args.model
                    and info["proprio_dim"] == 46
                    and info["action_dim"] == 53
                    and not info["rtc"],
                    "Unexpected policy or statistics",
                )
                save(out / "worker.json", info)
                for case in cases:
                    key = case["case"]
                    if key not in results:
                        row = rollout(
                            args.data_root,
                            onnx,
                            case,
                            renderer,
                            client,
                            meta,
                            args.max_steps,
                        )
                        save(out / (key + ".json"), row)
                        results[key] = row
                        emit(
                            f"{out.name} {len(results)}/{len(cases)} {key} {row['reason']} after {row['steps']} ticks"
                        )
        groups = summarize(list(results.values()))
        save(
            out / "summary.json",
            {"checkpoint": out.name, "protocol": args.protocol, "groups": groups},
        )
        emit(f"{out.name} val | {groups['val']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--openlambda-root", required=True, type=Path)
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=Path(os.environ.get("PICK_HOLD_RUNTIME_ROOT", ROOT)),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-bundle", type=Path)
    mode.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", choices=["strict25"], default="strict25")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--renderer",
        choices=["auto", "swiftshader", "nvidia", "nvidia-gl"],
        default=os.environ.get("PICK_HOLD_RENDERER", "swiftshader"),
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="0 selects all 50 evaluation cases"
    )
    parser.add_argument("--max-steps", type=int, default=650)
    args = parser.parse_args()
    if (
        not 0 <= args.limit <= 50
        or args.max_steps < 1
        or (args.model and not args.output)
    ):
        parser.error(
            "Expected a positive horizon, limit in [0,50], and --output for --model"
        )
    if args.model:
        args.model = args.model.resolve()
    bundle = args.check_bundle or args.model / "data_bundle"
    cases, stats = load_panel(args.data_root, bundle)
    cases = cases[: args.limit or None]
    use_runtime(args.runtime_root.resolve())
    onnx = args.runtime_root / "results/humano_a3/sparse5.onnx"
    with OnlineRenderer(backend=args.renderer) as renderer:
        if args.check_bundle:
            print(json.dumps(preflight(args.data_root, onnx, cases, renderer)))
        else:
            evaluate(args, cases, stats, onnx, renderer)


if __name__ == "__main__":
    main()
