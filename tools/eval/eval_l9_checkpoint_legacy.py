"""Legacy 50/15 L-9 closed-loop checkpoint evaluation, with resumable per-case logs."""

import argparse
import fcntl
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj

from partymimic.evokeypoint.controller import Sparse5Controller
from partymimic.evokeypoint.l9.checkpoint_eval import (
    make_panel,
    read,
    run_panel,
    save,
    sha256,
)
from partymimic.evokeypoint.l9.vla_eval import (
    Lambda0Sparse5Client,
    build_l9_scene_from_case,
    restore_p1a_start,
)

REPO = Path(__file__).resolve().parents[2]
RUNTIME = Path(os.environ.get("L9_RUNTIME_ROOT") or REPO).expanduser().resolve()


def preflight(panel, root, onnx):
    skill = read(root / "skills/episode_000002.json")
    # Exercise the actual renderer, model and both reset paths before a long training run.
    for item in panel:
        case = item["case"]
        scene, _ = build_l9_scene_from_case(skill, case, root)
        controller = Sparse5Controller(onnx, scene)
        if "p1a" in case:
            restore_p1a_start(scene, controller, case, root)
        with mj.Renderer(scene.model, 360, 640) as renderer:
            renderer.update_scene(scene.data, camera="ego")
            if not renderer.render().any():
                raise RuntimeError("Empty ego image")
    print(f"OK: {len(panel)} train cases, Sparse5, P1-A states, EGL 640x360")


def pin(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f"Evaluation inputs changed. Use a separate --output: {path}")
    save(path, data)


def evaluate(args, panel, stats, out, log):
    model = args.model
    state = read(model / "state.json")
    if state["rtc_max_delay"]:
        log("RTC checkpoint evaluated with P=0 (legacy15).")
    if (
        state["num_actions"] != 50
        or model.name != f"ckpt-{state['global_step']}"
    ):
        raise ValueError("Expected a completed 50-frame checkpoint")
    weights = sorted(model.glob("model*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No weights under {model}")
    if not (out / "panel.json").exists() and any(out.glob("ckpt-*/inputs.json")):
        raise ValueError("Found strict 50/25 results. Choose a separate legacy output.")
    pin(out / "panel.json", {"seed": args.seed, "episodes": panel})
    directory = out / model.name
    directory.mkdir(exist_ok=True)
    log(f"\n=== {model.name} train | seed={args.seed} | {len(panel)} cases | 50/15 ===")
    pin(
        directory / "inputs.json",
        {
            "weights": {p.name: sha256(p) for p in weights},
            "skill": sha256(args.data_root / "skills/episode_000002.json"),
            "stats": sha256(stats),
            "onnx": sha256(args.onnx),
            "yaml": sha256(args.onnx.with_suffix(".yaml")),
            "starts": {p.name: sha256(p) for p in starts(panel, args.data_root)},
        },
    )
    if (directory / "summary.json").exists():
        log(f"{model.name} already complete")
        return
    t0 = time.monotonic()
    with Lambda0Sparse5Client(
        openlambda_root=args.openlambda_root,
        model=model,
        stats=stats,
        device=args.device,
    ) as client:
        log(
            f"device={client.info['device']} fla={client.info['fla_fast_path']} stats={stats.name}"
        )
        run_panel(panel, directory, client, args.data_root, args.onnx, log)
    log(f"{model.name} complete in {time.monotonic() - t0:.1f}s")


def starts(panel, root):
    return [
        root / "p1a_starts" / (r["case"]["case"] + ".npz")
        for r in panel
        if r["group"] == "p1a"
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path)
    group.add_argument(
        "--check-bundle", type=Path, help="Preflight without training or loading a VLA"
    )
    p.add_argument(
        "--openlambda-root",
        type=Path,
        default=Path(os.environ.get("L9_OPENLAMBDA_ROOT", REPO.parent / "openlambda")),
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--data-root", type=Path, default=RUNTIME / "data/humano_l9")
    p.add_argument(
        "--onnx", type=Path, default=RUNTIME / "results/humano_a3/sparse5.onnx"
    )
    p.add_argument("--seed", type=int, default=297)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="One episode from each group in a separate directory",
    )
    args = p.parse_args()
    if args.model:
        args.model = args.model.resolve()
    bundle = args.check_bundle or (args.model / "data_bundle")
    panel, stats = make_panel(
        bundle, REPO / "manifests/humano_l9_ep2_vla100_candidates.json", args.seed
    )
    if args.check_bundle:
        preflight(panel, args.data_root, args.onnx)
        return
    out = args.output or (args.model.parent / "vla_eval")
    if args.smoke:
        panel = [panel[0], next(item for item in panel if item["group"] == "p1a")]
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "eval.log").open("a", buffering=1, encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def log(line):
            print(line, flush=True)
            print(line, file=stream, flush=True)

        try:
            evaluate(args, panel, stats, out, log)
        except Exception as exc:
            log(f"ERROR {args.model.name}: {exc}")
            raise


if __name__ == "__main__":
    main()
