"""Collect a bounded batch of physical A-3 rollouts from static skill JSONs."""

import argparse
import hashlib
import json
from pathlib import Path

from .layout import sample_layout


def save_manifest(path, manifest):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def run_batch(
    skills,
    onnx,
    assets,
    out,
    target,
    max_attempts,
    seed,
    rounds,
    planner="planar",
    release_mode="settled",
    save_trajectory=False,
    start_setback_range=None,
    table_height_range=None,
    video=False,
    spawn_stance=None,
    bin_xy=None,
    milk_depth_range=None,
    milk_lateral_range=None,
    layout_only=False,
):
    if not 1 <= target <= max_attempts or seed < 0 or rounds not in range(4):
        raise ValueError(
            "Require 1 <= target <= max_attempts, a nonnegative seed and 0–3 rollback rounds"
        )
    if not skills:
        raise ValueError("At least one static skill JSON is required")
    if (
        start_setback_range is not None
        or table_height_range is not None
        or spawn_stance is not None
    ) and planner != "planar":
        raise ValueError("Layout sampling requires the planar walking skill")
    layout_ranges = (
        start_setback_range,
        table_height_range,
        milk_depth_range,
        milk_lateral_range,
    )
    sample_layout(seed, *layout_ranges)
    if planner == "legacy" and release_mode == "settled":
        raise ValueError(
            "Settled release requires a planner with whole-body FK witnesses"
        )
    from .collector import collect

    sources, definitions = [], []
    for path in skills:
        content = path.read_bytes()
        skill = json.loads(content)
        if table_height_range is not None:
            thickness = skill["initial"]["scene"]["table_size"][2]
            if table_height_range[0] <= thickness:
                raise ValueError(
                    f"The sampled tabletop must stay above the floor for {path.name}"
                )
        definitions.append(skill)
        sources.append(
            {"name": path.name, "sha256": hashlib.sha256(content).hexdigest()}
        )
    manifest = {
        "status": "running",
        "target": target,
        "max_attempts": max_attempts,
        "first_seed": seed,
        "layout_only": layout_only,
        "rollback_rounds": rounds,
        "planner": planner,
        "release_mode": release_mode,
        "save_trajectory": save_trajectory,
        "video": video,
        "start_setback_range_m": start_setback_range,
        "table_height_range_m": table_height_range,
        "milk_depth_range_m": milk_depth_range,
        "milk_lateral_range_m": milk_lateral_range,
        "bin_xy_m": bin_xy,
        "spawn_stance": (
            {
                "file": str(spawn_stance),
                "sha256": hashlib.sha256(Path(spawn_stance).read_bytes()).hexdigest(),
            }
            if spawn_stance is not None
            else None
        ),
        "skills": sources,
        "onnx_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
        "attempted": 0,
        "accepted": 0,
        "rejected": 0,
        "errors": 0,
        "attempts": [],
        "trajectories": [],
    }
    out.mkdir(parents=True, exist_ok=False)
    index = out / "manifest.json"
    save_manifest(index, manifest)

    for i in range(max_attempts):
        source = i % len(definitions)
        directory = out / f"attempt_{i:06d}"
        layout_seed = seed + i
        augmentation_seed = None if layout_only else layout_seed
        layout = sample_layout(layout_seed, *layout_ranges)
        entry = {
            "index": i,
            "seed": layout_seed,
            "layout_seed": layout_seed,
            "augmentation_seed": augmentation_seed,
            "skill_index": source,
            "status": "running",
            "requested_layout": layout,
        }
        manifest["attempts"].append(entry)
        manifest["attempted"] += 1
        save_manifest(index, manifest)
        try:
            result = collect(
                definitions[source],
                onnx,
                assets,
                directory,
                seed=augmentation_seed,
                rounds=rounds,
                planner=planner,
                release_mode=release_mode,
                save_trajectory=save_trajectory,
                video=video,
                spawn_stance=spawn_stance,
                bin_xy=bin_xy,
                **layout,
            )
            entry["layout"] = result.get("layout")
            entry["report"] = (directory / "report.json").relative_to(out).as_posix()
            if video:
                entry["video"] = (directory / "replay.mp4").relative_to(out).as_posix()
            if result["accepted"]:
                if save_trajectory:
                    trajectory = directory / "clean.npz"
                    if not trajectory.is_file():
                        raise FileNotFoundError(
                            f"Collector accepted a rollout without {trajectory}"
                        )
                    manifest["trajectories"].append(
                        trajectory.relative_to(out).as_posix()
                    )
                entry["status"] = "accepted"
                manifest["accepted"] += 1
            else:
                entry["status"] = "rejected"
                entry["failed_replay_checks"] = [
                    k for k, ok in result["replay"]["checks"].items() if not ok
                ]
                certificate = result.get("reference_certificate")
                if certificate is not None and not certificate["passed"]:
                    entry["failed_reference_certificate"] = certificate
                entry["deterministic"] = result["deterministic"]
                manifest["rejected"] += 1
        except Exception as exc:
            entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
            manifest["errors"] += 1
            manifest["status"] = "error"
            save_manifest(index, manifest)
            raise
        if manifest["accepted"] == target:
            manifest["status"] = "target_reached"
        elif i + 1 == max_attempts:
            manifest["status"] = "attempt_limit"
        save_manifest(index, manifest)
        if manifest["status"] == "target_reached":
            break
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skills",
        nargs="+",
        type=Path,
        required=True,
        help="static skills in round-robin order",
    )
    parser.add_argument(
        "--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx")
    )
    parser.add_argument("--assets", type=Path, default=Path("data/humano_a3"))
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument(
        "--target",
        type=int,
        required=True,
        help="number of accepted physical rollouts",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        required=True,
        help="maximum total rollouts including rejections",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed of the first placement; increments per attempt",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        choices=range(4),
        default=3,
        help="maximum rollback corrections per attempt",
    )
    parser.add_argument(
        "--planner",
        choices=("legacy", "whole_body", "footsteps", "planar"),
        default="planar",
    )
    parser.add_argument(
        "--release-mode", choices=("verified", "recorded", "settled"), default="settled"
    )
    parser.add_argument(
        "--save-trajectory",
        action="store_true",
        help="export per-attempt NPZ data and index accepted trajectories (default: reports only)",
    )
    parser.add_argument(
        "--start-setback-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="sample extra outward spawn distance in metres",
    )
    parser.add_argument(
        "--table-height-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="sample absolute tabletop height in metres",
    )
    parser.add_argument(
        "--milk-depth-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="sample source-relative carton displacement along table +X in metres (deeper in A-3)",
    )
    parser.add_argument(
        "--layout-only",
        action="store_true",
        help="sample only the requested layout ranges, keeping motion timing, spawn jitter and other object jitter fixed",
    )
    parser.add_argument(
        "--milk-lateral-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="sample source-relative carton displacement along table +Y in metres (left in A-3); an unspecified carton axis stays at zero",
    )
    parser.add_argument(
        "--video", action="store_true", help="render each attempted rollout from memory"
    )
    parser.add_argument(
        "--spawn-stance",
        type=Path,
        help="use a common calibrated robot reset from this skill JSON",
    )
    parser.add_argument(
        "--bin-xy",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="use this world-space bin centre in metres for all attempts",
    )
    args = parser.parse_args()
    manifest = run_batch(**vars(args))
    print(
        f"{manifest['status']}: accepted {manifest['accepted']} of {manifest['attempted']} "
        f"attempts; index at {args.out / 'manifest.json'}"
    )
    raise SystemExit(0 if manifest["status"] == "target_reached" else 2)


if __name__ == "__main__":
    main()
