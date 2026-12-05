"""Collect a bounded batch of physical A-3 rollouts from static skill JSONs."""

import argparse
import hashlib
import json
from pathlib import Path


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
):
    if not 1 <= target <= max_attempts or seed < 0 or rounds not in range(4):
        raise ValueError(
            "Require 1 <= target <= max_attempts, a nonnegative seed and 0–3 rollback rounds"
        )
    if not skills:
        raise ValueError("At least one static skill JSON is required")
    if planner == "legacy" and release_mode == "settled":
        raise ValueError(
            "Settled release requires a planner with whole-body FK witnesses"
        )
    from .collector import collect

    sources, definitions = [], []
    for path in skills:
        content = path.read_bytes()
        definitions.append(json.loads(content))
        sources.append(
            {"name": path.name, "sha256": hashlib.sha256(content).hexdigest()}
        )
    manifest = {
        "status": "running",
        "target": target,
        "max_attempts": max_attempts,
        "first_seed": seed,
        "rollback_rounds": rounds,
        "planner": planner,
        "release_mode": release_mode,
        "save_trajectory": save_trajectory,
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
        entry = {
            "index": i,
            "seed": seed + i,
            "skill_index": source,
            "status": "running",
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
                seed=seed + i,
                rounds=rounds,
                planner=planner,
                release_mode=release_mode,
                save_trajectory=save_trajectory,
            )
            entry["report"] = (directory / "report.json").relative_to(out).as_posix()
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
    args = parser.parse_args()
    manifest = run_batch(**vars(args))
    print(
        f"{manifest['status']}: accepted {manifest['accepted']} of {manifest['attempted']} "
        f"attempts; index at {args.out / 'manifest.json'}"
    )
    raise SystemExit(0 if manifest["status"] == "target_reached" else 2)


if __name__ == "__main__":
    main()
