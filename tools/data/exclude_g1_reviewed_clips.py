"""Create a G1 training library without the four reviewed flat-ground failures.

Reuse the screened library's decisions and link directly to the retained NPZs.
The output is a separate directory that can be used as --motion_dir.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


MANIFEST = "flat_manifest.json"
EXCLUDED = (
    "kf_ground_staff_770_p0.npz",
    "kf_jump_flip_280.npz",
    "kf_jump_training_1647.npz",
    "ladder_climbing_stepdown_R_102__A301.npz",
)


def counts(clips: list[dict]) -> dict:
    by_decision = Counter(clip["decision"] for clip in clips)
    return {
        "input": len(clips), "checked": sum(clip["checked"] for clip in clips),
        **{key: by_decision[key] for key in ("kept", "support_required", "check_failed", "manual_excluded")},
    }


def build(source: Path, output: Path) -> dict:
    if source == output:
        raise ValueError("Choose a separate --out directory for the reduced library")
    original_bytes = (source / MANIFEST).read_bytes()
    manifest = json.loads(original_bytes)
    clips = manifest["clips"]
    source_clips = {p.name: p for p in source.glob("*.npz")}
    kept = {name for name, clip in clips.items() if clip["decision"] == "kept"}
    if kept != source_clips.keys() or len(kept) != manifest["summary"]["kept"] or any(source.glob("*.csv")):
        raise ValueError(f"Training files in {source} differ from its {MANIFEST}")
    missing = set(EXCLUDED) - kept
    if missing:
        raise ValueError(f"The source must contain all four reviewed clips. Missing: {', '.join(sorted(missing))}")
    for name in EXCLUDED:
        clips[name]["decision"] = "manual_excluded"
    targets = {}
    for name in sorted(kept - set(EXCLUDED)):
        path = source_clips[name].resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Expected an NPZ file: {path}")
        targets[name] = Path(os.path.relpath(path, output))

    config = manifest["config"]
    config["source"] = os.path.relpath((source / config["source"]).resolve(), output)
    config["screened_manifest_sha256"] = hashlib.sha256(original_bytes).hexdigest()
    config["manual_exclusions"] = list(EXCLUDED)
    manifest["summary"] = counts(list(clips.values()))
    groups = sorted({clip["source"] for clip in clips.values()})
    manifest["by_source"] = {
        group: counts([clip for clip in clips.values() if clip["source"] == group]) for group in groups
    }

    if not output.exists() and not output.is_symlink():
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as tmp:
            stage = Path(tmp)
            for name, target in targets.items():
                (stage / name).symlink_to(target)
            (stage / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            try:
                stage.rename(output)
            except OSError:
                if not output.exists():
                    raise
            else:
                return manifest

    receipt = output / MANIFEST
    if output.is_symlink() or not receipt.is_file() or json.loads(receipt.read_bytes()) != manifest:
        raise ValueError(f"Existing {output} has a different manifest. Choose a new --out.")
    if {p.name for p in output.glob("*.npz")} != targets.keys() or any(output.glob("*.csv")):
        raise ValueError(f"Training files in {output} differ from its {MANIFEST}")
    for name, target in targets.items():
        link = output / name
        if not link.is_symlink() or link.readlink() != target:
            raise ValueError(f"Unexpected clip link: {link}")
    return manifest


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=root / "data/motions/g1_mix_flat_bones")
    parser.add_argument("--out", type=Path, help="defaults to <src>_minus4 next to --src")
    args = parser.parse_args()
    source = args.src.resolve()
    target = args.out or source.with_name(source.name + "_minus4")
    output = target.parent.resolve() / target.name
    try:
        result = build(source, output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps({"output": str(output), "summary": result["summary"], "excluded": EXCLUDED}, indent=2))


if __name__ == "__main__":
    main()
