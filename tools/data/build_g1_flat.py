"""Build a flat-ground G1 training library of relative links to retained NPZ clips.

The default checks the official BONES-SEED 10k clips and keeps the other sources.
Use --scope all to apply the same terrain check to every clip. Keep the source
library alongside the output when moving them. See flat_manifest.json in the
output for per-clip decisions and the terrain checker's supporting evidence.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "flat_manifest.json"


def source_name(clip: str, bones: set[str], kneel: set[str]) -> str:
    if clip in bones:
        return "bones"
    if clip in kneel:
        return "kneel_crawl"
    if clip.startswith("kf_"):
        return "kungfu"
    if clip.startswith("xtreme_"):
        return "xtreme"
    if re.fullmatch(r".+_subject[1-5]", clip):
        return "lafan"
    return "other"


def inventory(source: Path) -> tuple[list[Path], str]:
    files = sorted(source.glob("*.npz"))
    if not files:
        raise ValueError(f"No NPZ clips in {source}")
    digest = hashlib.sha256()
    for path in files:
        stat = path.stat()
        digest.update(os.fsencode(path.name) + b"\0")
        digest.update(f"{stat.st_size} {stat.st_mtime_ns}\n".encode())
    return files, digest.hexdigest()


def counts(records: list[dict]) -> dict:
    summary = dict(input=len(records), checked=0, kept=0, support_required=0, check_failed=0)
    for record in records:
        summary["checked"] += int(record["checked"])
        summary[record["decision"]] += 1
    return summary


def group_counts(records: list[dict]) -> dict:
    groups = sorted({record["source"] for record in records})
    return {group: counts([r for r in records if r["source"] == group]) for group in groups}


def check_output(output: Path, source: Path, config: dict, files: list[Path]) -> dict:
    """Reuse an exact completed build. Never update a directory in place."""
    receipt = output / MANIFEST
    if output.is_symlink() or not receipt.is_file():
        raise ValueError(f"Output already exists without a usable {MANIFEST}: {output}")
    try:
        manifest = json.loads(receipt.read_text(encoding="utf-8"))
        clips = manifest["clips"]
        if not isinstance(clips, dict):
            raise ValueError("expected a map of clip names to decisions")
        records = list(clips.values())
        for record in records:
            if (not isinstance(record["source"], str) or not isinstance(record["checked"], bool)
                    or record["decision"] not in ("kept", "support_required", "check_failed")):
                raise ValueError("invalid per-clip decision")
        if counts(records) != manifest["summary"] or group_counts(records) != manifest["by_source"]:
            raise ValueError("inconsistent clip counts")
        recorded_config = manifest["config"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid manifest {receipt}: {exc}") from exc
    if recorded_config != config or set(clips) != {p.name for p in files}:
        raise ValueError(f"Existing {output} has different inputs, scope or checker. Choose a new --out.")
    kept = {name for name, record in clips.items() if record["decision"] == "kept"}
    if {p.name for p in output.glob("*.npz")} != kept or any(output.glob("*.csv")):
        raise ValueError(f"Training files in {output} differ from its manifest. Choose a new --out.")
    for name in kept:
        link = output / name
        if not link.is_symlink() or link.readlink() != Path(os.path.relpath(source / name, output)):
            raise ValueError(f"Unexpected clip link: {link}")
    return manifest


def build(source: Path, output: Path, scope: str, workers: int) -> dict:
    from partymimic import terrain_infer
    from partymimic.robot import get_robot

    if source == output or source in output.parents or output in source.parents:
        raise ValueError("--src and --out must be separate directories outside each other")
    if list(source.glob("*.csv")):
        raise ValueError(f"Use the NPZ library as --src. The G1 loader prefers CSV files present in {source}.")
    files, signature = inventory(source)
    bones_file = ROOT / "manifests/bones_seed_div10k.txt"
    bones = {Path(line).stem for line in bones_file.read_text().splitlines() if line.strip()}
    kneel = {p.stem for p in (ROOT / "assets/motions/kneel_crawl/g1").glob("*.npz")}
    groups = {p.name: source_name(p.stem, bones, kneel) for p in files}
    model = Path(get_robot("g1mj").mjcf_path)
    config = {
        "schema": 1, "robot": "g1mj", "scope": scope, "source": os.path.relpath(source, output),
        "source_name_size_mtime_sha256": signature,
        "bones_manifest_sha256": hashlib.sha256(bones_file.read_bytes()).hexdigest(),
        "checker_sha256": hashlib.sha256(Path(terrain_infer.__file__).read_bytes()).hexdigest(),
        "model_xml_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "mujoco": version("mujoco"), "mjlab": version("mjlab"),
    }
    if output.exists() or output.is_symlink():
        return check_output(output, source, config, files)

    clips = {p.name: {"source": groups[p.name], "checked": False, "decision": "kept"} for p in files}
    selected = [str(p) for p in files if scope == "all" or groups[p.name] == "bones"]
    print(f"Checking {len(selected)} of {len(files)} clips with g1mj (scope={scope})", flush=True)
    if selected:
        # Call the same per-clip classifier as --terrain. Its top-level build()
        # also moves files and writes terrain.json into the input directory.
        with ProcessPoolExecutor(max_workers=workers, initializer=terrain_infer._init,
                                 initargs=("g1mj", str(source))) as pool:
            for name, evidence in pool.map(terrain_infer.one, selected, chunksize=16):
                record = clips[name + ".npz"]
                record["checked"] = True
                if evidence is not None:
                    record["decision"] = "support_required" if evidence["ok"] else "check_failed"
                    record["terrain_check"] = evidence
    if inventory(source)[1] != signature:
        raise ValueError("Source files changed during the terrain check. Retry with a stable source library.")
    summary = counts(list(clips.values()))
    if summary["kept"] == 0:
        raise ValueError("The terrain check retained zero clips")
    by_source = group_counts(list(clips.values()))
    manifest = {"config": config, "summary": summary, "by_source": by_source, "clips": clips}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as tmp:
        stage = Path(tmp)
        for name, record in clips.items():
            if record["decision"] == "kept":
                (stage / name).symlink_to(os.path.relpath(source / name, output))
        (stage / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            stage.rename(output)
        except OSError:
            if not output.exists():
                raise
            return check_output(output, source, config, files)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=ROOT / "data/motions/g1_mix_lean", help="source G1 NPZ library")
    parser.add_argument("--scope", choices=("bones", "all"), default="bones",
                        help="check only the BONES-SEED 10k subset (default) or all input clips")
    parser.add_argument("--out", type=Path, help="output directory (default: g1_mix_flat_<scope> next to --src)")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8), help="CPU checker processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    source = args.src.resolve()
    target = args.out or source.with_name(f"g1_mix_flat_{args.scope}")
    output = target.parent.resolve() / target.name
    try:
        manifest = build(source, output, args.scope, args.workers)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps({"output": str(output), "summary": manifest["summary"], "by_source": manifest["by_source"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
