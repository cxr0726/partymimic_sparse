"""Ship the appended episodes and metadata of a verified L-9 recovery bundle.

The ZIP is a flat overlay. On the destination, copy the base to a fresh directory
named after the new bundle, extract there and verify all files, including old media.

    test ! -e "$bundle" &&
    cp -a --reflink=auto "$base" "$bundle" &&
    unzip -oq "$delta" -d "$bundle" &&
    (cd "$bundle" && sha256sum --check --quiet SHA256SUMS)

Do not hardlink the metadata. Extraction replaces the copied metadata files.
"""

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

SUMS = "SHA256SUMS"


def _sha256(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def _digest(path):
    with path.open("rb") as stream:
        return _sha256(stream)


def _inventory(root):
    files = {}
    for path in root.rglob("*"):
        key = path.relative_to(root).as_posix()
        if path.is_symlink() or any(c in key for c in "\n\r\\"):
            raise ValueError(f"Unsafe bundle entry: {key!r}")
        if path.is_file() and key != SUMS:
            files[key] = path

    meta = json.loads(files["train/l9_recovery.json"].read_text())
    split = json.loads(files["manifest.json"].read_text())["datasets"]["l9_recovery"]
    info = json.loads(files["meta/info.json"].read_text())
    rows = meta["datalist"]
    n = len(rows)
    if (
        not n
        or meta["episode_count"] != n
        or info["total_episodes"] != n
        or meta["root_path"] != root.name
        or split["train"] != list(range(n))
        or split["validation"]
        or len({r["case"] for r in rows}) != n
        or len({json.dumps(r["layout"], sort_keys=True) for r in rows}) != n
    ):
        raise ValueError(f"Invalid recovery identities, counts or split in {root}")

    payloads = {}
    for i, row in enumerate(rows):
        if row["episode_index"] != i:
            raise ValueError(f"Unexpected episode index at {i} in {root}")
        for field, suffix in (("data_path", ".parquet"), ("video_path", ".mp4")):
            key = meta[field].format(
                episode_index=i,
                episode_chunk=i // meta["chunks_size"],
                video_key=meta["video_key"],
            )
            if key not in files or key in payloads or not key.endswith(suffix):
                raise ValueError(f"Invalid {field} for episode {i}: {key}")
            payloads[key] = i
    actual = {k for k in files if k.endswith((".mp4", ".parquet"))}
    if set(payloads) != actual:
        raise ValueError(f"Unindexed media or Parquet: {actual - set(payloads)}")
    # Training masks and weighted start lists may evolve, but the rollout cannot.
    provenance = [
        (r["case"], r["length"], r["layout"], r["source_trajectory_sha256"])
        for r in rows
    ]
    return files, payloads, provenance


def _archive(path, delta, hashes):
    sums = "".join(f"{h}  {k}\n" for k, h in hashes.items()).encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for key, src in delta.items():
            codec = (
                zipfile.ZIP_STORED
                if key.endswith((".mp4", ".parquet"))
                else zipfile.ZIP_DEFLATED
            )
            z.write(src, key, compress_type=codec)
        z.writestr(SUMS, sums)
    with zipfile.ZipFile(path) as z:
        if z.namelist() != [*delta, SUMS] or z.read(SUMS) != sums:
            raise ValueError("Unexpected archive inventory")
        for key in delta:
            with z.open(key) as stream:
                if _sha256(stream) != hashes[key]:
                    raise ValueError(f"Archive round-trip mismatch: {key}")


def pack_delta(base: Path, bundle: Path, out: Path):
    """Verify the immutable prefix and publish a ZIP without overwriting files."""
    if out.exists():
        raise FileExistsError(out)
    if any(out.resolve().is_relative_to(p.resolve()) for p in (base, bundle)):
        raise ValueError("Choose an output outside both bundle directories")
    old, reused, old_rows = _inventory(base)
    new, payloads, new_rows = _inventory(bundle)
    n = len(old_rows)
    if len(new_rows) <= n:
        raise ValueError("Expected an append-only extension with new episodes")
    if old_rows != new_rows[:n] or reused != {
        k: i for k, i in payloads.items() if i < n
    }:
        raise ValueError("Old episode identities, indices or paths changed")
    if old.keys() - new.keys():
        raise ValueError(
            f"Old files would survive the update: {old.keys() - new.keys()}"
        )

    hashes = {key: _digest(new[key]) for key in sorted(new)}
    for key in reused:
        if _digest(old[key]) != hashes[key]:
            raise ValueError(f"Old payload changed: {key}")
    delta = {key: new[key] for key in hashes if key not in reused}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        temp = Path(folder) / out.name
        _archive(temp, delta, hashes)
        os.link(temp, out)  # Atomic, no replacement if a concurrent run finished.
    return {
        "base_episodes": n,
        "added_episodes": len(new_rows) - n,
        "total_episodes": len(new_rows),
        "verified_files": len(hashes),
        "archive": str(out),
        "bytes": out.stat().st_size,
        "sha256": _digest(out),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(pack_delta(args.base, args.bundle, args.out), indent=2))


if __name__ == "__main__":
    main()
