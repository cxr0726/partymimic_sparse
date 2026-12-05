"""Fetch 1–3 A-3 training episodes and their MuJoCo assets, using only HTTP ranges.

Run from the repository root. Uses the Python standard library. The source is
pinned so that episode addresses, schemas, assets and provenance stay together.
"""

import argparse
import json
import os
import struct
import tempfile
import time
import zipfile
import zlib
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REVISION = "9a5e0ab7c8d85c742c64693fc08838c996d3c750"
DATASET = "https://huggingface.co/datasets/Symbiosis-Robotics/HUMANO"
TASK = "G1WholebodyTableMilkToTrashCanTeleop"
TRAIN = f"train/advanced/{TASK}"
MILK = "Carton_Toy_3C923930_Milk/Carton_Toy_3C923930_Milk_1"
BIN = "dustbin/dustbin_011"
DEX = "robots/g1_sonic"
# The pinned upstream archives are ordinary ZIP32 files with no ZIP comment.
ARCHIVES = {
    f"data/advanced/{TASK}.zip": 177_959_619,
    "resources/rigid-objects.zip": 1_925_571_683,
    "resources/unitree-g1-urdf.zip": 186_894_848,
}


def read_range(url, start, end, total):
    """Require a matching partial response before reading any response body."""
    request = Request(
        f"{url}?a3_range={start}-{end}",
        headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{total}"
                ):
                    raise ValueError(
                        f"Server did not honor the requested range {start}-{end} of {url}"
                    )
                chunk = response.read()
                if len(chunk) != end - start + 1:
                    raise OSError("Incomplete HTTP range")
                return chunk
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        time.sleep(2**attempt)


def member_names(episode_ids):
    data = {
        f"{TRAIN}/meta/{name}"
        for name in ("info.json", "modality.json", "tasks.jsonl", "episodes.jsonl")
    }
    data.update(
        f"{TRAIN}/data/chunk-000/episode_{idx:06d}.parquet" for idx in episode_ids
    )
    robot = {f"{DEX}/g1_29dof_with_hand.xml"}
    for side in ("left", "right"):
        for link in (
            "palm",
            "thumb_0",
            "thumb_1",
            "thumb_2",
            "index_0",
            "index_1",
            "middle_0",
            "middle_1",
        ):
            robot.add(f"{DEX}/meshes/{side}_hand_{link}_link.STL")
    return data, robot


def local_matches(path, info):
    return (
        path.is_file()
        and path.stat().st_size == info.file_size
        and zlib.crc32(path.read_bytes()) == info.CRC
    )


def write_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(content)
            temp.flush()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def fetch_archive(archive, total, root, data, robot):
    url = f"{DATASET}/resolve/{REVISION}/{archive}"
    dest = root / "resources" if archive.startswith("resources/") else root
    # Supply zipfile with the central directory at its true offset in a sparse file.
    # For each selected contiguous run, fill its local headers and compressed data.
    # zipfile then performs its normal name, decompression, and CRC validation.
    footer = read_range(url, total - 22, total - 1, total)
    sig, disk, directory_disk, n_disk, n, size, offset, comment = struct.unpack(
        "<4s4H2LH", footer
    )
    if (sig, disk, directory_disk, n_disk, comment) != (
        b"PK\x05\x06",
        0,
        0,
        n,
        0,
    ) or offset + size + 22 != total:
        raise ValueError(f"Unexpected ZIP directory layout for {archive}")
    with tempfile.TemporaryFile() as cache:
        cache.seek(offset)
        cache.write(read_range(url, offset, total - 23, total))
        cache.write(footer)
        with zipfile.ZipFile(cache) as zf:
            entries = sorted(zf.infolist(), key=lambda info: info.header_offset)
            if archive.endswith("rigid-objects.zip"):
                wanted = set()
                for asset_id in (MILK, BIN):
                    prefix = f"objects/rigid/{asset_id}/original/output_mjcf/"
                    subset = {
                        info.filename
                        for info in entries
                        if info.filename.startswith(prefix) and not info.is_dir()
                    }
                    # Each source MJCF + link info + one visual and eight convex meshes.
                    if len(subset) != 11:
                        raise ValueError(f"Unexpected MJCF package for {asset_id}")
                    wanted.update(subset)
            elif archive.endswith("unitree-g1-urdf.zip"):
                wanted = robot
            else:
                wanted = data
            if missing := wanted - set(zf.namelist()):
                raise ValueError(f"Missing archive members: {sorted(missing)}")
            groups = []
            files = {}
            for index, info in enumerate(entries):
                if info.filename not in wanted:
                    continue
                rel = Path(info.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe archive member {rel}")
                path = dest / rel
                files[path.relative_to(root).as_posix()] = {
                    "bytes": info.file_size,
                    "crc32": f"{info.CRC:08x}",
                }
                if local_matches(path, info):
                    continue
                begin = info.header_offset
                end = (
                    entries[index + 1].header_offset
                    if index + 1 < len(entries)
                    else offset
                )
                if groups and groups[-1][1] == begin:
                    groups[-1] = (groups[-1][0], end, groups[-1][2] + [info])
                else:
                    groups.append((begin, end, [info]))
            for begin, end, members in groups:
                cache.seek(begin)
                cache.write(read_range(url, begin, end - 1, total))
                for info in members:
                    write_file(dest / info.filename, zf.read(info))
            received = sum(end - begin for begin, end, _ in groups)
            print(
                f"{archive}: verified {len(files)} files, fetched {received:,} member bytes"
            )
            return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/humano_a3"))
    parser.add_argument(
        "--episodes",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="number of consecutive train episodes starting at 0",
    )
    args = parser.parse_args()
    episode_ids = list(range(args.episodes))
    data, robot = member_names(episode_ids)
    files = {}
    for archive, size in ARCHIVES.items():
        files.update(fetch_archive(archive, size, args.root, data, robot))
    provenance = {
        "dataset": DATASET,
        "revision": REVISION,
        "suite": "advanced",
        "task": TASK,
        "split": "train",
        "episode_ids": episode_ids,
        "archives": ARCHIVES,
        "files": files,
    }
    write_file(
        args.root / "source_manifest.json",
        (json.dumps(provenance, indent=2) + "\n").encode(),
    )


if __name__ == "__main__":
    main()
