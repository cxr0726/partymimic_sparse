"""Run on the training host with OpenLambda installed, after copying an export."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from openlambda.data.video import decode


def verify(folder, samples=16):
    record = json.loads((folder / "manifest.json").read_text())
    n = len(record["ticks"])
    if (
        record["physics"] != "pre"
        or record["ticks"] != list(range(n))
        or not record.get("videos")
        or not n
    ):
        raise ValueError("Expected a complete video export")
    expected = {
        f"{int(key)}/ego.mp4" for key in record["runs"]["requested"]["appearances"]
    }
    if set(record["videos"]) != expected:
        raise ValueError("Missing or unexpected appearance videos")
    for name, meta in record["videos"].items():
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"File changed: {name}")
        if meta["frames"] != n:
            raise ValueError(f"Manifest frame count mismatch: {name}")
        gop = meta["max_gop"]
        wanted = {0, n - 1, min(gop - 1, n - 1), min(gop, n - 1)}
        wanted.update(
            np.random.default_rng(7).choice(n, min(samples, n), replace=False).tolist()
        )
        refs = {}
        count = 0
        with av.open(str(path), options={"threads": "2"}) as video:
            for i, frame in enumerate(video.decode(video=0)):
                if frame.pts is None or frame.pts * frame.time_base * 50 != i:
                    raise ValueError(f"Unexpected timestamp: {name} frame {i}")
                if i in wanted:
                    refs[i] = frame.to_ndarray(format="rgb24")
                count += 1
        if count != n:
            raise ValueError(f"Decoder returned {count} frames for {n} ticks")
        for i in sorted(wanted, reverse=True):
            if not np.array_equal(decode(path, [i])[0], refs[i]):
                raise ValueError(f"Random seek mismatch: {name} frame {i}")
        print(f"{name} OK, {n} pre-action frames, {len(wanted)} single-frame seeks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument(
        "--samples", type=int, default=16, help="Additional random frame seeks per clip"
    )
    args = cli.parse_args()
    if args.samples < 0:
        cli.error("--samples must be nonnegative")
    verify(args.directory, args.samples)
