"""Render accepted Pick-and-Hold episodes and publish only verified video triples."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPENLAMBDA = HERE.parents[2] / "openlambda"
SAMPLES = 18
GIB = 1024**3
VERIFICATION = {"openlambda": True, "samples_per_video": SAMPLES}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode(source):
    """Read an atomically published report, checking its final CPU replay."""
    report = json.loads((source / "report.json").read_text())
    if report["accepted"] is not True:
        raise ValueError(f"Rejected episode {source}")
    winner = report["logs"][-1]
    cert = winner["certificates"]
    variants = cert["vla_replay"]["variants"]
    if not (
        winner["ok"]
        and winner["nominal_ok"]
        and winner["passed_2cm"] == len(winner["probes_2cm"]) == 4
        and all(p["retained"] for p in winner["probes_2cm"].values())
        and winner["hold"] >= 100
        and cert["accepted"]
        and cert["deterministic"]
        and cert["max_qpos_error"] == 0
        and all(variants[v]["passed"] for v in ("50_15", "50_20"))
    ):
        raise ValueError(f"Failed strict physical validation for {source}")
    seeds = [report["proposal"][f"appearance_{s}"] for s in "abc"]
    if (
        seeds[0] != 0
        or any(type(v) is not int or not 0 <= v < 2**32 for v in seeds)
        or len(set(seeds)) != 3
    ):
        raise ValueError(f"Invalid appearance seeds {seeds}")
    archive = source / "pick_hold.npz"
    archive_sha = sha(archive)
    if "source_npz_sha256" in report and archive_sha != report["source_npz_sha256"]:
        raise ValueError(f"Archive was modified after certification: {archive}")
    with np.load(archive, allow_pickle=False) as data:
        pre = data["pre"]
        n = len(pre)
        if not (
            n == winner["ticks"] == len(data["cmd"]) == len(data["hand"])
            and n > 0
            and np.isfinite(pre).all()
            and ("control_hz" not in data or int(data["control_hz"]) == 50)
            and ("post" not in data or np.array_equal(pre[1:], data["post"][:-1]))
        ):
            raise ValueError(f"Misaligned control ticks for {archive}")
        pre_sha = hashlib.sha256(pre.astype("<f8").tobytes()).hexdigest()
    return report["layout"], seeds, n, pre_sha, archive_sha


def check_manifest(out, facts):
    """Also run on resumed jobs. Never silently reuse stale or damaged clips."""
    layout, seeds, n, pre_sha, archive_sha = facts
    meta = json.loads((out / "manifest.json").read_text())
    run = meta["runs"]["requested"]
    expected = {f"{seed}/ego.mp4" for seed in seeds}
    if not (
        meta["layout"] == layout
        and meta["states_sha256"] == pre_sha
        and meta["source_npz_sha256"] == archive_sha
        and meta.get("verification") == VERIFICATION
        and meta["physics"] == "pre"
        and meta["format"] == "h264"
        and meta["backend"] == "nvidia"
        and meta["raw_batches"]
        and meta["ticks"] == run["order"] == list(range(n))
        and not run["different"]
        and set(run["appearances"]) == set(map(str, seeds))
        and set(meta["videos"]) == expected
        and len(meta["raw_rgb_sha256"]) == 3 * n
    ):
        raise ValueError(f"Unexpected render metadata for {out}")
    hashes = meta["raw_rgb_sha256"]
    for tick in range(n):
        if len({hashes[f"{seed}/rgb/{tick:04d}.png"] for seed in seeds}) != 3:
            raise ValueError(f"Duplicate render at tick {tick} in {out}")
    total = 0
    for name in expected:
        path = out / name
        info = meta["videos"][name]
        if not (
            info["frames"] == n
            and info["width"] == 640
            and info["height"] == 360
            and info["avg_frame_rate"] == "50/1"
            and info["codec_name"] == "h264"
            and info["encoder"] == "libx264"
            and info["preset"] == "medium"
            and info["pix_fmt"] == "yuv420p"
            and info["crf"] == 18
            and info["max_gop"] == 15
            and info["max_b_frames"] == 3
            and info["bytes"] == path.stat().st_size
            and info["sha256"] == sha(path)
        ):
            raise ValueError(f"Changed video or settings for {path}")
        total += info["bytes"]
    return {"ticks": n, "seeds": seeds, "video_bytes": total}


def _run(command, env):
    # A wedged WebGL process must not pin the whole collection queue.
    with subprocess.Popen(
        command, env=env, start_new_session=True, stdout=subprocess.DEVNULL
    ) as process:
        try:
            code = process.wait(timeout=300)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def render_one(source_episode, out, *, openlambda=OPENLAMBDA, scratch=Path("/dev/shm")):
    """Atomically install one triple into out, never overwrite an existing result."""
    source = Path(source_episode)
    out = Path(out)
    archive = source / "pick_hold.npz"
    facts = episode(source)
    _, seeds, n, _, archive_sha = facts
    if out.exists():
        summary = check_manifest(out, facts)
        return {**summary, "resumed": True}

    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(scratch).free < n * 640 * 360 * 3 * 3 + GIB // 2:
        raise OSError(f"Insufficient RGB scratch space in {scratch}")
    with (
        tempfile.TemporaryDirectory(dir=out.parent, prefix=".render-") as stage,
        tempfile.TemporaryDirectory(dir=scratch, prefix="pick-rgb-") as tmp,
    ):
        dest = Path(stage) / "video"
        env = dict(
            os.environ,
            TMPDIR=tmp,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        _run(
            [
                sys.executable,
                str(HERE / "render.py"),
                str(archive),
                "--metadata",
                str(source / "report.json"),
                "--out",
                str(dest),
                "--seeds",
                *map(str, seeds),
                "--backend",
                "nvidia",
                "--raw-batches",
                "--format",
                "h264",
                "--crf",
                "18",
                "--gop",
                "15",
            ],
            env,
        )
        _run(
            [
                str(openlambda / ".venv/bin/python"),
                str(HERE / "verify_video.py"),
                str(dest),
                "--samples",
                str(SAMPLES),
            ],
            {**env, "PYTHONPATH": str(openlambda / "src")},
        )
        if sha(archive) != archive_sha:
            raise ValueError(f"Physics changed while rendering {source}")
        manifest = dest / "manifest.json"
        meta = json.loads(manifest.read_text())
        meta.update(source_npz_sha256=archive_sha, verification=VERIFICATION)
        manifest.write_text(json.dumps(meta, indent=2) + "\n")
        summary = check_manifest(dest, facts)
        dest.rename(out)
    return {**summary, "resumed": False}


def _job(source, args):
    start = time.monotonic()
    for attempt in range(3):
        try:
            result = render_one(
                source,
                args.out / source.name,
                openlambda=args.openlambda,
                scratch=args.scratch,
            )
            return {**result, "seconds": round(time.monotonic() - start, 2)}
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            print(f"Retrying {source.name} after subprocess failure", flush=True)
            time.sleep(2)


def collect(args):
    done, running, skipped = set(), {}, set()
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        while True:
            if running:
                finished, _ = wait(running, timeout=2, return_when=FIRST_COMPLETED)
                for task in finished:
                    key = running.pop(task)
                    result = task.result()
                    done.add(key)
                    print(
                        json.dumps({"done": len(done), "id": key, **result}), flush=True
                    )
            if len(running) >= args.workers:
                continue
            # Chromium, the scene and the uncompressed video share RAM with the
            # physics workers. Leave at least 1 GiB free after each new launch.
            available = next(
                int(line.split()[1]) * 1024
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            # The producer publishes report.json after closing the NPZ file.
            for report in sorted(args.source.glob("*/report.json")):
                key = report.parent.name
                if (
                    key.startswith(".")
                    or key in done
                    or key in skipped
                    or key in running.values()
                ):
                    continue
                if not json.loads(report.read_text())["accepted"]:
                    skipped.add(key)
                    continue
                if args.expected and len(done) + len(running) >= args.expected:
                    raise ValueError("More accepted episodes than expected")
                if not (args.out / key).exists():
                    if available < 4 * GIB:
                        if not running and not args.watch:
                            raise MemoryError(
                                "Less than 4 GiB available for a new render"
                            )
                        break
                    available -= 3 * GIB
                running[workers.submit(_job, report.parent, args)] = key
                if len(running) >= args.workers:
                    break
            if running:
                continue
            if not args.watch or len(done) == args.expected:
                break
            time.sleep(2)
    if not done or (args.expected and len(done) != args.expected):
        raise ValueError(
            f"Found {len(done)} accepted episodes, expected {args.expected or 'at least one'}"
        )
    print(f"Verified {len(done)} trajectories, {3 * len(done)} videos", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    cli.add_argument("--openlambda", type=Path, default=OPENLAMBDA)
    cli.add_argument("--watch", action="store_true")
    cli.add_argument("--expected", type=int)
    args = cli.parse_args()
    if args.workers < 1 or (args.expected is not None and args.expected < 1):
        cli.error("workers and expected must be positive")
    if args.watch and not args.expected:
        cli.error("--watch requires --expected")
    if (
        not args.scratch.is_dir()
        or not (args.openlambda / ".venv/bin/python").is_file()
    ):
        cli.error("check --scratch and --openlambda")
    if args.out.resolve() == args.source.resolve():
        cli.error("use a separate video output directory")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args.out.mkdir(exist_ok=True, parents=True)
    fd = os.open(args.out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
