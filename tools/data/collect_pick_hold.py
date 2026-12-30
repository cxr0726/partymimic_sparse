"""Supervise the 480-source collection and publish a verified OpenLambda bundle."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
OL = REPO.parent / "openlambda"
PT = "logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt"


def collect(args):
    root = args.root.resolve()
    if (root / "pick_hold_480").exists() or (root / "pick_hold_480_bundle").exists():
        raise ValueError("Use a separate collection directory, not a published dataset")
    meta = root / "collection"
    meta.mkdir(exist_ok=True, parents=True)
    started = time.time()
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO / "src"),
        MUJOCO_GL="egl",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MALLOC_ARENA_MAX="2",
    )
    py = [sys.executable, "-u"]
    physics = [
        *py,
        "-m",
        "partymimic.evokeypoint.pick_hold.batch",
        "--root",
        root,
        "--seed",
        str(args.seed),
        "--per-asset",
        "120",
        "--balanced",
        "--require-all",
        "--repair-side",
        "--workers",
        str(args.workers),
        "--sparse5-pt",
        PT,
        "--gpu-cpu-fallback",
        "--gpu-batch-wait-us",
        "40",
    ]
    if args.level_near_reset:
        physics.append("--level-near-reset")
    if args.reuse_apple_prefix:
        physics.append("--reuse-apple-prefix")
    export = [
        *py,
        "-m",
        "tools.data.export_pick_hold",
        "--root",
        root,
        "--expected",
        "480",
        "--validation-per-group",
        "3",
    ]
    verify = [
        OL / ".venv/bin/python",
        "-u",
        "tools/data/verify_pick_hold.py",
        "--root",
        root,
    ]

    def progress(stage, **detail):
        state = {
            "stage": stage,
            "started": started,
            "updated": time.time(),
            "target_physics": 480,
            "target_videos": 1440,
            "accepted": sum(1 for _ in (root / "episodes").glob("*/report.json")),
            "verified_triples": sum(
                1 for _ in (root / "videos").glob("*/manifest.json")
            ),
            **detail,
        }
        tmp = root / "status.tmp"
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(root / "status.json")
        return state

    with ExitStack() as stack:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scratch = stack.enter_context(
            TemporaryDirectory(dir="/dev/shm", prefix="pick480-")
        )
        render = [
            *py,
            "tools/pick_hold_render/batch.py",
            "--source",
            root / "episodes",
            "--out",
            root / "videos",
            "--watch",
            "--expected",
            "480",
            "--workers",
            str(args.render_workers),
            "--scratch",
            scratch,
        ]
        jobs = {}

        def launch(name, cmd, environment=env):
            log = stack.enter_context((meta / f"{name}.log").open("a"))
            print(time.strftime("%F %T"), *cmd, file=log, flush=True)
            jobs[name] = subprocess.Popen(
                cmd, cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT
            )

        def monitor():
            while jobs:
                progress("+".join(jobs))
                for name, proc in list(jobs.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    del jobs[name]
                    if code:
                        raise RuntimeError(
                            f"{name} exited {code}, see collection/{name}.log"
                        )
                if jobs:
                    time.sleep(5)

        try:
            if not shutil.which("node") or not shutil.which("ffmpeg"):
                raise FileNotFoundError("Node and FFmpeg are required")
            launch("physics", physics)
            launch("render", render)
            monitor()
            state = progress("checked_sources")
            if state["accepted"] != 480 or state["verified_triples"] != 480:
                raise ValueError("Incomplete batch")
            if not (root / "sparse5").exists():
                launch("export", export)
                monitor()
            launch("verify", verify, {**env, "PYTHONPATH": str(OL / "src")})
            monitor()
            progress("complete")
        except BaseException as error:
            progress("failed", error=str(error))
            for proc in jobs.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in jobs.values():
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026123001)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--render-workers", type=int, default=2)
    parser.add_argument("--reuse-apple-prefix", action="store_true")
    parser.add_argument(
        "--level-near-reset",
        action="store_true",
        help="Use a level double-support IK reset for near layouts in a new batch",
    )
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    collect(args)


if __name__ == "__main__":
    main()
