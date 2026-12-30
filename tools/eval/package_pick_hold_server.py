"""Build the offline Pick-and-Hold deployment TAR from two local branches."""

import argparse
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

if __package__:
    from .package_pick_hold_assets import package
else:
    from package_pick_hold_assets import package

ROOT = Path(__file__).resolve().parents[2]
PM = Path("partymimic_sparse")
DEPLOY = PM / "tools/deploy/pick_hold_480"
RENDER = Path("tools/pick_hold_render")
DATA = Path("lambda_sparse/data/pick_and_hold_480")
DATA_DIRS = ("pick_hold_480", "pick_hold_480_bundle")


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args])


def bundle(root, branch, dest):
    """Use a single full ref, without HEAD, other branches, or working files."""
    ref = f"refs/heads/{branch}"
    oid = git(root, "rev-parse", "--verify", ref).decode().strip()
    git(root, "bundle", "create", dest, ref)
    if git(root, "bundle", "list-heads", dest).decode().splitlines() != [
        f"{oid} {ref}"
    ]:
        raise ValueError(f"{branch} changed during packaging")
    print(f"{branch} {oid}", flush=True)
    return oid


def stage_runtime(tmp, root, chrome_dir, openlambda_root):
    deploy = root / DEPLOY
    runtime = deploy / "runtime"
    runtime.mkdir(parents=True)
    commit = bundle(ROOT, "remote_deploy", deploy / "partymimic.bundle")
    bundle(openlambda_root, "dev", deploy / "openlambda.bundle")
    (deploy / "README.md").write_bytes(
        git(ROOT, "show", f"{commit}:docs/pick_hold_server.md")
    )

    # The worktree may contain unrelated edits or local JS dependencies.
    js = tmp / "js"
    js.mkdir()
    for name in ("package.json", "package-lock.json"):
        (js / name).write_bytes(git(ROOT, "show", f"{commit}:{RENDER}/{name}"))
    subprocess.run(
        [
            "npm",
            "ci",
            "--offline",
            "--ignore-scripts",
            "--no-bin-links",
            "--no-audit",
            "--no-fund",
        ],
        cwd=js,
        check=True,
    )
    for name in ("three", "playwright-core"):
        module = js / "node_modules" / name
        if not (module / "LICENSE").is_file():
            raise FileNotFoundError(module / "LICENSE")
        shutil.copytree(
            module, root / PM / RENDER / "node_modules" / name, symlinks=True
        )

    node = shutil.which("node")
    if not node:
        raise FileNotFoundError("node")
    node = Path(node).resolve()
    shutil.copy2(node, runtime / "node")
    shutil.copy2(node.parents[1] / "LICENSE", runtime / "LICENSE")
    shutil.copytree(chrome_dir, runtime / "chrome", symlinks=True)
    for name in ("node", "chrome/chrome-headless-shell"):
        if not os.access(runtime / name, os.X_OK):
            raise ValueError(f"Missing executable {name}")

    assets = tmp / "runtime_assets.zip"
    package(assets, source_root=ROOT)
    with zipfile.ZipFile(assets) as source:
        source.extractall(root / PM)


def files(source, prefix):
    """Only accept ordinary files. Never archive filesystem link records."""
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"Expected a directory: {source}")
    for path in sorted(source.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unexpected link or special file: {path}")
        if path.is_file():
            yield prefix / path.relative_to(source), path


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def add(archive, name, source):
    # A fresh TarInfo also stores multiple names of one inode as independent
    # regular files, without including local users, timestamps or group IDs.
    info = tarfile.TarInfo(name.as_posix())
    stat = source.stat()
    info.size = stat.st_size
    info.mode = 0o755 if stat.st_mode & 0o111 else 0o644
    with source.open("rb") as data:
        archive.addfile(info, data)


def build(data_root, openlambda_root, chrome_dir, out):
    out = out.absolute()
    checksum = out.with_name(out.name + ".sha256")
    for path in (out, checksum):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    if any(c in out.name for c in "\n\r\\"):
        raise ValueError("Invalid checksum filename")
    datasets = {}
    for folder in DATA_DIRS:
        datasets.update(files(data_root / folder, DATA / folder))
    if (
        sum(p.suffix == ".mp4" for p in datasets) != 1440
        or sum(p.suffix == ".parquet" for p in datasets) != 1440
        or DATA / "pick_hold_480/meta/eval/manifest.json" not in datasets
        or DATA / "pick_hold_480_bundle/manifest.json" not in datasets
    ):
        raise ValueError(
            "Expected complete 480-trajectory dataset and evaluation manifest"
        )
    if not (chrome_dir / "LICENSE.headless_shell").is_file():
        raise FileNotFoundError(chrome_dir / "LICENSE.headless_shell")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        tmp = Path(temp)
        root = tmp / "staged"
        stage_runtime(tmp, root, chrome_dir, openlambda_root)
        inputs = {**datasets, **dict(files(root, Path()))}
        manifest = tmp / "files.sha256"
        tar = tmp / "server.tar"
        with tarfile.open(tar, "w") as archive:
            with manifest.open("w", encoding="utf-8") as checks:
                for name, source in sorted(inputs.items()):
                    if any(c in str(name) for c in "\n\r\\"):
                        raise ValueError(f"Invalid checksum path: {name}")
                    checks.write(f"{digest(source)}  {name.as_posix()}\n")
                    add(archive, name, source)
            add(archive, DEPLOY / "files.sha256", manifest)
        sha = digest(tar)
        sidecar = tmp / "server.tar.sha256"
        sidecar.write_text(f"{sha}  {out.name}\n")
        tar.rename(out)
        sidecar.rename(checksum)
    print(f"{out} ({len(inputs) + 1} files, {out.stat().st_size} bytes)")
    print(f"SHA256 {sha}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--openlambda-root", type=Path, required=True)
    parser.add_argument("--chrome-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.data_root, args.openlambda_root, args.chrome_dir, args.out)


if __name__ == "__main__":
    main()
