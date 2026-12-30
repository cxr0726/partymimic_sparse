"""Pack offline Linux rendering dependencies for a PartyMimic checkout."""

import argparse
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = Path("tools/deploy/pick_hold_480")
RENDER = Path("tools/pick_hold_render")


def stage_runtime(tmp, root, chrome_dir):
    runtime = root / DEPLOY / "runtime"
    runtime.mkdir(parents=True)
    js = tmp / "js"
    js.mkdir()
    for name in ("package.json", "package-lock.json"):
        shutil.copyfile(ROOT / RENDER / name, js / name)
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
        shutil.copytree(module, root / RENDER / "node_modules" / name, symlinks=True)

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


def build(chrome_dir, out):
    out = out.absolute()
    checksum = out.with_name(out.name + ".sha256")
    for path in (out, checksum):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    if any(c in out.name for c in "\n\r\\"):
        raise ValueError("Invalid checksum filename")
    if not out.name.endswith(".tar.gz"):
        raise ValueError("Use a .tar.gz output file")
    if not (chrome_dir / "LICENSE.headless_shell").is_file():
        raise FileNotFoundError(chrome_dir / "LICENSE.headless_shell")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        tmp = Path(temp)
        root = tmp / "staged"
        stage_runtime(tmp, root, chrome_dir)
        inputs = dict(files(root, Path()))
        manifest = tmp / "files.sha256"
        tar = tmp / "renderer.tar.gz"
        with tarfile.open(tar, "w:gz", compresslevel=6) as archive:
            with manifest.open("w", encoding="utf-8") as checks:
                for name, source in sorted(inputs.items()):
                    if any(c in str(name) for c in "\n\r\\"):
                        raise ValueError(f"Invalid checksum path: {name}")
                    checks.write(f"{digest(source)}  {name.as_posix()}\n")
                    add(archive, name, source)
            add(archive, DEPLOY / "files.sha256", manifest)
        sha = digest(tar)
        sidecar = tmp / "renderer.tar.gz.sha256"
        sidecar.write_text(f"{sha}  {out.name}\n")
        tar.rename(out)
        sidecar.rename(checksum)
    print(f"{out} ({len(inputs) + 1} files, {out.stat().st_size} bytes)")
    print(f"SHA256 {sha}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.chrome_dir, args.out)


if __name__ == "__main__":
    main()
