"""Pack only the local assets required for T2 checkpoint rollouts.

Extract at the PartyMimic repository root. Code, evaluation manifests,
the mjlab G1, OpenLambda and its checkpoint are provided separately.
"""

import argparse
import hashlib
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path("results/huscale_t2/vla_checkpoints/t2_runtime_assets.zip")
HUSCALE = Path("data/huscale/release-08b3c35")
HANDS = Path("data/humano_l9/resources/robots/g1_sonic")

# Fixed paths for HuScale 08b3c35. Avoid following other asset references in
# its MJCF (in particular the upstream G1 which T2Scene replaces with mjlab).
FILES = (
    Path("results/humano_a3/sparse5.onnx"),
    Path("results/humano_a3/sparse5.yaml"),
    HUSCALE / "LICENSE-CC-BY-NC-4.0.md",
    HUSCALE / "THIRD_PARTY_NOTICES.md",
    HUSCALE / "tasks/task2/scene_room.xml",
    HUSCALE / "tasks/task2/metadata.json",
    HUSCALE / "tasks/task2/generated_task.json",
    HUSCALE / "data/scene_manitwin_pantene/assets/pantene_000.obj",
    HUSCALE / "assets/input/13e6074230e08f/wood_floor.png",
    HUSCALE / "assets/input/08e25e30210ca8/white_stucco.png",
    HUSCALE / "assets/input/69d014251fbc8f/bottle_label_style0.png",
    HUSCALE / "assets/input/27f497780995a4/box_fabric_style0.png",
    HANDS / "g1_29dof_with_hand.xml",
    *(
        HANDS / "meshes" / f"{side}_hand_{link}_link.STL"
        for side in ("left", "right")
        for link in (
            "palm",
            "thumb_0",
            "thumb_1",
            "thumb_2",
            "middle_0",
            "middle_1",
            "index_0",
            "index_1",
        )
    ),
)


def package(out, *, source_root=ROOT):
    source_root = Path(source_root)
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new output path: {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "assets.zip"
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for entry in FILES:
                source = source_root / entry
                # The local L9 hand directory may be a symlink to HUMANO A3.
                # Archive its regular files under the runtime L9 path.
                if not source.is_file() or not source.stat().st_size:
                    raise FileNotFoundError(source)
                archive.write(source, entry.as_posix())
        with zipfile.ZipFile(path) as archive:
            if archive.namelist() != [p.as_posix() for p in FILES] or archive.testzip():
                raise ValueError("Incomplete or corrupt T2 runtime archive")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        out.hardlink_to(path)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=ROOT,
        help="PartyMimic checkout containing the local assets (default: this checkout)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help=f"New ZIP path (default: <source-root>/{DEFAULT_OUT})",
    )
    args = parser.parse_args()
    out = args.out or args.source_root / DEFAULT_OUT
    digest = package(out, source_root=args.source_root)
    print(f"{out} ({len(FILES)} files, {out.stat().st_size} bytes)")
    print(f"SHA256 {digest}")


if __name__ == "__main__":
    main()
