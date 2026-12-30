"""Package the pre-trained Sparse5 CPU controller and SingleScene runtime assets.

Extract at the PartyMimic root. The repository supplies workcell textures and
rendering code. mjlab, Chrome, Node.js and the VLA checkpoint are separate.
"""

import argparse
import hashlib
import tempfile
import zipfile
from pathlib import Path

if __package__:
    from .package_t2_assets import FILES as T2_FILES
else:
    from package_t2_assets import FILES as T2_FILES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path("results/pick_hold_server/pick_hold_runtime_assets.zip")
DELTA_OUT = DEFAULT_OUT.with_name("pick_hold_t2_assets.zip")
HUSCALE = Path("data/huscale/release-08b3c35")
CAN = HUSCALE / "scene/scene/task10/g1/assets/task_assets"
L9 = Path("data/humano_l9/resources")
HANDS = L9 / "robots/g1_sonic"
APPLE = L9 / "objects/rigid/apple/apple_001/original/output_mjcf"
MILK = Path(
    "data/humano_a3/resources/objects/rigid/Carton_Toy_3C923930_Milk/"
    "Carton_Toy_3C923930_Milk_1/original/output_mjcf"
)

# Fixed, repository-relative paths. Avoid bundling the upstream G1, other
# objects, demonstration archives or unrelated HuScale scene dependencies.
FILES = (
    Path("results/humano_a3/sparse5.onnx"),
    Path("results/humano_a3/sparse5.yaml"),
    HUSCALE / "LICENSE-CC-BY-NC-4.0.md",
    HUSCALE / "THIRD_PARTY_NOTICES.md",
    HUSCALE / "tasks/task2/scene_room.xml",
    HUSCALE / "data/scene_manitwin_pantene/assets/pantene_000.obj",
    HUSCALE / "assets/input/69d014251fbc8f/bottle_label_style0.png",
    CAN / "converted/obj_071_can/f62cf7e522262a28/base0.obj",
    CAN / "textures/obj_071_can/baseobj_0_f62cf7e522262a28_00_raw.png",
    APPLE / "apple_001_usd_collision.xml",
    APPLE / "meshes/E_apple_002_001_2_00.obj",
    APPLE / "meshes/usd_collision/E_apple_002_001_2_00_collision.obj",
    MILK / "Carton_Toy_3C923930_Milk_1_usd_collision.xml",
    MILK / "meshes/E_Carton_Toy_3C923930_Milk_1M002_2_00.obj",
    *(
        MILK
        / "meshes/usd_collision"
        / f"convex_piece_meshes_E_Carton_Toy_3C923930_Milk_1M002_2_00_{i:03}.obj"
        for i in range(8)
    ),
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


# The T2 release already contains the HuScale license and third-party
# notices. Redistribute both alongside the additional HuScale can.
EXTRA_FILES = tuple(p for p in FILES if p not in T2_FILES or p.suffix == ".md")


def package(out, *, source_root=ROOT, from_t2=False):
    source_root = Path(source_root)
    entries = EXTRA_FILES if from_t2 else FILES
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new output path: {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "assets.zip"
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for entry in entries:
                source = source_root / entry
                if not source.is_file() or not source.stat().st_size:
                    raise FileNotFoundError(source)
                archive.write(source, entry.as_posix())
        with zipfile.ZipFile(path) as archive:
            if (
                archive.namelist() != [p.as_posix() for p in entries]
                or archive.testzip()
            ):
                raise ValueError("Incomplete or corrupt Pick-and-Hold runtime archive")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        out.hardlink_to(path)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument(
        "--from-t2",
        action="store_true",
        help="Pack only the additions to T2 and their notices",
    )
    parser.add_argument("--out", type=Path, help="New ZIP destination")
    args = parser.parse_args()
    out = args.out or args.source_root / (DELTA_OUT if args.from_t2 else DEFAULT_OUT)
    digest = package(out, source_root=args.source_root, from_t2=args.from_t2)
    count = len(EXTRA_FILES if args.from_t2 else FILES)
    print(f"{out} ({count} files, {out.stat().st_size} bytes)")
    print(f"SHA256 {digest}")


if __name__ == "__main__":
    main()
