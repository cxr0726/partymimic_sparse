"""Render measured pre-action Pick-and-Hold states without running physics again."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from partymimic.evokeypoint.pick_hold.plan import Layout
from partymimic.evokeypoint.pick_hold.scene import SingleScene

if __package__:
    from .video import encode_episode, encoder_settings
else:
    from video import encode_episode, encoder_settings

HERE = Path(__file__).resolve().parent
SIZE = (640, 360)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scene_from_archive(archive, metadata=None):
    if metadata is None:
        metadata = archive.with_suffix(".json")
        if not metadata.exists():
            metadata = archive.with_name("report.json")
    info = json.loads(metadata.read_text())
    layout = Layout(**info["layout"])
    scene = SingleScene(layout.asset, layout.height, layout.object_xy(), layout.yaw)
    with np.load(archive, allow_pickle=False) as data:
        pre = data["pre"]
    if (
        pre.ndim != 2
        or pre.shape[1] != scene.model.nq
        or not len(pre)
        or not np.isfinite(pre).all()
    ):
        raise ValueError("Expected nonempty, finite pre-action qpos")
    adr = scene.object_qadr
    start = scene.initial_anchors[layout.asset]
    if not (
        np.allclose(pre[0, adr : adr + 3], start[:3], atol=1e-6, rtol=0)
        and np.isclose(
            abs(pre[0, adr + 3 : adr + 7] @ start[3:]), 1.0, atol=1e-6, rtol=0
        )
    ):
        raise ValueError(
            "First object pose does not match the layout. Verify asset, table and trajectory."
        )
    return layout, scene, pre


def write_meshes(scene, folder):
    """The compiled mesh and its geom transform already include MJCF scale/alignment."""
    m = scene.model
    descriptions = []
    with (folder / "model.bin").open("wb") as fp:

        def write(a, typ="<f4"):
            a = np.ascontiguousarray(a, dtype=typ)
            span = [fp.tell(), a.size]
            fp.write(a.tobytes())
            return span

        for gid, kind in enumerate(m.geom_type):
            if (
                kind != mj.mjtGeom.mjGEOM_MESH
                or m.geom_contype[gid]
                or m.geom_group[gid] >= 3
            ):
                continue
            mat = m.geom_matid[gid]
            color = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[gid]
            if color[3] <= 0:
                continue
            i = m.geom_dataid[gid]

            def part(name, i=i):
                begin = getattr(m, "mesh_" + name + "adr")[i]
                return slice(begin, begin + getattr(m, "mesh_" + name + "num")[i])

            faces = part("face")
            indices = m.mesh_face[faces]
            if not np.array_equal(indices, m.mesh_facenormal[faces]):
                raise ValueError("Mesh needs split normals")
            desc = {
                "id": gid,
                "role": "target" if m.geom_bodyid[gid] == scene.object_id else "robot",
                "name": m.mesh(i).name,
                "color": color[:3].tolist(),
                "position": write(m.mesh_vert[part("vert")]),
                "normal": write(m.mesh_normal[part("normal")]),
                "indices": write(indices, "<u4"),
            }
            tex = (
                int(m.mat_texid[mat, mj.mjtTextureRole.mjTEXROLE_RGB])
                if mat >= 0
                else -1
            )
            if tex >= 0:
                if m.mesh_texcoordadr[i] < 0 or not np.array_equal(
                    indices, m.mesh_facetexcoord[faces]
                ):
                    raise ValueError("Mesh needs split UVs")
                desc["uv"] = write(m.mesh_texcoord[part("texcoord")])
                name = f"texture-{tex}.png"
                w, h, c = map(
                    int, (m.tex_width[tex], m.tex_height[tex], m.tex_nchannel[tex])
                )
                a = int(m.tex_adr[tex])
                Image.fromarray(m.tex_data[a : a + w * h * c].reshape(h, w, c)).save(
                    folder / name
                )
                desc["texture"] = name
            descriptions.append(desc)
    if sum(o["role"] == "target" for o in descriptions) != 1:
        raise ValueError("Expected one visible target mesh")
    return descriptions


def export(scene, pre, ticks, folder):
    m = scene.model
    d = mj.MjData(m)
    meshes = write_meshes(scene, folder)
    table = m.geom("table_geom").id
    meshes.append(
        {"id": table, "role": "table", "size": (2 * m.geom_size[table]).tolist()}
    )
    meshes.append({"id": m.geom("ground").id, "role": "floor"})
    indices = [o["id"] for o in meshes]
    camera = m.camera("ego").id
    view = {
        "width": SIZE[0],
        "height": SIZE[1],
        "fovy": float(m.cam_fovy[camera]),
        "near": m.vis.map.znear * m.stat.extent,
        "far": m.vis.map.zfar * m.stat.extent,
    }
    frames = []
    for tick in ticks:
        d.qpos[:] = pre[tick]
        mj.mj_fwdPosition(m, d)
        xyz = np.vstack([d.geom_xpos[indices], d.cam_xpos[camera]])
        rot = np.vstack([d.geom_xmat[indices], d.cam_xmat[camera]])
        frames.append(np.column_stack([xyz, rot]))
    np.asarray(frames, dtype="<f8").tofile(folder / "frames.bin")
    desc = {"asset": scene.asset, "camera": view, "meshes": meshes, "ticks": ticks}
    (folder / "scene.json").write_text(json.dumps(desc))
    return view


def indices(n, frames, count):
    if frames is not None:
        sel = [int(x) for x in frames.split(",")]
    elif count:
        sel = np.linspace(0, n - 1, min(n, count)).round().astype(int).tolist()
    else:
        sel = list(range(n))
    if not sel or len(set(sel)) != len(sel) or min(sel) < 0 or max(sel) >= n:
        raise ValueError("Frame IDs must be unique pre-action indices in range")
    return sel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument(
        "--metadata",
        type=Path,
        help="Layout JSON (default sibling JSON or report.json)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--backend",
        choices=("swiftshader", "nvidia"),
        default="swiftshader",
        help="Require the requested renderer. Audit each backend independently.",
    )
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--frames", help="Comma-separated pre-action ticks, default all"
    )
    choice.add_argument("--count", type=int, help="Uniform sample count")
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="Appearance keys, 0 for neutral",
    )
    p.add_argument(
        "--audit",
        action="store_true",
        help="Check reverse and shuffled playback in new browser processes",
    )
    p.add_argument("--masks", action="store_true", help="Save visible target masks")
    p.add_argument(
        "--raw-batches",
        action="store_true",
        help="Read WebGL RGB directly in batches before encoding a complete video",
    )
    p.add_argument(
        "--format",
        choices=("png", "h264", "av1"),
        default="png",
        help="Video saves one complete 50 Hz MP4 per appearance",
    )
    p.add_argument("--crf", type=int, help="Default 18 for H.264 or 28 for AV1")
    p.add_argument("--gop", type=int, default=15, help="Maximum keyframe interval")
    p.add_argument("--pix-fmt", choices=("yuv420p", "yuv444p"), default="yuv420p")
    p.add_argument(
        "--bframes", type=int, choices=range(4), help="H.264 only, default 3"
    )
    args = p.parse_args()
    video = args.format != "png"
    if args.raw_batches and (not video or args.masks):
        p.error("--raw-batches requires video output without masks")
    if video and (args.frames is not None or args.count is not None):
        p.error(
            "Video export requires every pre-action frame in order. Omit --count and --frames"
        )
    if video and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        p.error("Video export requires ffmpeg and ffprobe")
    if video:
        try:
            settings, _ = encoder_settings(
                args.format, args.crf, args.gop, args.pix_fmt, args.bframes
            )
        except ValueError as exc:
            p.error(str(exc))
        encoders = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"], text=True
        )
        if settings["encoder"] not in encoders.split():
            p.error(f"ffmpeg has no {settings['encoder']} encoder")
    if args.count is not None and args.count < 1:
        p.error("count must be positive")
    if (
        min(args.seeds) < 0
        or max(args.seeds) >= 2**32
        or len(args.seeds) != len(set(args.seeds))
    ):
        p.error("seeds must be distinct uint32 values")

    layout, scene, pre = scene_from_archive(args.archive, args.metadata)
    ticks = indices(len(pre), args.frames, args.count)
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        view = export(scene, pre, ticks, folder)
        order = list(range(len(ticks)))
        orders = {"requested": order}
        if args.audit:
            orders["reverse"] = order[::-1]
            orders["shuffled"] = np.random.default_rng(2929).permutation(order).tolist()
        record = {
            "layout": asdict(layout),
            "camera": view,
            "physics": "pre",
            "format": args.format,
            "backend": args.backend,
            "raw_batches": args.raw_batches,
            "mujoco": mj.__version__,
            "source": str(args.archive.resolve()),
            "ticks": ticks,
            "states_sha256": digest(pre[ticks].astype("<f8").tobytes()),
            "inputs_sha256": {
                f.name: digest(f.read_bytes()) for f in sorted(folder.iterdir())
            },
            "code_sha256": {
                name: digest((HERE / name).read_bytes())
                for name in (
                    "render.py",
                    "run.mjs",
                    "scene.mjs",
                    "package-lock.json",
                    "video.py",
                )
            },
            "runs": {},
        }
        # Keep only one episode's lossless intermediates on the local machine.
        requested = folder / "requested" if video else args.out
        for label, seq in orders.items():
            dest = requested if label == "requested" else folder / label
            job = {
                "folder": str(folder),
                "out": str(dest.resolve()),
                "seeds": args.seeds,
                "order": seq,
                "masks": args.masks,
                "backend": args.backend,
                "raw": args.raw_batches,
            }
            subprocess.run(
                ["node", str(HERE / "run.mjs")],
                input=json.dumps(job),
                text=True,
                check=True,
            )
            run = json.loads((dest / "run.json").read_text())
            run["order"] = [ticks[x] for x in seq]
            hashes = {}
            for seed in args.seeds:
                if args.raw_batches:
                    stride = SIZE[0] * SIZE[1] * 3
                    with (dest / str(seed) / "rgb" / "frames.rgb").open("rb") as f:
                        for tick in run["order"]:
                            rgb = f.read(stride)
                            if len(rgb) != stride:
                                raise ValueError("Short RGB readback")
                            hashes[f"{seed}/rgb/{tick:04d}.png"] = digest(rgb)
                        if f.read(1):
                            raise ValueError("Unexpected trailing RGB frames")
                    continue
                for kind in ["rgb", "mask"] if args.masks else ["rgb"]:
                    for tick in ticks:
                        path = f"{seed}/{kind}/{tick:04d}.png"
                        with Image.open(dest / path) as im:
                            if im.size != SIZE:
                                raise ValueError("Bad dimensions")
                            hashes[path] = digest(im.convert("RGB").tobytes())
            if label == "requested":
                record["sha256"] = hashes
            run["different"] = [
                k for k, v in hashes.items() if record["sha256"][k] != v
            ]
            record["runs"][label] = run
            print(
                layout.asset,
                label,
                len(hashes),
                "images,",
                len(run["different"]),
                "mismatches",
                flush=True,
            )
        if any(run["different"] for run in record["runs"].values()):
            (args.out / "failed_audit.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
            raise SystemExit("Nonrepeatable pixels. Check failed_audit.json")
        if video:
            # Audit raw renderer output, never compare lossy pixels to PNG hashes.
            record["raw_rgb_sha256"] = {
                k: value for k, value in record["sha256"].items() if "/rgb/" in k
            }
            record["sha256"] = {
                k: value for k, value in record["sha256"].items() if "/mask/" in k
            }
            record["videos"] = {}
            record["ffmpeg"] = subprocess.check_output(
                ["ffmpeg", "-version"], text=True
            ).splitlines()[0]
            for seed in args.seeds:
                rel = f"{seed}/ego.mp4"
                record["videos"][rel] = encode_episode(
                    requested / str(seed) / "rgb",
                    args.out / rel,
                    len(pre),
                    SIZE,
                    codec=args.format,
                    crf=args.crf,
                    gop=args.gop,
                    pix_fmt=args.pix_fmt,
                    bframes=args.bframes,
                    raw=args.raw_batches,
                )
                if args.masks:
                    shutil.move(
                        requested / str(seed) / "mask", args.out / str(seed) / "mask"
                    )
        (args.out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
