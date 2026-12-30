"""Persistent, pre-action Three.js camera for closed-loop Pick-and-Hold evaluation."""

import json
import os
import select
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SIZE = (640, 360)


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


def export_scene(scene, folder):
    m = scene.model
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
    desc = {"asset": scene.asset, "camera": view, "meshes": meshes}
    (folder / "scene.json").write_text(json.dumps(desc))
    return np.asarray(indices), camera


class OnlineRenderer:
    """One browser per worker, with a new scene and fixed appearance per episode.

    Call reset(scene, seed) before the first query of every rollout. The renderer
    owns scratch MjData and never advances or restores the live simulator.
    """

    def __init__(self, backend="swiftshader", *, timeout=60):
        if backend not in ("swiftshader", "nvidia", "nvidia-gl", "auto"):
            raise ValueError(f"Unsupported rendering backend {backend!r}")
        chrome = os.environ.get("CHROME_BIN") or next(
            (
                p
                for name in ("google-chrome", "chromium", "chromium-browser")
                if (p := shutil.which(name))
            ),
            None,
        )
        if (
            not chrome
            or not shutil.which("node")
            or not (HERE / "node_modules/three").is_dir()
        ):
            raise RuntimeError(
                "Install Chrome (or set CHROME_BIN), Node.js and run npm ci "
                f"--prefix {HERE} --ignore-scripts"
            )
        self.info = {}
        self._model = None
        self._timeout = timeout
        self._process = subprocess.Popen(
            ["node", str(HERE / "online.mjs"), backend, chrome],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        child = self._process
        if not child.stdin.closed:
            child.stdin.close()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()
        self._model = None

    def _request(self, **fields):
        child = self._process
        deadline = time.monotonic() + self._timeout

        def read(n):
            buf = bytearray()
            while len(buf) < n:
                if not select.select(
                    [child.stdout], [], [], max(0, deadline - time.monotonic())
                )[0]:
                    raise TimeoutError("Three.js renderer timed out")
                block = os.read(child.stdout.fileno(), n - len(buf))
                if not block:
                    raise RuntimeError(
                        "Three.js renderer exited before returning the frame"
                    )
                buf.extend(block)
            return buf

        try:
            # Each response is a little-endian length and either JSON metadata
            # or tightly packed RGB. No filesystem or image codec in the query loop.
            message = (json.dumps(fields, allow_nan=False) + "\n").encode()
            child.stdin.write(message)
            child.stdin.flush()
            size = int.from_bytes(read(4), "little")
            if not 0 < size <= SIZE[0] * SIZE[1] * 3:
                raise ValueError(f"Invalid renderer message length {size}")
            data = read(size)
            if size == SIZE[0] * SIZE[1] * 3:
                return np.frombuffer(data, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 3)
            reply = json.loads(data)
            if "error" in reply:
                raise RuntimeError(reply["error"])
            if "frame" in fields:
                raise ValueError("Expected raw RGB from renderer")
            return reply
        except BaseException:
            self.close()
            raise

    def reset(self, scene, seed=0):
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
            raise ValueError("Expected a uint32 appearance seed")
        self._model = None
        with tempfile.TemporaryDirectory(prefix="pick-camera-") as tmp:
            self._indices, self._camera = export_scene(scene, Path(tmp))
            self.info = self._request(folder=tmp, seed=int(seed))
        self._model = scene.model
        self._data = mj.MjData(self._model)
        return self.info

    def render(self, qpos):
        if self._model is None:
            raise RuntimeError("Call reset(scene, seed) before rendering")
        qpos = np.asarray(qpos)
        if qpos.shape != (self._model.nq,) or not np.isfinite(qpos).all():
            raise ValueError("Expected finite pre-action qpos for this scene")
        d, ids, cam = self._data, self._indices, self._camera
        d.qpos[:] = qpos
        mj.mj_fwdPosition(self._model, d)
        xyz = np.vstack([d.geom_xpos[ids], d.cam_xpos[cam]])
        rot = np.vstack([d.geom_xmat[ids], d.cam_xmat[cam]])
        return self._request(frame=np.column_stack([xyz, rot]).ravel().tolist())
