"""Render a saved run's actual physics states with frame-aligned cameras."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .scene import A3Scene


def render(run, assets, out, ego_only=False):
    report = json.loads((run / "report.json").read_text())
    status = "clean" if report["accepted"] else "rejected"
    scene = A3Scene(assets, report["anchors"], table_size=report["table_size"])
    with np.load(run / f"{status}.npz", allow_pickle=False) as seq:
        q, v, contacts = seq["qpos"], seq["qvel"], seq["task_contact"]
        n = len(seq["action"])
    cameras = ["ego"] if ego_only else ["overview", "ego"]
    out.parent.mkdir(exist_ok=True, parents=True)
    with (
        mj.Renderer(scene.model, height=360, width=640) as renderer,
        imageio.get_writer(
            str(out), fps=50, codec="libx264", quality=8, macro_block_size=2
        ) as writer,
    ):
        for i in range(n):
            scene.data.qpos[:] = q[i]
            scene.data.qvel[:] = v[i]
            mj.mj_forward(scene.model, scene.data)
            views = []
            for camera in cameras:
                renderer.update_scene(scene.data, camera=camera)
                views.append(renderer.render().copy())
            frame = np.concatenate(views, axis=1)
            if not ego_only:
                view = Image.fromarray(frame)
                draw = ImageDraw.Draw(view)
                draw.rectangle((0, 0, 400, 21), fill=(24, 24, 24))
                draw.text(
                    (6, 4),
                    f"A-3  {status}   t {i / 50:.2f} s   hand/milk {contacts[i, 1]:.2f} N",
                    fill="white",
                )
                frame = np.asarray(view)
            writer.append_data(frame)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--assets", type=Path, default=Path("data/humano_a3"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--ego-only",
        action="store_true",
        help="one uncaptioned head RGB per policy action",
    )
    args = p.parse_args()
    render(args.run, args.assets, args.out, args.ego_only)


if __name__ == "__main__":
    main()
