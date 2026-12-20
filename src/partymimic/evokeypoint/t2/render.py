"""Render the certified measured state, independent of the training RGB stream."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from ..skill import FPS
from .replay import STAGE_NAMES, load_reference, require_accepted
from .scene import T2Scene


def _camera(center, distance, angle, elevation):
    cam = mj.MjvCamera()
    cam.lookat[:] = center
    cam.distance = distance
    cam.azimuth = angle
    cam.elevation = elevation
    return cam


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def render(run, out):
    report = json.loads((run / "report.json").read_text())
    require_accepted(report)
    scene = T2Scene(anchors=report["anchors"])
    _, _, _, _, states, stages = load_reference(run / "reference_1d.npz", scene)
    m, d = scene.model, scene.data
    m.vis.global_.offwidth = 704
    m.vis.global_.offheight = 648
    # Only the two external camera targets are smoothed. The robot, bottle
    # and calibrated head camera retain their actual post-step poses.
    root = states[:, scene.root_qadr : scene.root_qadr + 3]
    bottle = states[:, scene.bottle_qadr : scene.bottle_qadr + 3]
    wide = gaussian_filter1d(root, 14, axis=0) + [0.14, 0, 0.045]
    detail = gaussian_filter1d(bottle, 5, axis=0)
    wide[:, 2] = 0.82
    font, small = _font(24), _font(17)
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        mj.Renderer(m, height=648, width=704) as main,
        mj.Renderer(m, height=324, width=576) as inset,
        imageio.get_writer(
            out,
            fps=FPS,
            codec="libx264",
            macro_block_size=1,
            ffmpeg_params=["-crf", "17", "-movflags", "+faststart"],
        ) as writer,
    ):
        for i, qpos in enumerate(states):
            d.qpos[:] = qpos
            mj.mj_forward(m, d)
            canvas = Image.new("RGB", (1280, 720), "#111b26")
            main.update_scene(d, camera=_camera(wide[i], 2.62, 104, -20))
            canvas.paste(Image.fromarray(main.render()), (0, 0))
            inset.update_scene(d, camera=_camera(detail[i], 0.82, 111, -33))
            canvas.paste(Image.fromarray(inset.render()), (704, 0))
            inset.update_scene(d, camera="ego")
            canvas.paste(Image.fromarray(inset.render()), (704, 324))
            draw = ImageDraw.Draw(canvas)
            for x, y, label in (
                (18, 14, "HUSCALE  /  T2"),
                (721, 14, "BOTTLE"),
                (721, 338, "HEAD CAMERA"),
            ):
                draw.rounded_rectangle(
                    (x - 7, y - 4, x + small.getlength(label) + 8, y + 23),
                    radius=5,
                    fill="#111b26",
                )
                draw.text((x, y), label, font=small, fill="white")
            draw.rectangle((0, 648, 1279, 651), fill="#324154")
            draw.rectangle(
                (0, 648, int(1279 * (i + 1) / len(states)), 651), fill="#65e3c7"
            )
            draw.text((22, 670), "PartyMimic   /   Sparse5", font=font, fill="white")
            draw.text(
                (356, 670),
                f"{stages[i] + 1:02}   {STAGE_NAMES[stages[i]].upper()}",
                font=font,
                fill="#65e3c7",
            )
            draw.text(
                (731, 675),
                "50 Hz control    /    200 Hz physics",
                font=small,
                fill="#b5c6d9",
            )
            draw.text(
                (1255, 683),
                f"{(i + 1) / FPS:05.2f} / {len(states) / FPS:.2f} s",
                anchor="rm",
                font=small,
                fill="white",
            )
            writer.append_data(np.asarray(canvas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    render(args.run, args.out or args.run / "T2_sparse5.mp4")
