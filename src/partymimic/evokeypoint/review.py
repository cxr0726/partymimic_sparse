"""Render actual physics states from memory or a saved trajectory."""

import argparse
import json
from itertools import islice
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .scene import A3Scene


def render(run, assets, out, ego_only=False):
    report = json.loads((run / "report.json").read_text())
    status = "clean" if report["accepted"] else "rejected"
    filename = report.get("trajectory_file", f"{status}.npz")
    if not filename:
        raise ValueError(
            "Report-only run: use collector --video during execution, "
            "or --save-trajectory for later rendering."
        )
    scene = A3Scene(assets, report["anchors"], table_size=report["table_size"])
    with np.load(run / filename, allow_pickle=False) as seq:
        states = zip(
            seq["qpos"][:-1], seq["qvel"][:-1], seq["task_contact"][:-1], strict=True
        )
        _render_states(scene.model, states, status, out, ego_only, report)


def render_rollout(scene, rows, accepted, out, report=None):
    """Render from pre-action states, excluding the extra terminal observation."""
    status = "clean" if accepted else "rejected"
    states = (
        (row["qpos"], row["qvel"], row["task_contact"])
        for row in islice(rows, len(rows) - 1)
    )
    _render_states(scene.model, states, status, out, ego_only=False, report=report)


def _render_states(model, states, status, out, ego_only, report=None):
    data = mj.MjData(model)
    cameras = ["ego"] if ego_only else ["overview", "ego"]
    stages = {}
    if report and report.get("walk"):
        stages = {0: "WALK", report["walk"]["arrival_frame"] + 1: "PRE-GRASP"}
        for key, label in (
            ("close_frame", "GRASP / CARRY"),
            ("hold_frame", "POSITION / SETTLE"),
            ("release_frame", "OPEN / LAND"),
        ):
            if report.get(key) is not None:
                stages[report[key]] = label
    phase = ""
    out.parent.mkdir(exist_ok=True, parents=True)
    with (
        mj.Renderer(model, height=360, width=640) as renderer,
        imageio.get_writer(
            str(out), fps=50, codec="libx264", quality=8, macro_block_size=2
        ) as writer,
    ):
        for i, (qpos, qvel, contact) in enumerate(states):
            phase = stages.get(i, phase)
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            mj.mj_forward(model, data)
            views = []
            for camera in cameras:
                renderer.update_scene(data, camera=camera)
                views.append(renderer.render().copy())
            frame = np.concatenate(views, axis=1)
            if not ego_only:
                view = Image.fromarray(frame)
                draw = ImageDraw.Draw(view)
                draw.rectangle((0, 0, 400, 21), fill=(24, 24, 24))
                draw.text(
                    (6, 4),
                    f"A-3  {status}   t {i / 50:.2f} s   hand/milk {contact[1]:.2f} N"
                    + (f"   {phase}" if phase else ""),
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
