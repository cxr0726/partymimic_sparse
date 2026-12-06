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
    overview = "overview"
    layout = (report or {}).get("layout")
    carry = ((report or {}).get("walk") or {}).get("carry")
    if carry and "goal_xyyaw" in carry:
        points = np.array(
            [
                layout["robot_spawn_world_xyz"][:2],
                report["anchors"]["milk"][:2],
                report["anchors"]["bin"][:2],
                carry["goal_xyyaw"][:2],
            ]
        )
        overview = mj.MjvCamera()
        overview.lookat[:] = [*(0.5 * (points.min(axis=0) + points.max(axis=0))), 0.66]
        overview.distance = max(2.65, 1.8 + np.linalg.norm(np.ptp(points, axis=0)))
        overview.azimuth, overview.elevation = 35, -18
    elif layout and layout["start_setback_m"] > 0:
        # Frame the entire approach with a fixed world camera. The ego camera
        # remains attached to the robot for near-field grasp and release review.
        spawn = np.asarray(layout["robot_spawn_world_xyz"][:2])
        milk = np.asarray(report["anchors"]["milk"][:2])
        overview = mj.MjvCamera()
        overview.lookat[:] = [*((spawn + milk) / 2), 0.64]
        overview.distance = max(2.65, 1.2 + 1.05 * np.linalg.norm(milk - spawn))
        overview.azimuth, overview.elevation = 122, -14
    cameras = ["ego"] if ego_only else [overview, "ego"]
    stages = {}
    if report and report.get("walk"):
        stages = {0: "WALK", report["walk"]["arrival_frame"] + 1: "PRE-GRASP"}
        reach_stance = report["walk"].get("reach_stance") or {}
        if reach_stance.get("triggered"):
            stages[reach_stance["entry_frame"]] = "WIDEN STANCE"
        for step in report["walk"].get("station_steps", []):
            stages[step["entry_frame"]] = (
                "ADJUST STATION" if step["kind"] == "position" else "WIDEN STANCE"
            )
        pregrasp = report["walk"].get("pregrasp")
        if pregrasp:
            stages[pregrasp["first_frame"]] = "PLANTED SQUAT"
            if pregrasp["passed"]:
                stages[pregrasp["reach_start_frame"]] = "REACH"
        for key, label in (
            ("close_frame", "CLOSE / LIFT"),
            ("hold_frame", "POSITION / SETTLE"),
            ("release_frame", "OPEN / LAND"),
        ):
            if report.get(key) is not None:
                stages[report[key]] = label
        if carry and carry.get("rise_start", 0) < carry.get("rise_end", 0):
            stages[carry["rise_start"]] = "RISE ON PLANTED FEET"
        if carry and carry.get("measured", {}).get("status") != "not_started":
            retreat_end = carry.get("retreat_end", carry["turn_start"])
            if carry.get("retreat_start", retreat_end) < retreat_end:
                stages[carry["retreat_start"]] = "STEP BACK WITH CARTON"
            stages.update(
                {
                    carry["turn_start"]: "TURN WITH CARTON",
                    carry["straight_start"]: "HOLD STANCE"
                    if carry.get("place_from_stance")
                    else "WALK WITH CARTON",
                    carry["arrival_frame"]: "AT BIN STANCE",
                }
            )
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
                if layout:
                    draw.rectangle((0, 21, 430, 42), fill=(24, 24, 24))
                    draw.text(
                        (6, 24),
                        f"Tabletop {layout['table_top_height_m']:.2f} m    "
                        f"Start to table edge {layout['spawn_to_table_edge_m']:.2f} m",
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
