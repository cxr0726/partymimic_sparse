"""Optional 50 Hz foot reference, clearance and load diagnostics on the accepted or rejected replay."""

import csv
import gzip

import mujoco as mj
import numpy as np


class SoleMeasurements:
    """Measure collision-shell clearance and contact-point motion on the flat floor."""

    def __init__(self, scene):
        self.soles = [
            [
                i
                for i, part in enumerate(scene.geom_part)
                if part == (5, side)
                and (scene.model.geom_contype[i] or scene.model.geom_conaffinity[i])
            ]
            for side in ("left", "right")
        ]
        self.side = {
            geom: side for side, geoms in enumerate(self.soles) for geom in geoms
        }
        self.ground = scene.model.geom("ground").id
        self.jac = np.empty((3, scene.model.nv))
        self.wrench = np.empty(6)

    def measure(self, scene):
        model, data = scene.model, scene.data
        gap = min(
            mj.mj_geomDistance(model, data, left, right, 2.0, None)
            for left in self.soles[0]
            for right in self.soles[1]
        )
        normal = np.zeros(2)
        slip = np.zeros(2)
        for i, contact in enumerate(data.contact):
            if self.ground not in (contact.geom1, contact.geom2):
                continue
            geom = contact.geom2 if contact.geom1 == self.ground else contact.geom1
            side = self.side.get(geom)
            if side is None:
                continue
            mj.mj_contactForce(model, data, i, self.wrench)
            load = max(0.0, self.wrench[0])
            if load:
                mj.mj_jac(
                    model, data, self.jac, None, contact.pos, model.geom_bodyid[geom]
                )
                normal[side] += load
                slip[side] += load * np.linalg.norm(self.jac[:2] @ data.qvel)
        return gap, *(v / n if n else None for v, n in zip(slip, normal, strict=True))


def write_foot_frames(
    path, target, stance, windows, replay, forces, geometry, spans, nominal_end
):
    """State and load at f precede action f. Its four impacts cover [f, f+1)."""
    header = ["frame", "time_s", "phase", "sole_gap_m"]
    for side in ("left", "right"):
        header.extend(
            [f"{side}_planned_stance", f"{side}_ground_N", f"{side}_sole_slip_mps"]
        )
        for source in ("planned", "packet0", "actual"):
            header.extend(
                f"{side}_{source}_{axis}"
                for axis in ("x", "y", "z", "qw", "qx", "qy", "qz")
            )
    header.extend(f"interfoot_substep_{i}_N" for i in range(forces.shape[1]))
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for f, (window, row, samples) in enumerate(
            zip(windows, replay[:-1], forces, strict=True)
        ):
            phase = next(
                (name for name, (a, b) in spans.items() if a <= f < b), "manipulation"
            )
            gap, *slip = geometry[f]
            fields = [f, f / 50, phase, gap]
            for i in range(2):
                joint = i + 4
                fields.extend(
                    [
                        int(stance[f, i]) if f < nominal_end else None,
                        row["foot_ground_N"][i],
                        slip[i],
                    ]
                )
                fields.extend(target[f, joint] if f < nominal_end else [None] * 7)
                fields.extend(window[0, joint])
                fields.extend(row["actual"][joint])
            writer.writerow(
                [
                    round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                    for v in (*fields, *samples)
                ]
            )
