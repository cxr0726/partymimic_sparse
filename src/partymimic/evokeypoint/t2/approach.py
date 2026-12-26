"""Screen a few empty pickup approaches before spending IK or physics steps."""

import numpy as np

from partymimic.g1.g1_constants import G1_JOINT_NAMES

from ..ik import rotation
from ..skill import FPS
from ..station import retime_walk
from ..walking import _angle_difference, _walk_leg, _yaw
from .plan import curve

FRACTIONS = (0.45, 0.35, 0.25)
# A planning guard, not a change to the physical robot or the IK joint limits.
MAX_SPAN_M = 0.37
ORDINARY_WIDTH_M = 0.20
ROLL_JOINTS = [
    G1_JOINT_NAMES.index(side + "_ankle_roll_joint") for side in ("left", "right")
]


def lateral_span(poses):
    """Worst transverse distance, measured in both local foot headings."""
    delta = poses[:, 4, :2] - poses[:, 5, :2]
    feet = rotation(poses[:, 4:, 3:].reshape(-1, 4)).as_matrix()
    axes = feet[:, :2, 1].reshape(-1, 2, 2)
    return float(np.max(np.abs(np.einsum("ti,tfi->tf", delta, axes))))


def ordinary(start, xy, yaw, pace):
    """Keep the L9 lateral, oblique docking and stride rules on a straight chord."""
    poses, support = _walk_leg(
        start,
        xy - start[0, :2],
        _angle_difference(yaw, _yaw(start[0])),
        stance_width=ORDINARY_WIDTH_M,
        approach=True,
        allow_curve=False,
    )
    return retime_walk(poses, support, pace)


def horizontal_margin(poses, camera, bottle, station):
    """Estimate side cropping in pixels at 640x360. No rendering or IK.

    The pelvis command includes a tracking lead. Remove it progressively,
    keeping the planned lateral sway. Use the upper and lower ends of the
    upright bottle. The common preturn, vertical crop and hand occlusion
    are not disambiguated by this cheap route comparison.
    """
    torso = poses[:, 1]
    orient = rotation(torso[:, 3:])
    eye = torso[:, :3] + orient.apply(camera.pos)
    step = poses[:, 0, :2] - poses[0, 0, :2]
    progress = np.clip(step @ step[-1] / max(step[-1] @ step[-1], 1e-9), 0, 1)
    eye[:, :2] -= progress[:, None] * (poses[-1, 0, :2] - station)
    view = (orient * rotation(camera.quat)).inv()
    focal = 180 / np.tan(np.deg2rad(camera.fovy[0]) / 2)
    # Conservative cylinder enclosing the T2 bottle's three collision parts.
    ends = np.stack([view.apply(bottle[:3] + [0, 0, h] - eye) for h in (-0.126, 0.126)])
    spread = (np.abs(ends[:, :, 0]) + 0.047) / np.maximum(-ends[:, :, 2], 1e-4)
    margin = 320 - focal * spread.max(axis=0)
    # Mix the worst frame with sustained losses, discounting very brief excursions.
    return float((margin.min() + np.percentile(margin, 15)) / 2)


def choose_route(routes):
    """Prefer established timing when projected cropping is negligible."""
    safe = [r for r in routes if r["span_m"] <= MAX_SPAN_M]
    if not safe:
        return min(routes, key=lambda r: r["span_m"])
    fastest = min(r["ticks"] for r in safe)

    def cost(r):
        # Allow a small projection error. Pay for longer side steps only if
        # they materially reduce crop. Break curve ties in favour of 0.45.
        crop = max(0.0, -r["side_margin_px"] - 8.0)
        return crop + 6 * (r["ticks"] - fastest) / FPS

    return min(safe, key=cost)


class PickupRoutes:
    """Keep a gait during station correction unless the new foot spacing is unsafe."""

    def __init__(self, scene, station):
        self.camera = scene.model.camera("ego")
        self.bottle = scene.initial_anchors["bottle"]
        self.station = station
        self.attempts = []
        self.excluded = set()

    def solve(self, planner, lead, turn):
        """Only retry IK if the geometric shortlist fails a joint-margin check."""
        self.excluded.clear()
        tried = []
        for _ in range(len(FRACTIONS) + 1):
            walk = planner.approach(shift=lead, preturn=turn, select=self)
            info = self.attempts.pop()
            angles = walk.q[:, np.asarray(ROLL_JOINTS) + 7]
            lo, hi = planner.ik.limits[ROLL_JOINTS].T
            room = np.rad2deg(np.minimum(angles - lo, hi - angles).min())
            info["ankle_room_deg"] = float(room)
            tried.append((info, walk))
            if room >= 1.0:
                break
            self.excluded.add(info["curve_fraction"])
        info, walk = max(tried, key=lambda pair: pair[0]["ankle_room_deg"])
        info["rejected_ik"] = [row for row, _ in tried if row is not info]
        self.attempts.append(info)
        return walk

    def __call__(self, start, xy, yaw, pace):
        walks = {}
        candidates = []

        def add(k):
            pair = (
                ordinary(start, xy, yaw, pace)
                if k is None
                else curve(start, xy, yaw, pace, fraction=k)
            )
            walks[k] = pair
            poses = pair[0]
            candidates.append(
                {
                    "gait": "ordinary" if k is None else "bezier",
                    "curve_fraction": k,
                    "span_m": lateral_span(poses),
                    "ticks": len(poses),
                    "side_margin_px": horizontal_margin(
                        poses, self.camera, self.bottle, self.station
                    ),
                }
            )

        if self.attempts and not self.excluded:
            add(self.attempts[-1]["curve_fraction"])
        if not candidates or candidates[0]["span_m"] > MAX_SPAN_M:
            for k in (*FRACTIONS, None):
                if k not in walks and k not in self.excluded:
                    add(k)
        best = choose_route(candidates)
        self.attempts.append({**best, "candidates": candidates})
        return walks[best["curve_fraction"]]
