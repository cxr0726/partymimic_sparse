"""Offline T2 search. Only the final reset-and-certify pass can publish a label."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..l9.apple_approach import best_probe_index
from ..l9.collector import _bounded_vector, _wrist_residual
from ..l9.distill import project_wrist_offsets
from ..l9.placement import apple_grasp_span_geometry
from ..refinement import FrozenTrials, wrist_event_offsets
from ..skill import FPS, _quintic
from . import metrics
from .grasp_check import AXES, _result, perturb
from .plan import GRIP_CENTER


def _cavity(scene):
    """Center on the Dex3 pads in depth and width, keep the T2 side-grasp height."""
    center, span = apple_grasp_span_geometry(scene, 1)
    return center + span * np.dot(GRIP_CENTER - center, span)


def _residual(rows, event, cavity):
    # Compare the actual bottle to the physical hand, not the drifting
    # world-frame root in the reference. Reuse L9's seven-frame estimator.
    sample = rows[event - 7 : event]
    actual = np.stack([r["actual"] for r in sample])
    target = actual.copy()
    target[:, 3, :3] = np.stack([r["bottle"] for r in sample]) - rotation(
        actual[:, 3, 3:]
    ).apply(cavity)
    return _wrist_residual(actual, target, 3, len(sample) - 1)


def _shift(scene, segment, rows, event, delta):
    offsets, _ = wrist_event_offsets(
        segment.cmd, rows, event, len(segment.cmd), 0, 1, delta
    )
    if offsets is None:
        raise ValueError("T2 wrist correction has no transition window")
    cmd, q = project_wrist_offsets(scene, segment.cmd, segment.q, offsets)
    return replace(segment, cmd=cmd, q=q)


def _pickup(trial, start):
    rows = trial.rows
    height = np.array([r["bottle"][2] for r in rows]) - start
    roots = np.array([r["actual"][0] for r in rows])
    upright = (roots[:, 2] > 0.34) & (1 - 2 * (roots[:, 4:6] ** 2).sum(axis=1) > 0.4)
    result = _result(trial.loads, height, upright)
    if np.max(trial.loads[:, :, [metrics.FEET, metrics.TABLE, metrics.BOX]]) > 1.0:
        result["passed"] = False
    return result["passed"]


class Search:
    """Each search uses only the current episode's frozen commands and measured rollouts."""

    def __init__(
        self, scene, controller, initial, segment, *, delivery_gate="retained"
    ):
        self.scene = scene
        self.delivery_gate = delivery_gate
        scene.restore(initial)
        self.z = scene.data.qpos[scene.bottle_qadr + 2]
        self.cavity = _cavity(scene)
        self.close = int(np.flatnonzero(segment.hand[:, 1] > 0)[0])
        self.release = int(np.flatnonzero(np.diff(segment.hand[:, 1]) < 0)[0] + 1)
        # Save states before the first modified pose enters the lookahead.
        self.forks = (
            self.close - 38 - controller.future,
            self.close - 25 - controller.future,
            self.close + 76,
            self.release - 38 - controller.future,
        )
        self.pick_end = min(self.close + 180, self.forks[-1])
        self.log = {"cavity_m": self.cavity.tolist(), "pickup": [], "delivery": []}
        geom = metrics.grip_geometry(scene)
        pairs = metrics._channels(scene)

        def observe(s, loads):
            grip = (
                metrics._grip_sample(s, *geom)
                if loads[:, metrics.RIGHT].max() > 0.1
                else (np.nan, 0)
            )
            return {
                "actual": s.keypoints(),
                "bottle": s.data.qpos[s.bottle_qadr : s.bottle_qadr + 3].copy(),
                "grip": grip,
            }

        self.sim = FrozenTrials(
            scene, controller, initial, lambda s: metrics._loads(s, pairs), observe
        )

    def _probe(self, segment, trial, info):
        # Same frame convention as grasp_check: pre-action measured pelvis.
        roots = np.array([r["actual"][0, 3:] for r in trial.rows])
        angles = rotation(roots).as_euler("ZYX")[:, 0]
        yaw = Rotation.from_euler("z", np.r_[angles[0], angles[:-1]][:, None])
        stop = info["lift"] + 2 * FPS + 1
        if stop + self.sim.cache.controller.future > self.pick_end:
            return 0
        probes = {}
        for axis in ("left", "right", "front", "back"):
            edited = perturb(
                segment.cmd[: self.pick_end],
                yaw,
                self.close,
                0.020 * np.array(AXES[axis]),
            )
            result = self.sim.run(edited, segment.hand[: self.pick_end], stop=stop)
            probes[axis] = bool(_pickup(result, self.z))
        info["probes_2cm"] = probes
        return sum(probes.values())

    def pickup(self, base, rounds):
        delta = np.zeros(3)
        candidates = []
        segment = base
        for i in range(rounds + 1):
            trial = self.sim.run(
                segment.cmd,
                segment.hand,
                stop=self.pick_end,
                checkpoints=(*self.forks[:3], self.pick_end),
            )
            residual = _residual(trial.rows, self.close, self.cavity)
            info = {
                "round": i,
                "resumed_at": trial.resumed_at,
                "delta_m": delta.tolist(),
                "residual_m": residual.tolist(),
                "lift": None,
            }
            self.log["pickup"].append(info)
            if _pickup(trial, self.z):
                first = next(
                    j
                    for j, r in enumerate(trial.rows)
                    if r["bottle"][2] >= self.z + 0.05
                    and trial.loads[j, :, metrics.RIGHT].max() > 0.1
                )
                grip = np.array([r["grip"] for r in trial.rows[first:]])
                four = float(np.mean(grip[:, 1] >= 4))
                gap = float(np.nanmedian(grip[:, 0]))
                info.update(lift=first, four_links=four, palm_m=gap)
                # Prefer more supporting links, then a centered side grasp.
                candidates.append((segment, trial, info))
            if i == rounds or np.linalg.norm(residual) < 0.001:
                break
            step = _bounded_vector(0.8 * residual, 0.025)
            delta = _bounded_vector(delta + step, 0.045)
            segment = _shift(self.scene, base, trial.rows, self.close, delta)
        if not candidates:
            return base
        candidates.sort(
            key=lambda c: (
                round(c[2]["four_links"], 1),
                -np.linalg.norm(c[2]["residual_m"]),
            ),
            reverse=True,
        )
        chosen = best_probe_index((self._probe(*c) for c in candidates), 4)
        selected, _, info = candidates[chosen]
        self.log["pickup_round"] = info["round"]
        return selected

    def _delivery_trial(self, segment, max_extra):
        # Resume at the previous end only if the appended hold leaves every
        # consumed lookahead unchanged. The archive is never made from this cache.
        for extra in range(0, max_extra + 1, FPS):
            cmd = np.pad(segment.cmd, ((0, extra), (0, 0), (0, 0)), mode="edge")
            hand = np.pad(segment.hand, ((0, extra), (0, 0)), mode="edge")
            trial = self.sim.run(cmd, hand, checkpoints=(*self.forks, len(cmd)))
            if not extra:
                resumed = trial.resumed_at
            result = metrics._assess(
                self.scene,
                np.stack([r["actual"][0] for r in trial.rows]),
                np.stack([r["bottle"] for r in trial.rows]),
                trial.loads.max(axis=1),
                self.z,
                delivery_gate=self.delivery_gate,
            )
            if result["failures"] != ["settled"]:
                break
        return trial, result, extra, resumed

    def delivery(self, base, rounds, max_extra):
        """Try an unedited drop first. Contact of a settled bottle with a wall is fine."""
        delta = np.zeros(3)
        segment = base
        delayed = []
        for i in range(rounds + 1):
            trial, result, extra, resumed = self._delivery_trial(segment, max_extra)
            box = self.scene.data.body("box")
            axes = box.xmat.reshape(3, 3).copy()
            opening = (trial.rows[self.release - 1]["bottle"] - box.xpos) @ axes
            failures = result["failures"]
            info = {
                "round": i,
                "resumed_at": resumed,
                "delta_m": delta.tolist(),
                "release_box_xy_m": opening[:2].tolist(),
                "extra": extra,
                "failures": failures,
            }
            self.log["delivery"].append(info)
            if result["accepted"]:
                if extra == 0:
                    # Only continue after a rejected full reset / chunk certificate.
                    yield i, segment, extra
                else:
                    delayed.append((extra, i, segment))
            if i == rounds or "right_hand_lift" in failures:
                break
            if _lost_before_open(trial.loads, result["lift_frame"], self.release):
                # A dropped bottle cannot be recovered by moving the empty wrist.
                # Retry after lift with slightly more grip, preserving hand timing.
                if i:
                    break
                hands = base.hand.copy()
                ticks = np.arange(len(hands))
                ramp = _quintic(np.clip((ticks - self.forks[2]) / 12, 0, 1))
                hands[:, 1] = np.minimum(1.0, hands[:, 1] * (1 + 0.04 * ramp))
                base = segment = replace(base, hand=hands)
                info["retry_carry"] = True
                continue
            # Reduce the in-hand bias at opening. Account for overshoot only
            # on a real miss. Never pull a successfully placed bottle off a wall.
            error = _drop_error(self.scene.box_bounds, opening, result)
            step = _bounded_vector(0.65 * (axes[:, :2] @ error), 0.035)
            if np.linalg.norm(step) < 0.001:
                break
            delta = _bounded_vector(delta + step, 0.065)
            segment = _shift(self.scene, base, trial.rows, self.release, delta)
        # A longer settle is still valid. Prefer the least extra idle time,
        # then the fewest edits, irrespective of the final wall clearance.
        for extra, i, segment in sorted(delayed):
            yield i, segment, extra

    def proposals(self, base, rounds, max_extra):
        grip = self.pickup(base, rounds)
        tried_base = False
        for index, segment, extra in self.delivery(grip, rounds, max_extra):
            if segment is base:
                tried_base = True
                yield None, base, extra
            else:
                yield index, segment, extra
        if not tried_base:
            yield None, base, 0


def _lost_before_open(loads, lift, release):
    if lift is None or lift >= release:
        return False
    peaks = loads[lift:release].max(axis=1)
    return bool(
        np.max(peaks[:, metrics.OUTSIDE]) > 1
        or np.all(peaks[-3:, metrics.RIGHT] <= 0.1)
    )


def _drop_error(box_bounds, opening, result):
    center = box_bounds.mean(axis=0)[:2]
    if "full_object_containment" in result["failures"]:
        lo, hi = np.asarray(result["huscale"]["observed_bounds_m"])[:, :2]
        return center - (lo + hi) / 2
    return center - opening[:2]
