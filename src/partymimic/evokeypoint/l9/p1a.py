"""P1-A. Branch after placing the basket, moving both objects before observation zero."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ..controller import Sparse5Controller
from ..walking import _angle_difference, _yaw
from .collector import (
    FUTURE,
    SETTLED_DELIVERY_EXTRA_TICKS,
    _audit_vla_roundtrip,
    _fk_certificate_1d,
    _replay_packets,
    _same_replay,
    _save_accepted_reference,
    _settled_apple_delivery,
    load_l9_skill,
)
from .p1a_ik import MAX_WRIST_ERROR, retarget_operation
from .placement import AppleFingerContacts
from .replay import sliding_windows
from .tabletop import START_FILE, TABLETOP_MODE, OperationStart, joint_offsets
from .terminal_stance import measure_stance, stance_results
from .vla_export import (
    EGO_HEIGHT,
    EGO_WIDTH,
    _measured_hand_closure,
    _validate_run_for_vla_export,
    build_l9_scene_from_report,
)

EDGE_MARGIN = 0.005
MIN_ANGLE_DEG = 120.0
APPLE_RANGE = (0.025, 0.045)
BASKET_RANGE = (0.020, 0.040)


def sample_delta(rng, first=None, radius=APPLE_RANGE):
    """Sample an azimuth, or the opposite sector of a previous accepted shift."""
    if first is None:
        azimuth = rng.uniform(-np.pi, np.pi)
    else:
        half_angle = np.deg2rad(180 - MIN_ANGLE_DEG)
        azimuth = np.arctan2(-first[1], -first[0]) + rng.uniform(
            -half_angle, half_angle
        )
    return rng.uniform(*radius) * np.array([np.cos(azimuth), np.sin(azimuth)])


def sample_layout(rng, first=None):
    """Both targets move. Their independent offsets are in tabletop coordinates."""
    return np.stack(
        [
            sample_delta(rng, None if first is None else first[i], radius)
            for i, radius in enumerate((APPLE_RANGE, BASKET_RANGE))
        ]
    )


def _vertices(scene, name):
    """All visual and collision vertices in the current world pose."""
    m, d = scene.model, scene.data
    parts = []
    for gid in np.flatnonzero(m.geom_bodyid == m.body(name).id):
        if m.geom_type[gid] != mj.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"Expected the HUMANO {name} mesh asset")
        mesh = m.geom_dataid[gid]
        lo = m.mesh_vertadr[mesh]
        vertices = m.mesh_vert[lo : lo + m.mesh_vertnum[mesh]]
        parts.append(vertices @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid])
    return np.concatenate(parts)


def apple_radius(scene):
    """Rotation-independent support bound, including the stem."""
    return float(
        np.linalg.norm(
            _vertices(scene, "apple") - scene.data.body("apple").xpos, axis=1
        ).max()
    )


def edge_gap(local_xy, size, radius):
    return float(np.min(np.asarray(size)[:2] * 0.5 - np.abs(local_xy)) - radius)


def _visible_pixels(renderer, scene):
    renderer.update_scene(scene.data, camera="ego")
    seg = renderer.render()
    geom = seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)
    bodies = scene.model.geom_bodyid[seg[geom, 0]]
    return tuple(
        int(np.sum(bodies == scene.model.body(name).id)) for name in ("apple", "basket")
    )


def _robot_state(scene, controller):
    """Exclude the object coordinates, but keep every robot DoF and tracker history."""
    d = scene.data
    return (
        d.qpos[scene.root_qadr : scene.root_qadr + 7].copy(),
        d.qvel[scene.root_vadr : scene.root_vadr + 6].copy(),
        d.qpos[scene.q_indices],
        d.qvel[scene.v_indices],
        d.qpos[scene.hand_q],
        d.qvel[scene.hand_v],
        d.ctrl.copy(),
        *controller.snapshot(),
    )


def _operation_audit(rows, side, grasp, release, clearance):
    """Only evaluate actions that actually occur in this independently initialized clip."""
    apples = np.stack([row["apple"] for row in rows])
    baskets = np.stack([row["basket"] for row in rows])
    body = np.stack([row["actual"][0] for row in rows])
    peak = max(r[("apple_left_N", "apple_right_N")[side]] for r in rows)
    lift = float(apples[:, 2].max() - apples[0, 2])
    gap = np.linalg.norm(apples[:, :2] - baskets[:, :2], axis=1)
    on_table = np.linalg.norm(apples[:, :3] - apples[0, :3], axis=1) <= 0.02
    finite = bool(np.isfinite(np.c_[apples, baskets, body]).all())
    delivery = (
        _settled_apple_delivery(rows, baskets, apples, release, short_audit=True)
        if finite
        else {"held": False, "passed": False}
    )
    # No moving target during the approach. Reject a hand nudging either object
    # out of position before picking up the fruit.
    approach = slice(0, grasp - 10)
    apple_drift = np.linalg.norm(apples[approach, :3] - apples[0, :3], axis=1).max()
    basket_drift = np.linalg.norm(baskets[:release, :2] - baskets[0, :2], axis=1).max()
    checks = {
        "finite": finite,
        "standing": bool(
            np.min(body[:, 2]) > 0.34
            and np.max(np.sum(body[:, 4:6] ** 2, axis=1)) < 0.30
        ),
        "undisturbed_approach": bool(apple_drift <= 0.01),
        "basket_target_stable": bool(basket_drift <= 0.01),
        "basket_apple_clearance": bool(finite and np.all(gap[on_table] >= clearance)),
        # basket_on_table includes hand release. A brief brush while placing
        # the fruit does not mean the basket left the table. Require release
        # at initialization and throughout the normal final delivery window.
        "basket_on_table": bool(
            rows[0]["basket_on_table"] and rows[-1]["basket_on_table"]
        ),
        "apple_lifted": bool(lift >= 0.04 and peak > 0.1),
        "apple_in_basket": delivery["passed"],
        "settled_delivery_hold": delivery["held"],
    }
    streak = best = 0
    for r in rows:
        streak = streak + 1 if r["basket_on_table"] and r["apple_in_basket"] else 0
        best = max(streak, best)
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "settled_delivery": delivery,
        "max_success_hold_ticks": best,
        "legacy_contact_task_passed": bool(best >= 10),
        "apple_lift_m": lift,
        "basket_drift_before_release_m": float(basket_drift),
        "basket_hand_peak_N": float(
            max(max(r["basket_left_N"], r["basket_right_N"]) for r in rows)
        ),
        "peak_robot_table_N": float(max(r["robot_table_N"] for r in rows)),
    }


class Parent:
    """Replay one certified parent once. Trials share no state after the cut."""

    def __init__(self, folder, index, data_root, onnx):
        self.folder, self.index = folder, index
        report, src = _validate_run_for_vla_export(folder)
        if not report.get("short_delivery_audit") or "p1a" in report:
            raise ValueError(
                "Expected a full Plan A episode with the short delivery audit"
            )
        self.report = report
        skill = load_l9_skill(data_root, report["episode_index"])
        self.side = int(skill["stages"]["apple_hand"])
        stages = report["stages"]
        self.start = k = stages["basket_release_frame"] + 28
        self.grasp = stages["apple_grasp_frame"] - k
        self.release = stages["apple_release_frame"] - k
        self.clearance = stages["min_basket_apple_clearance_m"]
        self.cmd, self.hand = src.command[k:], src.hand[k:]
        with np.load(folder / "reference_1d.npz") as archive:
            self.witness = archive["fk_witness"][k:]
        self.scene = s = build_l9_scene_from_report(skill, report, data_root)
        self.controller = c = Sparse5Controller(onnx, s)
        history = {}

        def remember_hand(scene, frame):
            if frame == k - 1:
                history["previous"] = _measured_hand_closure(scene)

        rows, _, _, _ = _replay_packets(
            s,
            c,
            s.snapshot(),
            sliding_windows(src.command, FUTURE),
            src.hand,
            stop_frame=k,
            observe_frame=remember_hand,
        )
        if not np.array_equal(
            np.stack([r["actual"][0] for r in rows]), src.measured[: k + 1]
        ):
            raise ValueError(f"Parent replay mismatch for {folder.name}")
        self.base = OperationStart(
            s.snapshot(), c.snapshot(), rows[-2]["actual"], history["previous"]
        )
        self.robot = _robot_state(s, c)
        self.ready = all(r["basket_on_table"] for r in rows[-5:]) and any(
            r["basket_table_N"] > 0 for r in rows[-5:]
        )
        self.centers = np.stack([rows[-1][key][:3] for key in ("apple", "basket")])
        self.origin = s.initial_anchors["table"][:3].copy()
        self.local = ((self.centers - self.origin) @ s.table_rot)[:, :2]
        self.radius = apple_radius(s)
        footprint = ((_vertices(s, "basket") - self.origin) @ s.table_rot)[:, :2]
        self.basket_bounds = np.stack((footprint.min(0), footprint.max(0)))
        self.heading = Rotation.from_euler(
            "z",
            [
                [_angle_difference(_yaw(self.cmd[t, 0]), _yaw(src.measured[k + t]))]
                for t in (self.grasp, self.release)
            ],
        )

    def geometry(self, deltas):
        s = self.scene
        deltas = joint_offsets(deltas)
        a, b = self.local + deltas
        if edge_gap(a, s.table_size, self.radius) < EDGE_MARGIN:
            return "apple_edge"
        if edge_gap(self.basket_bounds + deltas[1], s.table_size, 0.0) < EDGE_MARGIN:
            return "basket_edge"
        if np.linalg.norm(a - b) < self.clearance:
            return "clearance"
        return None

    def evaluate(self, rows):
        return _operation_audit(
            rows, self.side, self.grasp, self.release, self.clearance
        )

    def trial(self, deltas, renderer, dest, log):
        """Evaluate a joint layout. With dest=None perform a read-only regression."""
        s, c = self.scene, self.controller
        deltas = np.asarray(deltas, dtype=float)
        reason = self.geometry(deltas)
        if reason or not self.ready:
            return reason or "basket_unsettled"
        self.base.restore(s, c)
        changes = np.c_[deltas, np.zeros(2)] @ s.table_rot.T
        for qadr, shift in zip((s.apple_qadr, s.basket_qadr), changes, strict=True):
            s.data.qpos[qadr : qadr + 3] += shift
        mj.mj_forward(s.model, s.data)
        if not all(
            np.array_equal(a, b)
            for a, b in zip(self.robot, _robot_state(s, c), strict=True)
        ):
            raise RuntimeError(
                "Layout fork changed the initial robot or controller history"
            )
        contacts = s.contacts()
        if not s.basket_on_table(contacts) or contacts["apple_basket_contact"]:
            return "basket_unsettled"
        # Reject contact with any robot part, not just the two hand sensors.
        for contact in s.data.contact:
            a, b = s.geom_part[contact.geom1], s.geom_part[contact.geom2]
            if (a[0] >= 0 and b[1] in ("basket", "apple")) or (
                b[0] >= 0 and a[1] in ("basket", "apple")
            ):
                return "object_collision"
        log["apple_px"], log["basket_px"] = _visible_pixels(renderer, s)
        if log["apple_px"] < 40 or log["basket_px"] == 0:
            return "visibility"
        start = OperationStart(
            s.snapshot(), c.snapshot(), self.base.previous_kp, self.base.previous_hand
        )
        shifts = self.heading.apply(changes)
        cmd, witness, ik = retarget_operation(
            s, self.cmd, self.witness, self.grasp, self.release, self.side, shifts
        )
        log["ik"] = ik
        if ik["grasp_error_m"] > MAX_WRIST_ERROR:
            return "grasp_projection"
        if ik["release_error_m"] > MAX_WRIST_ERROR:
            return "release_projection"

        packets = sliding_windows(cmd, FUTURE)
        fingers = AppleFingerContacts(s, self.side, self.grasp)
        replay = _replay_packets(
            s,
            c,
            start.physics,
            packets,
            self.hand,
            prefix=start.prefix(),
            observe_frame=fingers,
        )
        observations, _, loads, _ = replay
        task = self.evaluate(observations)
        peak = float(loads.max())
        ticks = SETTLED_DELIVERY_EXTRA_TICKS
        log.update(contacts=fingers.report(), table_N=task["peak_robot_table_N"])
        if not task["passed"]:
            return ",".join(
                name for name, passed in task["checks"].items() if not passed
            )
        if peak > 1.0 or log["table_N"] > 1.0:
            return "contact"
        if not measure_stance(observations, ticks)["passed"]:
            return "terminal_stance"
        cert = _fk_certificate_1d(s, cmd, witness)
        if not cert["passed"]:
            return "fk"
        vla = _audit_vla_roundtrip(
            s, c, start.physics, cmd, self.hand, self.evaluate, prefix=start.prefix()
        )
        vla.update(start_frame=0, scope="operation")
        if not vla["passed"] or any(
            v["robot_table_peak_50hz_N"] > 1 for v in vla["variants"].values()
        ):
            return "operation_replay"
        stance = stance_results(observations, vla, ticks, 0)
        if not stance["passed"]:
            return "operation_stance"
        repeat = _replay_packets(
            s, c, start.physics, packets, self.hand, prefix=start.prefix()
        )
        if not _same_replay(replay[:3], repeat[:3]):
            return "non_deterministic"
        if dest is None:
            return "ok"
        info = {
            "parent_case": self.folder.name,
            "parent_episode_index": self.index,
            "start_frame": self.start,
            "same_state": True,
            "apple_delta_table_xy_m": deltas[0].tolist(),
            "basket_delta_table_xy_m": deltas[1].tolist(),
            "target_shifts_cmd_m": shifts.tolist(),
            "apple_center_w": observations[0]["apple"][:3].tolist(),
            "basket_center_w": observations[0]["basket"][:3].tolist(),
            **log,
        }
        inherited = (
            "task",
            "episode_index",
            "instruction",
            "randomization",
            "settled_delivery",
            "short_delivery_audit",
            "delivery_hold_ticks",
            "delivery_audit_only_ticks",
        )
        report = {key: self.report[key] for key in inherited}
        report.update(
            mode=TABLETOP_MODE,
            p1a=info,
            search_backend="onnx_cpu",
            stages={
                k: v
                for k, v in self.report["stages"].items()
                if not k.endswith("_shift_xy_m")
            },
            deterministic=True,
            accepted=True,
            reference_certificate=cert,
            replay=task,
            terminal_stance={"enabled": True, "final": stance},
            vla_replay=vla,
            interfoot_peak_200hz_N=peak,
        )
        dest.mkdir(parents=True, exist_ok=True)
        start.save(dest / START_FILE)
        _save_accepted_reference(
            dest, cmd, witness, self.hand, observations, vla_summary=vla
        )
        (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return "ok"


def collect_pair(folder, index, *, out, data_root, onnx, seed, max_attempts):
    """Admit complete families with two distinct joint tabletop layouts."""
    started = time.monotonic()
    folder = Path(folder)
    rng = np.random.default_rng([seed, index])
    gc.collect()
    parent = Parent(folder, index, data_root, onnx)
    attempts, accepted, filtered = [], [], {}
    result = {
        "parent": folder.name,
        "index": index,
        "attempts": attempts,
        "filtered": filtered,
    }
    with mj.Renderer(
        parent.scene.model, height=EGO_HEIGHT, width=EGO_WIDTH
    ) as renderer:
        renderer.enable_segmentation_rendering()
        result["parent_apple_px"], result["parent_basket_px"] = _visible_pixels(
            renderer, parent.scene
        )
        if (
            parent.ready
            and result["parent_apple_px"] >= 40
            and result["parent_basket_px"]
        ):
            for _ in range(128):
                if len(accepted) == 2 or len(attempts) >= max_attempts:
                    break
                shifts = sample_layout(rng, accepted[0][0] if accepted else None)
                reason = parent.geometry(shifts)
                if reason:
                    filtered[reason] = filtered.get(reason, 0) + 1
                    continue
                dest = out / "runs" / f"{folder.name}_p1a_{len(accepted) + 1}"
                trial = {
                    "apple_delta_table_xy_m": shifts[0].tolist(),
                    "basket_delta_table_xy_m": shifts[1].tolist(),
                }
                t = time.monotonic()
                trial["reason"] = parent.trial(shifts, renderer, dest, trial)
                trial["elapsed_s"] = round(time.monotonic() - t, 3)
                attempts.append(trial)
                if trial["reason"] == "ok":
                    accepted.append((shifts, str(dest.resolve())))
    result.update(
        accepted_run_dirs=[path for _, path in accepted] if len(accepted) == 2 else [],
        wall_time_s=round(time.monotonic() - started, 3),
    )
    return result
