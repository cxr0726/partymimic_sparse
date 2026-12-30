"""Physics feedback and independent replay for the single-target task."""

from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from partymimic.g1.g1_constants import motor_of

from ..controller import Sparse5Controller
from ..ik import rotation
from ..l9.apple_approach import apple_probe_states, best_probe_index, grasp_quality
from ..l9.collector import _wrist_residual
from ..l9.placement import APPLE_GRASP_CONTACT_WINDOW, apple_grasp_span_geometry
from ..refinement import FrozenTrials, Trial
from ..t2.grasp_check import AXES, DIAGONALS, perturb
from ..t2.metrics import _grip_sample
from ..t2.replay import certify as certify_replay
from .approach import walk_to_pick
from .candidates import apple_candidates, clear_apple_view, rank, side_candidates
from .closure import (
    MAX_PRE_SHIFT,
    ClosureLimits,
    closure_state,
    grasp_band,
    retime_closure,
    validate_window,
)
from .plan import EDGE, make_plan, reset_station
from .scene import SingleScene
from .side_repair import adjust_grip, clear_bottle, corrections, early_contact

MIN_PROBES = 3
ALL_PROBES = 4
MAX_SLIP_M = 0.015


def palm_limit(asset):
    return 0.026 if asset == "apple" else 0.014


def monitor(scene):
    """Read forces on thumb, index, middle, palm, other surfaces, table and two feet."""
    m = scene.model
    target = scene.object_id
    table = m.body("table").id
    base = m.body("pelvis").id
    robot = m.body_rootid == base
    groups = {}
    for k in range(m.nbody):
        name = m.body(k).name
        if name.startswith("right_hand_"):
            groups[k] = {"thumb": 0, "index": 1, "middle": 2}.get(name.split("_")[2], 3)
        else:
            groups[k] = 4
    ground = m.geom("ground").id
    feet = {
        m.body(side + "_ankle_roll_link").id: 6 + j
        for j, side in enumerate(["left", "right"])
    }
    wrench = np.zeros(6)
    speed = np.array([motor_of(j)[1] for j in scene.robot.joint_names])
    geoms = np.flatnonzero((m.geom_bodyid == target) & (m.geom_contype != 0))
    palm = m.geom("right_dex3_palm_collision").id
    fingers = {m.jnt_bodyid[j] for j in m.actuator_trnid[scene.hand_act[1], 0]}
    grip_geometry = palm, set(geoms), fingers
    weight = m.body_mass[target] * np.linalg.norm(m.opt.gravity)

    def bottom():
        d = scene.data
        low = np.inf
        for g in geoms:
            axis = d.geom_xmat[g].reshape(3, 3)[2]
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
                dz = (
                    -np.linalg.norm(axis[:2]) * m.geom_size[g, 0]
                    - abs(axis[2]) * m.geom_size[g, 1]
                )
            else:
                i = m.geom_dataid[g]
                if i < 0:
                    raise ValueError("Missing collision mesh")
                a = m.mesh_vertadr[i]
                dz = (m.mesh_vert[a : a + m.mesh_vertnum[i]] @ axis).min()
            low = min(low, d.geom_xpos[g, 2] + dz)
        return low - scene.table_top_z

    def loads(sc):
        d = sc.data
        v = np.zeros(8)
        support = 0.0
        for j, c in enumerate(d.contact):
            a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if target in (a, b):
                other = c.geom1 if b == target else c.geom2
                index = 3 if other == palm else groups[m.geom_bodyid[other]]
            elif table in (a, b) and (robot[a] or robot[b]):
                index = 5
            elif ground in (c.geom1, c.geom2) and (a in feet or b in feet):
                index = feet.get(a, feet.get(b))
            else:
                continue
            mj.mj_contactForce(m, d, j, wrench)
            v[index] += max(0, wrench[0])
            if index <= 3:
                # Contact forces act on geom2 in the contact frame. Include friction.
                support += (1 if b == target else -1) * (
                    c.frame.reshape(3, 3)[:, 2] @ wrench[:3]
                )
        return np.concatenate(
            (
                v,
                np.abs(d.qvel[sc.v_indices]) / speed,
                [support / weight, np.abs(d.qvel[sc.hand_v]).max()],
            )
        )

    def observe(sc, forces):
        d = sc.data
        row = {
            "actual": sc.keypoints(),
            "obj": np.r_[d.xpos[target], d.xquat[target]],
            "grip": _grip_sample(sc, *grip_geometry)
            if forces[:, :4].max() > 0.1
            else (0.5, 0),
            "clearance": bottom(),
            "state": d.qpos.copy(),
            "up": d.xmat[base, 8],
        }
        if sc.asset == "apple":
            row.update(
                apple=row["obj"], apple_right_N=float(forces[:, :4].sum(axis=1).mean())
            )
        return row

    return loads, observe


def residual(plan, rows):
    sample = rows[plan.close - 7 : plan.close]
    actual = np.array([r["actual"] for r in sample])
    target = actual.copy()
    w = actual[:, 3]
    desired = grasp_band(plan, "apple" in sample[0])
    obj = np.array([r["obj"] for r in sample])
    target[:, 3, :3] = (
        obj[:, :3]
        + rotation(obj[:, 3:]).apply(desired)
        - rotation(w[:, 3:]).apply(plan.cavity)
    )
    return _wrist_residual(actual, target, 3, len(sample) - 1)


def contacts(loads):
    """Count fingers simultaneously at 200 Hz, before any decimation."""
    thumb, index, middle = np.moveaxis(loads[:, :, :3] > 0.1, -1, 0)
    return thumb & (index | middle), thumb & index & middle


def metrics(scene, plan, trial, *, closure=None, nominal_close=None):
    poses = np.stack([r["actual"] for r in trial.rows])
    obj = np.stack([r["obj"] for r in trial.rows])
    bottom = np.array([r["clearance"] for r in trial.rows])
    f = trial.loads
    opposed, triple = contacts(f)
    valid = opposed.any(1) & (f[:, :, 4].max(1) < 0.05) & (bottom >= 0.05)
    drift = float(np.linalg.norm(obj[-50:, :3] - obj[-1, :3], axis=1).max())
    end_hold = int(np.flip(valid).cumprod().sum())
    grip = np.array([r["grip"] for r in trial.rows])
    lifted = np.flatnonzero(valid & (np.arange(len(valid)) >= plan.close))
    slip = None
    gap = None
    wrist = poses[:, 3]
    if len(lifted):
        lift = int(lifted[0])
        keep = opposed[lift:].ravel()
        gap = int(np.diff(np.flatnonzero(np.r_[True, keep, True])).max() - 1)
        # Track the same material point in the hand, including during the lift.
        # The carton body origin is on the bottom of the carton.
        center = obj[:, :3] + rotation(obj[:, 3:]).apply(
            [0, 0, 0.092 if scene.asset == "milk" else 0]
        )
        local = rotation(wrist[:, 3:]).inv().apply(center - wrist[:, :3])
        slip = float(
            np.percentile(np.linalg.norm(local[lift:] - local[lift], axis=1), 90)
        )
    err = residual(plan, trial.rows)
    tick = plan.reach - 1
    vel = np.diff(poses[:, 3, :3], axis=0) * 50
    ascent = slice(tick, plan.close)
    table = float(f[:, :, 5].max())
    up = min(row["up"] for row in trial.rows)
    speed = f[:, :, 8:37].max(axis=(0, 1))
    # 8 force columns, 29 normalized SDK joint speeds and the Dex3 peak.
    # SDK positions 22 through 28 are the right arm.
    leg_support = f[:, :, 6:8].mean(1)
    limits = np.array([motor_of(j)[1] for j in scene.robot.joint_names])
    arm = f[ascent, :, 8 + 22 : 8 + 29]
    refvel = np.diff(plan.q[:, 7:], axis=0) * 50.0
    dist = np.linalg.norm(poses[:, 4:, :2] - poses[tick, 4:, :2], axis=2)
    feet = poses[tick, 4:, :2]
    if nominal_close is None:
        nominal_close = plan.close
    state = closure_state(
        plan,
        poses,
        obj,
        plan.close,
        apple=scene.asset == "apple",
        nominal_close=nominal_close,
    )
    failed = closure.failures(state) if closure is not None else []
    r = {
        "palm_m": float(np.median(grip[-50:, 0])),
        "palm_p90_m": float(np.percentile(grip[-50:, 0], 90)),
        "four_links": float(np.mean(grip[-50:, 1] >= 4)),
        "mean_links": float(np.mean(grip[-50:, 1])),
        "support_weight": float(f[-50:, :, -2].mean()),
        "three_finger": float(triple[-50:].mean()),
        "opposed": float(opposed[-50:].mean()),
        "slip_p90_m": slip,
        "gap_substeps": gap,
        "palm_tilt_deg": float(
            np.degrees(
                np.arccos(
                    np.clip(
                        -rotation(wrist[plan.close - 1, 3:]).apply([0, 1, 0])[2],
                        -1.0,
                        1.0,
                    )
                )
            )
        ),
        "clearance": float(bottom[-50:].min()),
        "hold": end_hold,
        "drift": drift,
        "collision": table,
        "residual": err.tolist(),
        "upright": float(up),
        "pelvis_gap": float(EDGE - poses[tick, 0, 0]),
        "ankle_gap": float(EDGE - feet[:, 0].mean()),
        "peak_speed_ratio": float(speed.max()),
        "fast_joint": scene.robot.joint_names[int(np.argmax(speed))],
        "peak_hand_rad_s": float(f[:, :, -1].max()),
        "min_support": float(leg_support[tick:].min()),
        "max_foot_xy_m": float(dist[tick:].max()),
        "reach_peak_m_s": float(np.linalg.norm(vel[ascent], axis=1).max()),
        "reach_peak_rad_s": float(np.max(arm * limits[22:])),
        "reach_peak_ratio": float(arm.max()),
        "arm_peak_ratio": float(speed[22:].max()),
        "ref_reach_peak_rad_s": float(np.abs(refvel[ascent, 22:]).max()),
        "wrist_accel_p95": float(
            np.percentile(np.linalg.norm(np.diff(vel[ascent], axis=0) * 50, axis=1), 95)
        ),
        "peak_ratio_ref": float(np.max(np.abs(refvel) / limits)),
        "preclose_shift_m": state["shift_m"],
        "closure": {**state, "failures": failed, "offset": plan.close - nominal_close},
        "ticks": len(poses),
        "close": plan.close,
        "reach": plan.reach,
    }
    if scene.asset == "apple":
        section = slice(*(plan.close + i for i in APPLE_GRASP_CONTACT_WINDOW))
        early = {
            "opposed_ticks": int(opposed[section].any(1).sum()),
            "three_finger_ticks": int(triple[section].any(1).sum()),
        }
        r["apple_quality"] = grasp_quality(
            trial.rows,
            plan.close,
            len(trial.rows),
            1,
            apple_grasp_span_geometry(scene, 1),
            early,
        )
    checks = {
        "hold": end_hold >= 100,
        "slip": slip is not None and slip <= MAX_SLIP_M,
        "opposition_gap": gap is not None and gap <= 8,
        "opposition_duty": r["opposed"] >= 0.98,
        "load": 0.9 < r["support_weight"] < 1.1,
        "drift": drift < 0.01,
        "table": table < 0.05,
        "upright": up > 0.70,
        "double_support": r["min_support"] > 1,
        "motor_speed": speed.max() <= 1.0,
        "reference_speed": r["peak_ratio_ref"] <= 1.0,
        "foot_drift": r["max_foot_xy_m"] < 0.05,
        "preclose_shift": r["preclose_shift_m"] < MAX_PRE_SHIFT,
    }
    r["failures"] = [name for name, passed in checks.items() if not passed]
    r["failures"].extend("closure_" + name for name in failed)
    r["retained"] = not r["failures"]
    # A successful disturbance trial may be shallower than a training label.
    # Enforce the depth and multi-digit wrap on the unperturbed labels.
    r["ok"] = bool(
        r["retained"]
        and r["three_finger"] >= 0.8
        and r["palm_p90_m"] <= palm_limit(scene.asset)
    )
    return r


def setup(layout, model, *, level_reset=False):
    s = SingleScene(layout.asset, layout.height, layout.object_xy(), layout.yaw)
    reset_station(s, layout, level_reset=level_reset)
    return s, Sparse5Controller(model, s)


def _probe_report(result):
    return {
        k: result[k]
        for k in (
            "retained",
            "failures",
            "preclose_shift_m",
            "hold",
            "collision",
            "slip_p90_m",
            "palm_m",
            "three_finger",
            "gap_substeps",
            "drift",
        )
    }


def wrist_probes(sim, plan, trial, directions, radius):
    """Only test perturbed references, never save them as training commands."""
    scene = sim.cache.scene
    scene.restore(sim.cache.initial_state)
    root = np.vstack(
        [scene.keypoints()[0]] + [row["actual"][0] for row in trial.rows[:-1]]
    )
    heading = rotation(root[:, 3:]).as_euler("ZYX")[:, 0]
    yaw = Rotation.from_euler("z", heading[:, None])
    checks = {}
    for name, direction in directions.items():
        cmd = perturb(plan.cmd, yaw, plan.close, radius * np.asarray(direction))
        observed = sim.run(cmd, plan.hand)
        checks[name] = _probe_report(metrics(scene, plan, observed))
    return checks


def apple_probes(sim, plan, branches=None):
    """As in L9, move the physical apple, keeping the entire command fixed."""
    scene, controller = sim.cache.scene, sim.cache.controller
    checks = {}
    states = apple_probe_states(scene, sim.cache.initial_state)
    for offset, state in states:
        # Each shifted apple has its own initial physical history. Never move
        # the apple in an already simulated nominal state. A first candidate
        # for this offset still executes the entire walk.
        key = tuple(offset)
        branch = branches.get(key) if branches is not None else None
        if branch is None or not branch.cache.compatible(scene, controller, state):
            branch = FrozenTrials(
                scene, controller, state, sim.measure_loads, sim.observe
            )
            if branches is not None:
                branches[key] = branch
        points = (plan.reach - controller.future,) if branches is not None else ()
        observed = branch.run(plan.cmd, plan.hand, checkpoints=points)
        result = _probe_report(metrics(scene, plan, observed))
        if branches is not None:
            result["resumed_at"] = observed.resumed_at
        checks[str(offset)] = dict(table_xy_m=offset, **result)
    return checks


def audit_stability(scene, controller, initial, plan, trial):
    """Independent reference perturbations after freezing the selected label."""
    sim = FrozenTrials(scene, controller, initial, *monitor(scene))
    sim.run(
        plan.cmd,
        plan.hand,
        stop=plan.close,
        checkpoints=(plan.close - 25 - controller.future,),
    )
    return {
        f"{mm}mm": wrist_probes(sim, plan, trial, {**AXES, **DIAGONALS}, mm / 1000)
        for mm in (10, 20)
    }


def robust_rank(report):
    """For nominally secure grasps prefer retention, then smaller pushes.

    Compare the worst horizontal push across all five runs, then nominal
    push. Use mm bins so tiny settling differences don't override wrap.
    """
    return (
        -report["passed_2cm"],
        round(1000 * report["worst_preclose_shift_m"]),
        round(1000 * report["preclose_shift_m"]),
        rank(report),
    )


def balanced_rank(report, asset):
    """Keep the largest margin to the existing push, slip and depth limits."""
    worst = max(
        report["worst_preclose_shift_m"] / MAX_PRE_SHIFT,
        report["slip_p90_m"] / MAX_SLIP_M,
        report["palm_p90_m"] / palm_limit(asset),
    )
    return (
        -report["passed_2cm"],
        worst,
        report["worst_preclose_shift_m"],
        report["palm_p90_m"],
    )


def _probe(sim, plan, trial, report, *, balanced, branches=None):
    """Apply the same four perturbations during search and CPU remeasurement."""
    asset = sim.cache.scene.asset
    if asset == "apple":
        probes = apple_probes(sim, plan, branches)
    else:
        probes = wrist_probes(
            sim,
            plan,
            trial,
            {a: AXES[a] for a in ("front", "back", "left", "right")},
            0.02,
        )
    if len(probes) != ALL_PROBES:
        raise ValueError("Expected four independent grasp probes")
    count = sum(p["retained"] for p in probes.values())
    report.update(
        probe_kind="apple_xy" if asset == "apple" else "wrist_xy",
        probes_2cm=probes,
        passed_2cm=count,
        worst_preclose_shift_m=max(
            report["preclose_shift_m"],
            *(p["preclose_shift_m"] for p in probes.values()),
        ),
    )
    if balanced:
        report["worst_limit_fraction"] = balanced_rank(report, asset)[1]
    return count


def _select(
    sim,
    base,
    rounds,
    *,
    robust=False,
    balanced=False,
    require_all=False,
    repair_side=False,
    heading=0.0,
    closure=None,
    close_window=0,
    reuse_apple_prefix=False,
):
    if robust and balanced:
        raise ValueError("Choose either push-priority or balanced scoring")
    validate_window(closure, close_window)
    minimum = ALL_PROBES if require_all else MIN_PROBES
    scene = sim.cache.scene
    apple = scene.asset == "apple"
    trials = []
    checkpoints = tuple(
        base.close - window - sim.cache.controller.future for window in (44, 38, 25)
    )
    branches = None
    if apple and reuse_apple_prefix:
        # Smooth wrist corrections may diverge at reach, earlier than the
        # closure snapshots. FrozenPrefixes checks every consumed packet.
        checkpoints += (base.reach - sim.cache.controller.future,)
        branches = {}

    if close_window:
        checkpoints += (base.close - close_window,)

    def evaluate(name, plan):
        trial = sim.run(plan.cmd, plan.hand, checkpoints=checkpoints)
        report = metrics(scene, plan, trial, closure=closure, nominal_close=base.close)
        report.update(name=name, resumed_at=trial.resumed_at, nominal_ok=report["ok"])
        if repair_side and scene.asset == "bottle":
            report["early_contact"] = early_contact(plan, trial.loads)
        trials.append((plan, trial, report))
        return trial

    def run(name, plan):
        return evaluate(name, clear_apple_view(scene, plan) if apple else plan)

    original = run("source", base)
    if rounds:
        if apple:
            apple_candidates(scene, base, original, run, rounds)
        else:
            seed, observed, propose = base, original, run
            if (
                repair_side
                and scene.asset == "bottle"
                and not trials[0][2]["nominal_ok"]
            ):
                cleared = clear_bottle(scene, base, original, heading)
                if cleared is not None:

                    def detour(name, candidate):
                        return run("detour_" + name, candidate)

                    measured = detour("source", cleared)
                    if early_contact(cleared, measured.loads) is None:
                        seed, observed, propose = cleared, measured, detour
            side_candidates(scene, seed, observed, propose, rounds, residual)

    # Keep the original trials for the wrist corrections above. Retry only
    # missed closure gates, without reapplying the apple detour to the wrist.
    if close_window:
        for plan, _, report in trials.copy():
            if report["closure"]["failures"] or "preclose_shift" in report["failures"]:
                alt = retime_closure(sim, plan, closure, close_window)
                if alt is not None:
                    evaluate(f"{report['name']}_close{alt.close - base.close:+d}", alt)

    ranked = sorted(
        (item for item in trials if item[2]["nominal_ok"]), key=lambda c: rank(c[2])
    )
    if ranked and (robust or balanced):
        for item in ranked:
            _probe(sim, *item, balanced=balanced, branches=branches)
        selected = min(
            ranked,
            key=lambda c: (
                balanced_rank(c[2], scene.asset) if balanced else robust_rank(c[2])
            ),
        )
    elif ranked:
        counts = (
            _probe(sim, *item, balanced=False, branches=branches) for item in ranked
        )
        selected = ranked[best_probe_index(counts, ALL_PROBES)]
    else:
        selected = min(
            trials, key=lambda c: (not c[2]["retained"], -c[2]["hold"], c[2]["palm_m"])
        )
    # Leave every stable pick unchanged. A failed probe supplies the direction
    # of the correction only. Every new candidate starts from the same seed.
    seed, _, report = selected
    if (
        repair_side
        and rounds
        and scene.asset in ("bottle", "milk")
        and report["nominal_ok"]
        and report["passed_2cm"] < ALL_PROBES
    ):
        for delta, tilt in corrections(scene.asset, report["probes_2cm"]):
            alt = adjust_grip(scene, seed, heading, delta, tilt)
            label = "_".join(str(x) for x in (*delta, *tilt))
            evaluate(f"{report['name']}_adjust_{label}", alt)
            candidate = trials[-1]
            check = candidate[2]
            check["adjustment"] = {"translation_mm": delta, "tilt_deg": tilt}
            if not check["nominal_ok"]:
                continue
            count = _probe(sim, *candidate, balanced=balanced)
            if count > selected[2]["passed_2cm"]:
                selected = candidate
            if count == ALL_PROBES:
                break
    plan, trial, r = selected
    for index, (_, _, candidate) in enumerate(trials):
        candidate.update(
            trial_index=index,
            selected=candidate is r,
            probe_minimum=minimum,
            ok=bool(
                candidate["nominal_ok"] and candidate.get("passed_2cm", 0) >= minimum
            ),
        )
    logs = [v for _, _, v in trials if v is not r] + [r]
    return plan, trial, logs


def _remeasure(sim, plan, selected, *, closure, nominal_close, balanced):
    """Replay a frozen winner without repeating IK, apple detours or retiming."""
    scene = sim.cache.scene
    # The fresh CPU cache is shared only with its own wrist perturbations.
    trial = sim.run(
        plan.cmd,
        plan.hand,
        checkpoints=(plan.close - 25 - sim.cache.controller.future,),
    )
    if trial.resumed_at:
        raise RuntimeError("CPU verification must start at the layout reset")
    result = metrics(scene, plan, trial, closure=closure, nominal_close=nominal_close)
    result.update(
        name=selected["name"],
        trial_index=selected["trial_index"],
        selected=True,
        resumed_at=0,
        search_result=selected,
        nominal_ok=result["ok"],
        probe_minimum=selected["probe_minimum"],
    )
    if "adjustment" in selected:
        result["adjustment"] = selected["adjustment"]
    if "early_contact" in selected:
        result["early_contact"] = early_contact(plan, trial.loads)
    if result["nominal_ok"]:
        count = _probe(sim, plan, trial, result, balanced=balanced)
        result["ok"] = bool(count >= result["probe_minimum"])
    return trial, result


def search(
    s,
    c,
    layout,
    *,
    rounds=2,
    fast=False,
    tempo=1.0,
    approach_scale=1.0,
    station=None,
    level_reset=False,
    reuse_apple_prefix=False,
    certify=True,
    certifier=None,
    robust=False,
    balanced=False,
    require_all=False,
    repair_side=False,
    closure: ClosureLimits | None = None,
    close_window=0,
):
    """Fit a planted pick or walk and pick. Certify from reset using CPU ONNX.

    With a separate certifier, keep the search winner's commands fixed and
    return the CPU measurements for every candidate that enters certification.
    A rejected search returns its diagnostic trial only. Never export failures.
    """
    if rounds < 0:
        raise ValueError("Expected a nonnegative number of refinement rounds")
    if certifier is not None and not certify:
        raise ValueError("A certifier requires certify=True")
    if certifier is None:
        certifier = c
    if c.scene is not s or certifier.scene is not s:
        raise ValueError("Both controllers must use the search scene")
    if certify:
        session = getattr(certifier, "session", None)
        if session is None or session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("Certification requires a CPU ONNX controller")
        if certifier.future != 10 or c.future != certifier.future:
            raise ValueError("Both controllers must use the same 10-tick preview")
    yaw = rotation(s.initial_anchors[s.asset][3:]).as_euler("xyz")[2]
    if (
        not np.isclose(np.cos(yaw - layout.yaw), 1.0, atol=1e-10, rtol=0)
        or s.asset != layout.asset
        or s.table_top_z != layout.height
        or not np.allclose(s.initial_anchors[s.asset][:2], layout.object_xy())
    ):
        raise ValueError("Scene target or table does not match the requested layout")
    if level_reset and station is not None:
        raise ValueError("Level reset is only defined for a planted start")
    reset_station(s, layout, level_reset=level_reset)
    initial = s.snapshot()
    callbacks = monitor(s)
    sim = FrozenTrials(s, c, initial, *callbacks)
    if station is None:
        base = make_plan(
            s,
            layout,
            s.anchors()[layout.asset],
            tempo=tempo,
            fast=fast,
            approach_scale=approach_scale,
        )
        station_info = {"walk_ticks": 0}
    else:
        base, station_info = walk_to_pick(
            s, c, layout, station, tempo=tempo, fast=fast, approach_scale=approach_scale
        )
    plan, trial, logs = _select(
        sim,
        base,
        rounds,
        robust=robust,
        balanced=balanced,
        require_all=require_all,
        repair_side=repair_side,
        heading=layout.heading,
        closure=closure,
        close_window=close_window,
        reuse_apple_prefix=reuse_apple_prefix,
    )
    r = logs[-1]
    summary = {
        "candidates": len(logs),
        "nominal_ok": sum(row["nominal_ok"] for row in logs),
        "resumed_candidates": sum(row["resumed_at"] > 0 for row in logs),
        "reused_ticks": sum(row["resumed_at"] for row in logs),
        "accepted": r["ok"],
    }
    # Even on CPU-only searches with this optimization, remeasure all five
    # frozen commands from their own reset, outside the search caches.
    recheck = r["ok"] and (
        certifier is not c or (certify and reuse_apple_prefix and s.asset == "apple")
    )
    if recheck:
        trial, r = _remeasure(
            FrozenTrials(s, certifier, initial, *callbacks),
            plan,
            r,
            closure=closure,
            nominal_close=base.close,
            balanced=balanced,
        )
        logs[-1] = r
    r["search_summary"] = summary
    r["station"] = station_info
    # Independent physical replay and both known-label VLA chunk clocks.
    if certify and r["ok"]:
        measure, observe = callbacks

        def evaluate(scene, controller, steps):
            rows = []
            loads = []
            substeps = []

            def record(sc, _):
                substeps.append(measure(sc))

            for window, hand in steps:
                substeps.clear()
                scene.step(controller.act(window), hand, substep_observer=record)
                loads.append(np.stack(substeps))
                rows.append(observe(scene, loads[-1]))
            result = metrics(
                scene,
                plan,
                Trial(rows, np.stack(loads), 0),
                closure=closure,
                nominal_close=base.close,
            )
            return {"accepted": result["ok"], **result}

        checks = certify_replay(
            s,
            certifier,
            initial,
            plan.cmd,
            plan.hand,
            plan.q,
            evaluate,
            expected_qpos=np.stack([row["state"] for row in trial.rows]),
        )
        r["certificates"] = checks
        r["ok"] = bool(r["ok"] and checks["accepted"])
    r["cpu_recheck"] = r["ok"] if recheck else None
    return plan, trial, logs
