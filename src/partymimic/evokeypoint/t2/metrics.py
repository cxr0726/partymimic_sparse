"""T2 release geometry and independent checks on the 200 Hz physical rollout."""

import mujoco as mj
import numpy as np

from ..skill import FPS
from .scene import BOX_BOTTOM

TOLERANCE_M = 0.01  # HuScale physical_success.py, full_object_containment
HOLD_TICKS = 10
DELIVERY_GATES = ("retained", "strict")
RETENTION_TICKS = FPS
MAX_BOTTOM_GAP_TICKS = 2
IGNORE, FEET, TABLE, BOX, RIGHT, OTHER, BOTTOM, OUTSIDE = range(8)


def containment(scene):
    """Evaluate HuScale's open-top contract in our box-bottom frame.

    As in success_geometry.material_points, include both the visual mesh and
    all collision cylinders. The vertical check is on the lowest point only.
    """
    m, d = scene.model, scene.data
    box = d.body("box")
    axes = box.xmat.reshape(3, 3)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for g in np.flatnonzero(m.geom_bodyid == m.body("bottle").id):
        center = (d.geom_xpos[g] - box.xpos) @ axes
        basis = d.geom_xmat[g].reshape(3, 3).T @ axes
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            xyz = m.mesh_vert[start : start + m.mesh_vertnum[mesh]] @ basis + center
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
            # Exact projection of the two end disks onto each box axis.
            radius, half = m.geom_size[g, :2]
            extent = radius * np.linalg.norm(basis[:2], axis=0) + half * np.abs(
                basis[2]
            )
            lo, hi = center - extent, center + extent
        else:
            raise ValueError("Unexpected T2 bottle geometry")
        low, high = np.minimum(low, lo), np.maximum(high, hi)
    lower, upper = scene.box_bounds
    inside = (
        np.all(low >= lower - TOLERANCE_M)
        and np.all(high[:2] <= upper[:2] + TOLERANCE_M)
        and low[2] <= upper[2] + TOLERANCE_M
    )
    return {
        "type": "full_object_containment",
        "passed": bool(inside),
        "tolerance_m": TOLERANCE_M,
        "observed_bounds_m": [low.tolist(), high.tolist()],
        "required_bounds_m": scene.box_bounds.tolist(),
    }


def _channels(scene):
    """Map unordered geom pairs to mutually exclusive normal-force channels."""
    parts, names = zip(*scene.geom_part, strict=True)
    parts, names = np.array(parts), np.array(names)
    robot = parts >= 0
    bottle = names == "bottle"
    table = np.isin(names, ["source_table", "target_table"])
    pairs = np.zeros_like(scene.interfoot_pairs, dtype=np.uint8)
    pairs[scene.interfoot_pairs] = FEET
    pairs[np.ix_(robot, table)] = TABLE
    pairs[np.ix_(robot, names == "box")] = BOX
    pairs[np.ix_(robot, bottle)] = OTHER
    pairs[np.ix_((parts == 3) & (names == "right"), bottle)] = RIGHT
    pairs[bottle, scene.model.geom(BOX_BOTTOM).id] = BOTTOM
    pairs[np.ix_(bottle, table | (names == "world"))] = OUTSIDE
    return np.maximum(pairs, pairs.T)


def _loads(scene, pairs):
    # Under T2's elliptic friction cone the first force is the normal load,
    # exactly as returned by mj_contactForce. Inactive contacts have address -1.
    contact = scene.data.contact
    channels = pairs[contact.geom[:, 0], contact.geom[:, 1]]
    addr = contact.efc_address
    use = (channels != IGNORE) & (addr >= 0)
    normal = np.maximum(0.0, scene.data.efc_force[addr[use]])
    return np.bincount(channels[use], weights=normal, minlength=8)


def _retention_ticks(free_in_box, bottom):
    """Count back to a real landing, tolerating brief solver gaps while rolling."""
    ticks = gap = 0
    for i, (inside, contact) in enumerate(
        zip(free_in_box[::-1], bottom[::-1], strict=True), start=1
    ):
        if not inside:
            break
        if contact:
            ticks, gap = i, 0
        else:
            gap += 1
            if gap > MAX_BOTTOM_GAP_TICKS:
                break
    return ticks


def _assess(scene, roots, bottles, peaks, initial_z, *, delivery_gate="strict"):
    """Assess contact continuity at 50 Hz using maxima over *all* substeps."""
    if delivery_gate not in DELIVERY_GATES:
        raise ValueError(f"Unknown T2 delivery gate: {delivery_gate}")
    box = scene.data.body("box")
    local = (bottles - box.xpos) @ box.xmat.reshape(3, 3)
    over = np.all(
        (local[:, :2] >= scene.box_bounds[0, :2])
        & (local[:, :2] <= scene.box_bounds[1, :2]),
        axis=1,
    )
    held = peaks[:, RIGHT] > 0.1
    lifted = np.flatnonzero(held & (bottles[:, 2] >= initial_z + 0.05))
    start = int(lifted[0]) if lifted.size else len(peaks)
    arrivals = np.flatnonzero(over[start:] & held[start:])
    arrival = start + int(arrivals[0]) if arrivals.size else len(peaks)
    # Permit brief solver contact gaps, as in L9, but reject a dropped bottle
    # or a toss that makes it to the destination without the right hand.
    contacts = np.flatnonzero(np.r_[True, held[start:arrival], True])
    gap = int(np.diff(contacts).max() - 1)
    outside = float(peaks[start:, OUTSIDE].max(initial=0))
    free = ~held & (peaks[:, OTHER] <= 0.1)
    bottom = peaks[:, BOTTOM] > 0.1
    stable_ticks = int(np.cumprod((bottom & free)[::-1]).sum())
    retained_ticks = _retention_ticks(over & free, bottom)
    tail = local[-HOLD_TICKS:]
    speed = float(np.linalg.norm(np.diff(tail, axis=0), axis=1).max(initial=0) * FPS)
    upright = 1.0 - 2.0 * np.sum(roots[:, 4:6] ** 2, axis=1)
    huscale = containment(scene)
    peak = peaks.max(axis=0)
    checks = {
        "standing": upright.min() > 0.4 and roots[:, 2].min() > 0.34,
        "interfoot": peak[FEET] <= 1.0,
        "robot_table": peak[TABLE] <= 1.0,
        "robot_box": peak[BOX] <= 1.0,
        "right_hand_lift": lifted.size > 0,
        "right_hand_carry": arrival > start and arrival < len(peaks) and gap <= 2,
        "no_drop": outside <= 1.0,
        "released_on_bottom": stable_ticks >= HOLD_TICKS,
        "full_object_containment": huscale["passed"],
    }
    if delivery_gate == "retained":
        # The withdrawal and final hold already cover a second after placement.
        # Motion along the floor or against a wall does not imply ejection.
        checks["retained"] = retained_ticks >= RETENTION_TICKS
    else:
        checks["settled"] = speed <= 0.03
    failures = [key for key, passed in checks.items() if not passed]
    return {
        "accepted": not failures,
        "failures": failures,
        "frames": len(peaks),
        "huscale": huscale,
        "min_pelvis_height_m": float(roots[:, 2].min()),
        "interfoot_peak_200hz_N": float(peak[FEET]),
        "robot_table_peak_200hz_N": float(peak[TABLE]),
        "robot_box_peak_200hz_N": float(peak[BOX]),
        "right_hand_peak_N": float(peak[RIGHT]),
        "bottle_lift_m": float(bottles[:, 2].max() - initial_z),
        "lift_frame": start if lifted.size else None,
        "over_box_frame": arrival if arrivals.size else None,
        "max_grip_gap_ticks": gap,
        "post_lift_bottle_table_or_ground_peak_N": outside,
        "released_on_bottom_ticks": stable_ticks,
        "delivery_gate": delivery_gate,
        "retained_ticks": retained_ticks,
        "terminal_peak_speed_mps": speed,
        "final_box_local_xyz_m": local[-1].tolist(),
    }


def _grip_sample(scene, palm, cylinders, finger_bodies):
    """Measure palm clearance and loaded finger links at the end of a control tick."""
    m, d = scene.model, scene.data
    gap = min(mj.mj_geomDistance(m, d, palm, g, 0.5, None) for g in cylinders)
    loaded = set()
    for contact in d.contact:
        if contact.efc_address < 0 or d.efc_force[contact.efc_address] <= 0.1:
            continue
        a, b = contact.geom
        if b in cylinders:
            a, b = b, a
        if a in cylinders and m.geom_bodyid[b] in finger_bodies:
            loaded.add(m.geom_bodyid[b])
    return gap, len(loaded)


def grip_geometry(scene):
    m = scene.model
    palm = m.geom("right_dex3_palm_collision").id
    cylinders = set(
        np.flatnonzero(
            (m.geom_bodyid == m.body("bottle").id)
            & (m.geom_type == mj.mjtGeom.mjGEOM_CYLINDER)
        )
    )
    fingers = {m.jnt_bodyid[j] for j in m.actuator_trnid[scene.hand_act[1], 0]}
    return palm, cylinders, fingers


def evaluate(scene, controller, steps, *, record=None, delivery_gate="strict"):
    """Stream live windows, observe every physics step and record post-step qpos."""
    if scene.model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
        raise ValueError("T2 force measurements require elliptic contacts")
    pairs = _channels(scene)
    substeps = np.empty((4, 8))
    palm, cylinders, fingers = grip_geometry(scene)

    def observe(current, substep):
        substeps[substep] = _loads(current, pairs)

    root, bottle = scene.root_qadr, scene.bottle_qadr
    q = scene.data.qpos
    initial_z = float(q[bottle + 2])
    roots, bottles, peaks, grip = [], [], [], []
    finite = True
    for i, (window, hands) in enumerate(steps):
        scene.step(controller.act(window), hands, substep_observer=observe)
        if record is not None:
            record[i] = q
        roots.append(q[root : root + 7].copy())
        bottles.append(q[bottle : bottle + 3].copy())
        peaks.append(substeps.max(axis=0))
        grip.append(
            _grip_sample(scene, palm, cylinders, fingers)
            if peaks[-1][RIGHT] > 0.1
            else (np.nan, 0)
        )
        finite &= bool(np.isfinite(q).all() and np.isfinite(peaks[-1]).all())
    if not roots or not finite:
        return {"accepted": False, "failures": ["empty" if not roots else "nonfinite"]}
    result = _assess(
        scene,
        np.stack(roots),
        np.stack(bottles),
        np.stack(peaks),
        initial_z,
        delivery_gate=delivery_gate,
    )
    first, last = result["lift_frame"], result["over_box_frame"]
    if first is not None and last is not None and first < last:
        gap, count = np.asarray(grip[first:last]).T
        result["grip"] = {
            "ticks": last - first,
            "median_palm_clearance_m": float(np.nanmedian(gap)),
            "median_loaded_finger_links": float(np.median(count)),
            "four_or_more_links_fraction": float(np.mean(count >= 4)),
        }
    return result
