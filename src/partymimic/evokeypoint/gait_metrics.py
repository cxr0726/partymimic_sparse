"""Compare planned ankle landings with load-bearing landings in the physics replay."""

import numpy as np
from scipy.spatial.transform import Rotation


def interfoot_force(scene, wrench):
    """Sum normal loads between opposite foot geoms at this physics substep."""
    import mujoco as mj

    load = 0.0
    for i, contact in enumerate(scene.data.contact):
        a, b = scene.geom_part[contact.geom1], scene.geom_part[contact.geom2]
        if a[0] == b[0] == 5 and a[1] != b[1]:
            mj.mj_contactForce(scene.model, scene.data, i, wrench)
            load += max(0.0, wrench[0])
    return float(load)


def foot_alignment(actual, ground, interfoot, start, end):
    """Use states on [start, end] and loads for physical steps on [start, end)."""
    poses = actual[start : end + 1]
    yaw = (
        Rotation.from_quat(poses[:, [0, 4, 5], 3:].reshape(-1, 4), scalar_first=True)
        .as_euler("xyz")[:, 2]
        .reshape(-1, 3)
    )
    lateral = np.column_stack((-np.sin(yaw[:, 0]), np.cos(yaw[:, 0])))
    spacing = np.sum((poses[:, 4, :2] - poses[:, 5, :2]) * lateral, axis=1)
    delta = yaw[:, 1:] - yaw[:, :1]
    outward = np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))) * [1, -1]
    loaded = ground[start : end + 1] >= 20
    forces = interfoot[start:end]
    return {
        "start_frame": start,
        "end_frame": end,
        "min_lateral_ankle_spacing_m": float(spacing.min()),
        "final_lateral_ankle_spacing_m": float(spacing[-1]),
        "loaded_median_outward_deg": {
            side: float(np.median(outward[loaded[:, i], i]))
            if loaded[:, i].any()
            else None
            for i, side in enumerate(("left", "right"))
        },
        "loaded_p90_absolute_yaw_deg": float(np.percentile(abs(outward[loaded]), 90))
        if loaded.any()
        else None,
        "interfoot_peak_N": float(forces.max(initial=0)),
        "interfoot_substeps_above_1N": int((forces > 1).sum()),
    }


def _touchdowns(load):
    # Two consecutive 50 Hz samples on either side of a hysteresis band reject
    # contact chatter. Ignore first loading after reset and feet sliding under load.
    previously_loaded = False
    unloaded = False
    frames = []
    for i in range(1, len(load)):
        if max(load[i - 1], load[i]) <= 5.0:
            unloaded = True
        elif min(load[i - 1], load[i]) >= 20.0:
            if previously_loaded and unloaded:
                frames.append(i - 1)
            previously_loaded = True
            unloaded = False
    return frames


def footfall_report(planned, support, actual, ground_load, goal_xy):
    """Project ankle spacing onto the start-to-goal chord; retain XY for bent routes."""
    chord = goal_xy - planned[0, 0, :2]
    distance = np.linalg.norm(chord)

    def landing(poses, frame, side):
        feet = poses[frame, 4:6, :2]
        step = feet[side] - feet[1 - side]
        return {
            "frame": int(frame),
            "foot": ("left", "right")[side],
            "ankles_xy_m": feet.tolist(),
            "pelvis_to_goal_m": float(np.linalg.norm(poses[frame, 0, :2] - goal_xy)),
            "step_along_chord_m": float(step @ chord / distance)
            if distance > 1e-6
            else None,
        }

    reference, measured = [], []
    for side in range(2):
        frames = np.flatnonzero(~support[:-1, side] & support[1:, side]) + 1
        reference.extend(landing(planned, f, side) for f in frames)
        measured.extend(
            landing(actual, f, side) for f in _touchdowns(ground_load[:, side])
        )
    return {
        "sample_hz": 50,
        "unload_load_thresholds_N": [5.0, 20.0],
        "consecutive_samples": 2,
        "planned": sorted(reference, key=lambda event: event["frame"]),
        "measured": sorted(measured, key=lambda event: event["frame"]),
    }
