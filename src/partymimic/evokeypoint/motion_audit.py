"""Compare planned, emitted and measured motion on the same control-frame clock."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .ik import rotation
from .stance import ankle_width


def gait_posture(target, nominal_fk, windows, rows, knee_addresses):
    """Compare the same pre-action samples; classify each knee by its own foot load."""
    actual_z = [row["actual"][0, 2] for row in rows]
    knee_deg = np.rad2deg(np.stack([row["qpos"][knee_addresses] for row in rows]))
    ground = np.stack([row["foot_ground_N"] for row in rows])
    loaded = knee_deg[ground >= 80.0]
    unloaded = knee_deg[ground <= 5.0]
    return {
        "samples": len(rows),
        "median_pelvis_z_m": {
            "task": float(np.median(target[:, 0, 2])),
            "nominal_fk": float(np.median(nominal_fk[:, 0, 2])),
            "packet_current": float(np.median([w[0, 0, 2] for w in windows])),
            "actual": float(np.median(actual_z)),
        },
        "loaded_80N_median_knee_deg": float(np.median(loaded)) if loaded.size else None,
        "unloaded_5N_median_knee_deg": float(np.median(unloaded))
        if unloaded.size
        else None,
    }


def station_sample(frame, planned, windows, replay):
    """On a stopped trial, the final station appeared in the last packet's preview."""
    # A packet contains the current world pose and ten future poses. If the
    # terminal gate stopped execution, no current-frame packet was emitted.
    packet = min(frame, len(windows) - 1)
    if packet < 0:
        return None
    offset = frame - packet
    command = windows[packet][offset]
    actual = replay[frame]["actual"]
    return {
        "frame": frame,
        "packet_frame": packet,
        "preview_offset": offset,
        "planned_ankle_width_m": ankle_width(planned[frame]),
        "emitted_fk_ankle_width_m": ankle_width(command),
        "measured_ankle_width_m": ankle_width(actual),
        "measured_foot_load_lr_N": replay[frame]["foot_ground_N"].tolist(),
    }


def retreat_motion(poses, direction):
    """Measure side-to-side travel perpendicular to the requested retreat in world XY."""
    axis = np.asarray(direction, dtype=float)
    side = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    xy = poses[:, 0, :2]
    cross = (xy - xy[0]) @ side
    roll = rotation(poses[:, 0, 3:]).as_euler("xyz", degrees=True)[:, 0]
    return {
        "cross_track_peak_to_peak_m": float(np.ptp(cross)),
        "cross_track_travel_m": float(np.abs(np.diff(cross)).sum()),
        "pelvis_roll_peak_to_peak_deg": float(np.ptp(roll)),
    }


def wrist_motion(poses, hz=50):
    """Measure travel, speed and high-frequency motion of a wrist in world space."""
    xyz = poses[:, :3]
    velocity = np.diff(xyz, axis=0) * hz
    distance = np.linalg.norm(velocity, axis=1).sum() / hz
    angular = rotation(poses[:, 3:])
    angular_speed = np.rad2deg((angular[:-1].inv() * angular[1:]).magnitude()) * hz
    # Filter out the intentional low-frequency reach. Discard 100 ms at each
    # end and omit the frequency statistic for intervals shorter than 0.5 s.
    residual = None
    if len(xyz) >= int(0.5 * hz):
        filtered = sosfiltfilt(
            butter(2, 4, fs=hz, btype="high", output="sos"), xyz, axis=0
        )
        margin = round(0.1 * hz)
        residual = float(
            np.sqrt(np.mean(np.sum(filtered[margin:-margin] ** 2, axis=1)))
        )
    return {
        "samples": len(xyz),
        "path_m": float(distance),
        "chord_m": float(np.linalg.norm(xyz[-1] - xyz[0])),
        "speed_p95_mps": float(np.percentile(np.linalg.norm(velocity, axis=1), 95)),
        "angular_speed_p95_degps": float(np.percentile(angular_speed, 95)),
        "above_4hz_position_rms_m": residual,
    }
