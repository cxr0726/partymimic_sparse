"""Measure simulated joint effort while reaching from the station to the carton."""

import numpy as np

PICK_JOINTS = (
    "waist_roll",
    "waist_pitch",
    "left_hip_pitch",
    "right_hip_pitch",
    "left_knee",
    "right_knee",
)


class PickJointLoad:
    """Observe applied generalized actuator torque after each physics substep."""

    def __init__(self, model):
        joints = [model.joint(name + "_joint") for name in PICK_JOINTS]
        self.qadr = [j.qposadr.item() for j in joints]
        self.dof = [j.dofadr.item() for j in joints]
        self.dt = float(model.opt.timestep)
        self.torques = []
        self.angles = []

    def observe(self, data):
        self.torques.append(data.qfrc_actuator[self.dof])
        self.angles.append(data.qpos[self.qadr])

    def report(self, start_frame, close_frame):
        torques = np.asarray(self.torques)
        angles = np.rad2deg(self.angles)
        return {
            "start_frame": start_frame,
            "close_frame": close_frame,
            "substep_s": self.dt,
            "samples": len(torques),
            "joints": {
                name: {
                    "angle_at_close_deg": float(angles[-1, i]),
                    "peak_abs_angle_deg": float(np.max(np.abs(angles[:, i]))),
                    "peak_abs_actuator_torque_Nm": float(np.max(np.abs(torques[:, i]))),
                    "rms_actuator_torque_Nm": float(
                        np.sqrt(np.mean(torques[:, i] ** 2))
                    ),
                }
                for i, name in enumerate(PICK_JOINTS)
            },
        }
