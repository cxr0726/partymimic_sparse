"""Offline closure checks. All measurements stop before the first finger command."""

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from ..ik import rotation
from ..skill import FPS
from ..walking import _yaw

# The side-grasp ramp lasts nine ticks and the lift starts at g+19. Leave
# at least one tick at the closed setpoint before lifting even when delayed.
MAX_CLOSE_WINDOW = 9
MAX_PRE_SHIFT = 0.02


@dataclass(frozen=True)
class ClosureLimits:
    """Additional upper bounds for a nominal label and its independent replays.

    None records the measurement without rejecting the label. Disturbance
    probes keep the original task gates, including the 20 mm push limit.
    """

    cavity_m: float | None = None
    attitude_deg: float | None = None
    relative_m_s: float | None = None
    shift_m: float | None = None

    def __post_init__(self):
        for key, value in asdict(self).items():
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{key} must be finite and nonnegative")

    def failures(self, state):
        return [
            key
            for key, limit in asdict(self).items()
            if limit is not None and not state[key] <= limit
        ]


def validate_window(closure, window):
    if not isinstance(window, int) or not 0 <= window <= MAX_CLOSE_WINDOW:
        raise ValueError(f"Expected an integer close_window in [0,{MAX_CLOSE_WINDOW}]")
    if window and (closure is None or closure == ClosureLimits()):
        raise ValueError("A nonzero close_window requires at least one closure limit")


def grasp_band(plan, apple):
    """Desired object-frame point at the center of the open hand."""
    if apple:
        return np.zeros(3)
    wrist = plan.relative_wrist
    return wrist[:3] + rotation(wrist[3:]).apply(plan.cavity)


def closure_state(plan, poses, objects, close, *, apple, nominal_close):
    """Estimate geometry from four consecutive post-step rows ending at g-1.

    Compare with the corrected nominal closing attitude even if the hand
    event moves. Remove the heading offset between FK and physical execution.
    """
    window = slice(close - 4, close)
    wrist = poses[window, 3]
    obj = objects[window]
    center = wrist[:, :3] + rotation(wrist[:, 3:]).apply(plan.cavity)
    band = obj[:, :3] + rotation(obj[:, 3:]).apply(grasp_band(plan, apple))
    delta = center - band
    yaw = _yaw(poses[close - 1, 0]) - _yaw(plan.cmd[close - 1, 0])
    attitude = Rotation.from_euler("z", yaw) * rotation(
        plan.cmd[nominal_close - 1, 3, 3:]
    )
    angle = (attitude.inv() * rotation(wrist[-1, 3:])).magnitude()
    xy = objects[plan.reach - 1 : close, :2]
    return {
        "cavity_m": float(np.linalg.norm(delta[-1])),
        "attitude_deg": float(np.degrees(angle)),
        "relative_m_s": float(
            FPS * np.linalg.norm(np.diff(delta, axis=0), axis=1).mean()
        ),
        "shift_m": float(np.linalg.norm(xy - xy[0], axis=1).max()),
    }


def retime_closure(sim, plan, limits, window):
    """Try the nearest feasible open-hand state after a failed nominal gate.

    Replay with the hand kept open all the way through the search window.
    Using post-closure rows of the nominal replay here would let the grasp
    itself change the decision. Replaying the returned label is mandatory.
    """
    opened = plan.hand.copy()
    opened[:, 1] = 0.0
    trial = sim.run(plan.cmd, opened, stop=plan.close + window)
    poses = np.stack([row["actual"] for row in trial.rows])
    objects = np.stack([row["obj"] for row in trial.rows])
    for distance in range(1, window + 1):
        for offset in (-distance, distance):
            close = plan.close + offset
            state = closure_state(
                plan,
                poses,
                objects,
                close,
                apple=sim.cache.scene.asset == "apple",
                nominal_close=plan.close,
            )
            if limits.failures(state) or state["shift_m"] >= MAX_PRE_SHIFT:
                continue
            hand = plan.hand.copy()
            source = np.clip(np.arange(len(hand)) - offset, 0, len(hand) - 1)
            hand[:, 1] = plan.hand[source, 1]
            return replace(plan, hand=hand, close=close)
    return None
