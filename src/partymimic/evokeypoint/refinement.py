"""Shared offline repair primitives for a frozen Sparse5 reference.

A search belongs to a single scene, initial integration state and controller.
Its suffixes are proposals only. Certify any selected label from reset.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .l9.replay import sliding_windows
from .l9.search import FrozenPrefixes
from .skill import _quintic
from .walking import _angle_difference, _yaw


def wrist_event_offsets(command, rows, event, next_event, earliest, side, xyz):
    """L9's smooth reach / hold / fade envelope for a measured world offset."""
    start = max(earliest, event - 38)
    ready = event - 8
    leave = min(event + 45, next_event - 8)
    hold = min(event + 16, leave - 1)
    if start >= ready or hold < event:
        return None, {"reason": "insufficient_pregrasp_window"}

    # Reference and physical tracking have different planar origins. Rotate
    # the error vector into the command heading without translating it.
    yaw = _angle_difference(
        _yaw(command[event - 1, 0]), _yaw(rows[event - 1]["actual"][0])
    )
    shift = Rotation.from_euler("z", yaw).apply(xyz)
    ticks = np.arange(len(command))
    rise = _quintic(np.clip((ticks - start) / (ready - start), 0.0, 1.0))
    fall = 1 - _quintic(np.clip((ticks - hold) / (leave - hold), 0.0, 1.0))
    offsets = np.zeros((len(command), 2, 3))
    offsets[:, side] = (rise * fall)[:, None] * shift
    return offsets, {"requested_wrist_shift_m": shift.tolist(), "start_frame": start}


@dataclass
class Trial:
    rows: list
    loads: np.ndarray
    resumed_at: int


class FrozenTrials:
    """Branch at exact pre-action checkpoints, never inside a consumed window.

    The two task callbacks return a vector of substep loads and a dictionary
    of post-step measurements. Neither may modify the scene or controller.
    """

    def __init__(self, scene, controller, initial, measure_loads, observe):
        self.cache = FrozenPrefixes(scene, controller, initial)
        self.measure_loads = measure_loads
        self.observe = observe

    def run(self, cmd, hand, *, stop=None, checkpoints=()):
        scene, ctrl = self.cache.scene, self.cache.controller
        end = len(cmd) if stop is None else stop
        if not 0 < end <= len(cmd) or len(cmd) != len(hand):
            raise ValueError("Invalid frozen trial length")
        windows = sliding_windows(cmd, ctrl.future)
        prefix = self.cache.match(windows, hand, end, "main")
        if prefix is None:
            scene.restore(self.cache.initial_state)
            ctrl.reset()
            rows, actions, loads = [], [], []
        else:
            scene.restore(prefix.scene_state)
            ctrl.restore(prefix.controller_state)
            rows, actions, loads = (
                list(prefix.rows),
                list(prefix.actions),
                list(prefix.forces),
            )
        start = len(rows)
        saved = {}
        points = set(checkpoints)
        substeps = []

        def record(current, k):
            substeps.append(self.measure_loads(current))

        for i in range(start, end):
            if i in points:
                saved[i] = scene.snapshot(), ctrl.snapshot()
            action = ctrl.act(windows[i])
            substeps.clear()
            scene.step(action, hand[i], substep_observer=record)
            actions.append(action)
            loads.append(np.stack(substeps))
            rows.append(self.observe(scene, loads[-1]))
        if end in points:
            saved[end] = scene.snapshot(), ctrl.snapshot()
        loads = np.stack(loads)
        if saved:
            self.cache.remember(
                "main", windows, hand, saved, (rows, actions, loads, None)
            )
        return Trial(rows, loads, start)
