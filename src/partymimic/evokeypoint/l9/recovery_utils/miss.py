"""Detect an empty Dex3 grasp from causal physical evidence at 50 Hz."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..scene import HAND_CLOSED


@dataclass
class EmptyGrasp:
    """Track one uninterrupted closure. Slips and rolling fruit need other repairs."""

    close: int | None = None
    lowest: float = float("inf")
    loaded: bool = False
    count: int = 0
    confirmed: int | None = None

    reopen: int | None = None
    reclose: int | None = None
    table_peak: float = 0

    def regrasped(self, milestones):
        return (
            self.reclose is not None
            and self.reopen is not None
            and self.reopen + 5 <= self.reclose < milestones.get("M4", -1)
        )

    def observe(self, t, *, commanded, actual, wrist_z, opposed, lift, free, stable):
        if self.confirmed is not None:
            if self.reopen is None:
                self.count = self.count + 1 if commanded < 0.5 and actual < 0.60 else 0
                if self.count >= 5:
                    self.reopen = t - 4
                    self.count = 0
            elif self.reclose is None:
                self.count = self.count + 1 if commanded >= 0.5 else 0
                if self.count >= 5:
                    self.reclose = t - 4
            return
        if commanded < 0.5:
            self.close = None
            self.lowest = float("inf")
            self.loaded = False
            self.count = 0
            return
        if self.close is None:
            self.close = t
        self.lowest = min(self.lowest, wrist_z)
        self.loaded |= bool(opposed or lift >= 0.005)
        empty = (
            not self.loaded
            and actual >= 0.60
            and wrist_z - self.lowest >= 0.015
            and free
            and stable
        )
        self.count = self.count + 1 if empty else 0
        if self.count == 5:
            self.confirmed = t + 1  # pre-action fork
            self.count = 0

    def step(self, scene, t, c, hands, *, supported, opposed, lift):
        if self.confirmed is not None:
            self.table_peak = max(self.table_peak, float(c["robot_table_N"]))
        fingers = scene.data.qpos[scene.hand_q[1]]
        closed = HAND_CLOSED[1]
        self.observe(
            t,
            commanded=hands[1],
            actual=float(fingers @ closed / (closed @ closed)),
            wrist_z=scene.data.xpos[scene.body_ids[3], 2],
            opposed=opposed,
            lift=lift,
            free=max(c["apple_right"], c["apple_left"]) <= 0.05,
            stable=(
                supported
                and hands[0] < 0.5
                and c["apple_table"] > 0.05
                and np.linalg.norm(scene.data.joint("apple_free").qvel[:3]) <= 0.05
                and np.linalg.norm(scene.data.joint("basket_free").qvel[:3]) <= 0.05
            ),
        )
