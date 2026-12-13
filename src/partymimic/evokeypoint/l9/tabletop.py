"""Warm starts for independent L-9 tabletop episodes, separate from the action labels."""

from dataclasses import dataclass

import numpy as np

from .search import ReplayPrefix

TABLETOP_MODE = "plan_a_p1a_tabletop"
START_FILE = "operation_start.npz"


def joint_offsets(deltas):
    """Validate the (apple, basket) pair at proposal and archive boundaries."""
    shifts = np.asarray(deltas, dtype=float)
    if (
        shifts.shape != (2, 2)
        or not np.isfinite(shifts).all()
        or np.any(np.linalg.norm(shifts, axis=1) == 0)
    ):
        raise ValueError("A tabletop episode must move both objects in XY")
    return shifts


@dataclass(frozen=True)
class OperationStart:
    """State immediately before action zero. No future command is stored here."""

    physics: np.ndarray
    controller: tuple
    previous_kp: np.ndarray
    previous_hand: np.ndarray

    def prefix(self):
        return ReplayPrefix(self.physics, self.controller, (), (), np.empty((0, 4)))

    def restore(self, scene, controller):
        arrays = (
            self.physics,
            *self.controller[:3],
            self.previous_kp,
            self.previous_hand,
        )
        shapes = (
            scene.snapshot().shape,
            *(a.shape for a in controller.snapshot()[:3]),
            (6, 7),
            (2,),
        )
        if self.controller[3] or any(
            a.shape != shape or not np.isfinite(a).all()
            for a, shape in zip(arrays, shapes, strict=True)
        ):
            raise ValueError("Invalid or cold Sparse5 tabletop start")
        scene.restore(self.physics)
        controller.restore(self.controller)

    def save(self, path):
        proprio, orientations, previous, fresh = self.controller
        np.savez_compressed(
            path,
            physics=self.physics,
            proprio=proprio,
            orientations=orientations,
            previous=previous,
            fresh=fresh,
            previous_kp=self.previous_kp,
            previous_hand=self.previous_hand,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as x:
            return cls(
                x["physics"],
                (x["proprio"], x["orientations"], x["previous"], x["fresh"].item()),
                x["previous_kp"],
                x["previous_hand"],
            )
