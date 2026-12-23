"""Causal L-9 policy stream. Commands already consumed by Sparse5 are immutable."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...skill import _interpolate
from ..vla_eval import (
    DEFAULT_L9_INSTRUCTION,
    apply_chunk_handoff,
    extract_live_proprio46,
)

EXECUTE = 25
LOOKAHEAD = 10
BLEND = 4


@dataclass(frozen=True)
class Queue:
    """Unconsumed commands from the last prediction, aligned to the next tick."""

    pose: np.ndarray
    hands: np.ndarray

    def tail(self, n):
        return Queue(self.pose[n:], self.hands[n:])

    def splice(self, incoming):
        """Preserve all poses and fingers already seen by Sparse5, then ease for four ticks."""
        lock = LOOKAHEAD
        if min(len(self.pose), len(incoming.pose)) < lock + BLEND:
            raise ValueError("Insufficient overlap for the committed prefix and seam")
        p, h = incoming.pose.copy(), incoming.hands.copy()
        p[:lock], h[:lock] = self.pose[:lock], self.hands[:lock]

        u = np.linspace(0, 1, BLEND)
        w = (u**3 * (10 + u * (-15 + 6 * u)))[:, None]
        seam = slice(lock, lock + BLEND)
        p[seam] = _interpolate(self.pose[seam], p[seam], w[..., None])
        h[seam] = self.hands[seam] * (1 - w) + h[seam] * w
        return Queue(p, h)


def predict(scene, renderer, policy, seed, tail, *, instruction=DEFAULT_L9_INSTRUCTION):
    renderer.update_scene(scene.data, camera="ego")
    rgb, proprio = renderer.render(), extract_live_proprio46(scene)
    labels, _, _ = policy.predict(
        rgb,
        proprio,
        instruction,
        ode_steps=10,
        seed=seed,
    )
    # apply_chunk_handoff expects the old queue *before* execution. Only
    # the overlap is accessed. Its first frame defines the virtual XY anchor.
    old = None if tail is None else np.concatenate((tail.pose[:1], tail.pose))
    pose, hands, _ = apply_chunk_handoff(
        labels,
        np.r_[np.zeros(3), scene.data.xquat[scene.body_ids[0]]],
        old,
        None,
        execute=1,
        blend=0,
        ankle_z_min=0.032,
    )
    new = Queue(pose, hands)
    return tail.splice(new) if tail is not None else new
