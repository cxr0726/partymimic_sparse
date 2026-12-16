"""Causal L-9 policy stream. Commands already consumed by Sparse5 are immutable."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ...skill import _interpolate
from ..vla_eval import (
    DEFAULT_L9_INSTRUCTION,
    apply_chunk_handoff,
    extract_live_proprio46,
)

EXECUTE = 15
LOOKAHEAD = 10
HANDOVER = 8


@dataclass(frozen=True)
class Queue:
    """Unconsumed commands from the last prediction, aligned to the next tick."""

    pose: np.ndarray
    hands: np.ndarray

    def tail(self, n):
        return Queue(self.pose[n:], self.hands[n:])

    def splice(self, incoming, blend=8, lock=LOOKAHEAD):
        """Lock shared poses, then ease between moving paths (zero end slopes)."""
        n = lock + blend
        if min(len(self.pose), len(incoming.pose)) < n or blend < 2:
            raise ValueError("Insufficient overlap for a committed lookahead and seam")
        p, h = incoming.pose.copy(), incoming.hands.copy()
        p[:lock], h[:lock] = self.pose[:lock], self.hands[:lock]
        u = np.linspace(0, 1, blend)
        w = (u**3 * (10 + u * (-15 + 6 * u)))[:, None]
        p[lock:n] = _interpolate(self.pose[lock:n], p[lock:n], w[..., None])
        h[lock:n] = self.hands[lock:n] * (1 - w) + h[lock:n] * w
        return Queue(p, h)

    def seal(self):
        """Executed rows and saved forks may share the same read-only packet."""
        self.pose.flags.writeable = self.hands.flags.writeable = False


def predict(scene, renderer, policy, seed, tail, *, handback=False, audit=None):
    renderer.update_scene(scene.data, camera="ego")
    rgb, proprio = renderer.render(), extract_live_proprio46(scene)
    labels, _, _ = policy.predict(
        rgb,
        proprio,
        DEFAULT_L9_INSTRUCTION,
        ode_steps=10,
        seed=seed,
    )
    if audit is not None:
        audit.update(
            seed=int(seed),
            observation_sha256=sha256(rgb.tobytes() + proprio.tobytes()).hexdigest(),
            prediction_sha256=sha256(labels.tobytes()).hexdigest(),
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
    if tail is not None:
        new = tail.splice(new, blend=HANDOVER if handback else 4)
    return new, labels
