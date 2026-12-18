"""Causal L-9 policy stream. Commands already consumed by Sparse5 are immutable."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ...skill import _interpolate, _quintic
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

    def splice(
        self,
        incoming,
        blend=8,
        lock=LOOKAHEAD,
        *,
        pose_blend=None,
        interior_blend=False,
    ):
        """Lock shared poses, then ease between moving paths.

        With interior samples the last locked row and first new-only row
        supply u=0 and u=1. All blend rows then mix the two trajectories.
        """
        pose_blend = blend if pose_blend is None else pose_blend
        n = lock + max(blend, pose_blend)
        if min(len(self.pose), len(incoming.pose)) < n or min(blend, pose_blend) < 2:
            raise ValueError("Insufficient overlap for a committed lookahead and seam")
        p, h = incoming.pose.copy(), incoming.hands.copy()
        p[:lock], h[:lock] = self.pose[:lock], self.hands[:lock]

        def weight(length):
            if interior_blend:
                u = np.arange(1, length + 1) / (length + 1)
            else:
                u = np.linspace(0, 1, length)
            return _quintic(u)[:, None]

        body = slice(lock, lock + pose_blend)
        fingers = slice(lock, lock + blend)
        w = weight(blend)
        alpha = w if pose_blend == blend else weight(pose_blend)
        p[body] = _interpolate(self.pose[body], p[body], alpha[..., None])
        h[fingers] = self.hands[fingers] * (1 - w) + h[fingers] * w
        return Queue(p, h)

    def seal(self):
        """Executed rows and saved forks may share the same read-only packet."""
        self.pose.flags.writeable = self.hands.flags.writeable = False


def predict(
    scene,
    renderer,
    policy,
    seed,
    tail,
    *,
    handback=False,
    audit=None,
    pose_blend=None,
    interior_blend=False,
):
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
        # This ablation changes student chunk switches only. Preserve the
        # longer teacher-to-student transition, including its end points.
        new = tail.splice(
            new,
            blend=HANDOVER if handback else 4,
            pose_blend=pose_blend,
            interior_blend=interior_blend and not handback,
        )
    return new, labels
