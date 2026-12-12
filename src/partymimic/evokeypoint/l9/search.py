"""Bounded, per-episode prefix reuse for frozen L-9 search trials."""

from collections import Counter, deque, namedtuple

import numpy as np


ReplayPrefix = namedtuple("ReplayPrefix", "scene_state controller_state rows actions forces")


def _packet_bytes(array):
    """One exact, un-hashed record per control tick, including all future poses."""
    values = np.ascontiguousarray(array)
    size = values.dtype.itemsize * int(np.prod(values.shape[1:]))
    return values.reshape(-1).view(np.dtype((np.void, size)))


def _layout(packets, hand):
    return packets.shape[1:], packets.dtype, hand.shape[1:], hand.dtype


class FrozenPrefixes:
    """Share only within one scene, controller, initial state and search.

    Keep separate budgets so repeated docking attempts cannot evict all main
    branches. Rows, actions and contact samples are read-only after replay.
    """

    def __init__(self, scene, controller, initial_state):
        self.scene = scene
        self.controller = controller
        self.initial_state = np.array(initial_state, copy=True)
        self.histories = {
            "approach": deque(maxlen=1),
            "docking": deque(maxlen=3),
            "main": deque(maxlen=8),
        }
        self.reused = Counter()

    def compatible(self, scene, controller, initial_state):
        return (
            self.scene is scene and self.controller is controller
            and np.array_equal(self.initial_state, initial_state)
        )

    def match(self, packets, hand, limit, stage, fallback=None):
        start = 0 if fallback is None else len(fallback.actions)
        best, prefix = start, fallback
        if limit <= best:
            return prefix
        poses = _packet_bytes(packets[:limit])
        hands = _packet_bytes(hand[:limit])
        layout = _layout(packets, hand)
        for history in self.histories.values():
            for fmt, old, fingers, states, rows, actions, forces in reversed(history):
                n = min(limit, len(old))
                if n <= best or fmt != layout:
                    continue
                differences = np.flatnonzero((poses[:n] != old[:n]) | (hands[:n] != fingers[:n]))
                shared = int(differences[0]) if differences.size else n
                frame = max((k for k in states if k <= shared), default=0)
                if frame > best:
                    best = frame
                    prefix = ReplayPrefix(
                        *states[frame], rows[:frame], actions[:frame], forces[:frame],
                    )
                    if best == limit:
                        break
            if best == limit:
                break
        if best > start:
            self.reused[stage] += best - start
        return prefix

    def remember(self, stage, packets, hand, checkpoints, replay):
        states = {k: v for k, v in checkpoints.items() if v is not None}
        if not states:
            return
        end = max(states)
        rows, actions, forces, _ = replay
        # qpos is an optional, frame-specific diagnostic. A new trial always
        # measures its requested snapshot again, even on an exact prefix hit.
        observed = [
            row if "qpos" not in row else {k: v for k, v in row.items() if k != "qpos"}
            for row in rows[:end]
        ]
        self.histories[stage].append((
            _layout(packets, hand), _packet_bytes(packets[:end]).copy(), _packet_bytes(hand[:end]).copy(),
            states, observed, actions[:end], forces[:end].copy(),
        ))
