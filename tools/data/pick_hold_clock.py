"""Single timebase shared by the reset-to-hold exporter and migration."""

import numpy as np

HOLD = 50
MIN_TARGET = 5
CHUNK_FRAMES = 50


def supervision(n, walk, reach, close, ready):
    stop = ready + HOLD
    if not (0 <= walk < reach < close < ready < stop <= n):
        raise ValueError("Unordered events or incomplete hold")
    frames = np.arange(n)
    active = frames <= stop - MIN_TARGET
    mask = active[:, None] & (frames[:, None] + np.arange(CHUNK_FRAMES) < stop)
    stages = np.searchsorted([walk, reach, close, ready], frames, side="right")
    return stop, np.flatnonzero(active).tolist(), mask, stages.astype(np.int32)
