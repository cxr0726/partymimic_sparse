"""Round-trip recorded L-9 actions through the deployed VLA chunk clock."""

from itertools import repeat

import numpy as np

from ..ik import rotation
from ..skill import _interpolate
from ..vla_chunk import CHUNK_FRAMES, decode_queued_chunk, encode_chunk

_POSITION_BODIES = [0, 2, 3, 4, 5]


def hold_last_vla_step(steps, ticks):
    """Continue with the final decoded packet after the recorded chunk stream ends."""
    final = None
    for final in steps:
        yield final
    if final is None:
        raise ValueError("A terminal hold requires at least one decoded step")
    yield from repeat(final, ticks)


def vla_command_steps(
    cmd, hand, measure_pelvis, *, execute, future, blend, audit, initial_command_pose=None
):
    """Yield 50 Hz Oracle steps, optionally starting from an existing command."""
    if (
        not 0 <= future < CHUNK_FRAMES
        or not 1 <= execute <= CHUNK_FRAMES - future
        or not 0 <= blend <= execute
    ):
        raise ValueError("Execution and blend must retain the controller's lookahead")
    old_queue = None
    audit.update(
        chunks=0,
        max_raw_label_bias_m=0.0,
        max_unrebased_seam_m=0.0,
        max_relative_position_error_m=0.0,
        max_orientation_error_rad=0.0,
        max_hand_error=0.0,
    )
    for start in range(0, len(cmd), execute):
        stop = start + CHUNK_FRAMES
        raw = cmd[start:stop]
        hands = hand[start:stop]
        measured = measure_pelvis()
        labels = encode_chunk(raw, hands, measured).astype(np.float32)
        old_overlap = None if old_queue is None else old_queue[execute:]
        queue, decoded_hands = decode_queued_chunk(
            labels,
            measured,
            previous_pose=initial_command_pose if old_overlap is None else old_overlap[0],
        )
        audit["chunks"] += 1
        audit["max_raw_label_bias_m"] = max(
            audit["max_raw_label_bias_m"],
            float(np.linalg.norm(raw[0, 0, :2] - measured[:2])),
        )
        if old_overlap is not None:
            audit["max_unrebased_seam_m"] = max(
                audit["max_unrebased_seam_m"],
                float(np.linalg.norm(measured[:2] - old_overlap[0, 0, :2])),
            )
            overlap = min(blend, len(old_overlap), len(queue))
            if overlap >= 2:
                t = np.linspace(0, np.pi, overlap)
                weight = (0.5 * (1.0 - np.cos(t)))[:, None, None]
                queue[:overlap] = _interpolate(
                    old_overlap[:overlap], queue[:overlap], weight
                )
        old_queue = queue

        # A single XY translation cancels for every possible window in this block.
        gauge = queue[0, 0, :2] - raw[0, 0, :2]
        error = queue[:, _POSITION_BODIES, :3] - raw[:, _POSITION_BODIES, :3]
        error[..., :2] -= gauge
        audit["max_relative_position_error_m"] = max(
            audit["max_relative_position_error_m"],
            float(np.linalg.norm(error, axis=-1).max()),
        )
        angular = (
            rotation(queue[..., 3:].reshape(-1, 4))
            * rotation(raw[..., 3:].reshape(-1, 4)).inv()
        )
        audit["max_orientation_error_rad"] = max(
            audit["max_orientation_error_rad"], float(angular.magnitude().max())
        )
        audit["max_hand_error"] = max(
            audit["max_hand_error"], float(np.max(abs(decoded_hands - hands)))
        )
        for tick in range(min(execute, len(queue))):
            indices = np.minimum(tick + np.arange(future + 1), len(queue) - 1)
            yield queue[indices], decoded_hands[tick]
