"""Convert between world sparse keypoints and the VLA's 53D action chunks."""

import numpy as np
from scipy.spatial.transform import Rotation

CHUNK_FRAMES = 50
ACTION_DIM = 53
ACTION_CONTRACT = "sparse5_chunk_xy_quotient_v1"


def _pose_sequence(cmd):
    poses = np.asarray(cmd, dtype=float)
    if (
        poses.ndim != 3
        or poses.shape[1:] != (6, 7)
        or not 1 <= len(poses) <= CHUNK_FRAMES
        or not np.isfinite(poses).all()
    ):
        raise ValueError("Expected finite world poses with shape (1..50, 6, 7)")
    return poses


def _anchor(measured_pelvis, yaw_anchor):
    measured = np.asarray(measured_pelvis, dtype=float)
    heading = measured if yaw_anchor is None else np.asarray(yaw_anchor, dtype=float)
    if (
        measured.shape != (7,)
        or heading.shape != (7,)
        or not np.isfinite(measured).all()
        or not np.isfinite(heading).all()
    ):
        raise ValueError("Expected finite measured poses in xyz+wxyz order")
    basis = Rotation.from_quat(heading[3:], scalar_first=True).as_matrix()
    if np.linalg.norm(basis[:2, 0]) < 1e-8:
        # A vertical camera forward axis has no horizontal projection.
        yaw = np.arctan2(-basis[0, 1], basis[1, 1])
    else:
        yaw = np.arctan2(basis[1, 0], basis[0, 0])
    return measured[:2], Rotation.from_euler("z", yaw).as_matrix()


def encode_chunk(cmd, hand, measured_pelvis, *, yaw_anchor=None):
    """Encode a chunk with latched measured yaw and one discarded XY translation.

    An optional x-forward heading pose can supply yaw. Raw camera optical
    poses need conversion to that convention. The horizontal origin is the
    first commanded pelvis, so its XY is exactly zero in the label.
    """
    poses = _pose_sequence(cmd)
    hands = np.asarray(hand, dtype=float)
    if (
        hands.shape != (len(poses), 2)
        or not np.isfinite(hands).all()
        or np.any((hands < 0) | (hands > 1))
    ):
        raise ValueError("Expected finite (T, 2) hand commands in [0, 1]")
    _, yaw = _anchor(measured_pelvis, yaw_anchor)
    pos = poses[..., :3].copy()
    # Use one commanded horizontal origin for every time and body in the chunk.
    pos[..., :2] -= poses[0, 0, :2]
    pos = pos @ yaw
    world_rot = (
        Rotation.from_quat(poses[..., 3:].reshape(-1, 4), scalar_first=True)
        .as_matrix()
        .reshape(len(poses), 6, 3, 3)
    )
    local_rot = yaw.T @ world_rot
    # PartyMimic flattens the first two columns in row-major order.
    rot6 = local_rot[..., :, :2].reshape(len(poses), 6, 6)
    limbs = np.concatenate((pos[:, 2:], rot6[:, 2:]), axis=-1)
    return np.concatenate(
        (pos[:, 0], rot6[:, 0], rot6[:, 1], limbs.reshape(len(poses), 36), hands),
        axis=-1,
    )


def _matrix_from_6d(values):
    columns = values.reshape(*values.shape[:-1], 3, 2)
    x = columns[..., 0]
    y = columns[..., 1]
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < 1e-8):
        raise ValueError("Degenerate first axis in 6D rotation")
    x = x / n
    y = y - np.sum(x * y, axis=-1, keepdims=True) * x
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    if np.any(n < 1e-8):
        raise ValueError("Degenerate second axis in 6D rotation")
    y = y / n
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def decode_chunk(labels, measured_pelvis, *, yaw_anchor=None):
    """Decode back to world poses, keeping floor-relative Z and hand timing."""
    values = np.asarray(labels, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != ACTION_DIM
        or not 1 <= len(values) <= CHUNK_FRAMES
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected finite VLA actions with shape (1..50, 53)")
    origin, yaw = _anchor(measured_pelvis, yaw_anchor)
    limbs = values[:, 15:51].reshape(len(values), 4, 9)
    local_pos = np.concatenate(
        (values[:, None, :3], values[:, None, :3], limbs[..., :3]), axis=1
    )
    # Head XYZ is omitted by the training action. A pelvis copy is finite and
    # is ignored by the DeploySparse5 goal and current-pose error.
    pos = local_pos @ yaw.T
    pos[..., :2] += origin
    rot6 = np.concatenate(
        (values[:, None, 3:9], values[:, None, 9:15], limbs[..., 3:]), axis=1
    )
    world = yaw @ _matrix_from_6d(rot6)
    quat = (
        Rotation.from_matrix(world.reshape(-1, 3, 3))
        .as_quat(scalar_first=True)
        .reshape(len(values), 6, 4)
    )
    return np.concatenate((pos, quat), axis=-1), np.clip(values[:, 51:], 0, 1)


def rebase_chunk(cmd, previous_pose, *, frame=0):
    """Match pelvis XY to the prior queue at the same physical instant.

    Use one translation for all body positions and times. Subsequent overlap
    blending then sees genuine trajectory differences, rather than a jump
    from independently choosing a new horizontal origin for each chunk.
    """
    poses = _pose_sequence(cmd).copy()
    previous = np.asarray(previous_pose, dtype=float)
    if previous.shape != (6, 7) or not np.isfinite(previous).all():
        raise ValueError(
            "Expected one finite, time-aligned world pose from the previous chunk"
        )
    if not 0 <= frame < len(poses):
        raise ValueError("Shared frame is outside the incoming chunk")
    poses[..., :2] += previous[0, :2] - poses[frame, 0, :2]
    return poses


def decode_queued_chunk(
    labels, measured_pelvis, *, previous_pose=None, yaw_anchor=None
):
    """Place one de-normalized prediction in the continuous Sparse5 queue.

    ``previous_pose`` is the existing command at the same control tick. It
    can be the recorded or standing command when starting a queue, or the
    overlap command when extending it. With no existing command, start at
    measured pelvis XY. Either path removes the predicted first pelvis XY
    as one shared translation, preserving every inter-frame displacement.
    """
    poses, hands = decode_chunk(labels, measured_pelvis, yaw_anchor=yaw_anchor)
    if previous_pose is None:
        poses[..., :2] += np.asarray(measured_pelvis, dtype=float)[:2] - poses[0, 0, :2]
    else:
        poses = rebase_chunk(poses, previous_pose)
    return poses, hands


class ReplayChunkSource:
    """Load one validated rollout for arbitrary-start, fixed-size action labels."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if (
                "vla_action_contract" not in data
                or data["vla_action_contract"].item() != ACTION_CONTRACT
                or "vla_chunk_replay_passed" not in data
                or not data["vla_chunk_replay_passed"].item()
            ):
                raise ValueError(
                    "Expected a reference that passed both VLA chunk replays"
                )
            self.command = data["cmd_ref_kp_pose_w"]
            self.hand = data["cmd_hand"]
            self.measured = data["obs_meas_pelvis_pose_w"]
            self.hz = data["control_hz"].item()
        frames = len(self.command)
        if self.hz != 50 or self.command.shape != (frames, 6, 7) or not frames:
            raise ValueError("Expected a nonempty 50 Hz reference in xyz+wxyz order")
        if self.hand.shape != (frames, 2) or self.measured.shape != (frames, 7):
            raise ValueError(
                "Reference, hand commands and observations must share one clock"
            )

    def action_chunk(self, start):
        """Return float32 (50, 53) labels and a boolean mask for real frames."""
        if not isinstance(start, (int, np.integer)) or not 0 <= start < len(
            self.command
        ):
            raise IndexError("Start is outside the measured recording")
        indices = start + np.arange(CHUNK_FRAMES)
        valid = indices < len(self.command)
        indices = np.minimum(indices, len(self.command) - 1)
        labels = encode_chunk(
            self.command[indices], self.hand[indices], self.measured[start]
        )
        return labels.astype(np.float32), valid
