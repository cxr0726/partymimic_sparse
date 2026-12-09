"""OpenLambda (`lambda0`) Dataset adapter for PartyMimic Sparse5 50x53D chunks.

Designed with zero MuJoCo/SciPy imports so it can be imported directly inside the
`openlambda` virtualenv via `PYTHONPATH=<PartyMimic>/src` and referenced from dataset
metadata as `"handler": "partymimic.evokeypoint.openlambda_adapter:Sparse5ParquetHandler"`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

ACTION_SPACE_ID = 6
ACTION_SPACE_NAME = "robot_partymimic_sparse5"
COORDINATE_CONTRACT = "sparse5_chunk_xy_quotient_v1"
NORMALIZATION_CONTRACT = "quantile_q01_q99_v1"
RAW_PROPRIO_DIM = 34
HAND_Q_DIM = 14
PROPRIO_DIM = 46
ACTION_DIM = 53
CHUNK_FRAMES = 50
IMPEL_DIM = 6
DEX3_TO_HUMANO_FINGER_ORDER = (3, 4, 5, 6, 0, 1, 2)


def compose_humano46_proprio(
    obs_proprio_34: np.ndarray, obs_hand_q_14: np.ndarray
) -> np.ndarray:
    """Compose exact 46D HUMANO (`id=5 robot_sonic_dex3`) canonical G1+Dex3 proprio."""
    p34 = np.asarray(obs_proprio_34, dtype=np.float32)
    hq = np.asarray(obs_hand_q_14, dtype=np.float32)
    single = p34.ndim == 1
    if single:
        p34 = p34[None, :]
        hq = hq[None, :]
    if p34.ndim != 2 or p34.shape[1] != RAW_PROPRIO_DIM:
        raise ValueError(f"Expected obs_proprio_34 (N, {RAW_PROPRIO_DIM}), got {p34.shape}.")
    if hq.ndim != 2 or hq.shape != (len(p34), HAND_Q_DIM):
        raise ValueError(f"Expected obs_hand_q_14 ({len(p34)}, {HAND_Q_DIM}), got {hq.shape}.")
    lh_idx = list(DEX3_TO_HUMANO_FINGER_ORDER)
    rh_idx = [7 + i for i in DEX3_TO_HUMANO_FINGER_ORDER]
    out = np.concatenate(
        (p34[:, 0:22], hq[:, lh_idx], p34[:, 22:29], hq[:, rh_idx], p34[:, 31:34]),
        axis=1,
    ).astype(np.float32, copy=False)
    return out[0] if single else out


def _quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert unit quaternions [..., 4] (w, x, y, z) to rotation matrices [..., 3, 3]."""
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("Zero-norm quaternion encountered.")
    q = q / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def _yaw_matrix_from_pose(pose: np.ndarray) -> np.ndarray:
    """Return R_z(yaw) matching `vla_chunk._anchor` exactly (pure NumPy)."""
    p = np.asarray(pose, dtype=np.float64)
    if p.shape != (7,) or not np.isfinite(p).all():
        raise ValueError("Expected finite measured pose in xyz+wxyz order.")
    basis = _quat_wxyz_to_matrix(p[3:])
    if float(np.linalg.norm(basis[:2, 0])) < 1e-8:
        yaw = float(np.arctan2(-basis[0, 1], basis[1, 1]))
    else:
        yaw = float(np.arctan2(basis[1, 0], basis[0, 0]))
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def encode_chunk_numpy(
    cmd: np.ndarray,
    hand: np.ndarray,
    measured_pelvis: np.ndarray,
    *,
    yaw_anchor: np.ndarray | None = None,
) -> np.ndarray:
    """Pure-NumPy equivalent of `partymimic.evokeypoint.vla_chunk.encode_chunk`.

    Anchors horizontal XY to `cmd[0, 0, :2]` (chunk-start commanded pelvis XY -> exact 0
    in frame 0), rotates XY and all 6 body orientations by `R_z(measured_pelvis_yaw)^T`,
    preserves world Z, drops unused head XYZ, and packs 53D:
    `[pelvis_xyz(3), pelvis_rot6(6), head_rot6(6), lw(9), rw(9), la(9), ra(9), hand(2)]`.
    """
    poses = np.asarray(cmd, dtype=np.float64)
    if (
        poses.ndim != 3
        or poses.shape[1:] != (6, 7)
        or not 1 <= len(poses) <= CHUNK_FRAMES
        or not np.isfinite(poses).all()
    ):
        raise ValueError("Expected finite world poses with shape (1..50, 6, 7).")
    hands = np.asarray(hand, dtype=np.float64)
    if (
        hands.shape != (len(poses), 2)
        or not np.isfinite(hands).all()
        or np.any((hands < 0.0) | (hands > 1.0))
    ):
        raise ValueError("Expected finite (T, 2) hand commands in [0, 1].")
    heading = measured_pelvis if yaw_anchor is None else yaw_anchor
    yaw = _yaw_matrix_from_pose(heading)
    pos = poses[..., :3].copy()
    pos[..., :2] -= poses[0, 0, :2]
    pos = pos @ yaw
    world_rot = _quat_wxyz_to_matrix(poses[..., 3:])
    local_rot = np.einsum("ij,...jk->...ik", yaw.T, world_rot)
    rot6 = local_rot[..., :, :2].reshape(len(poses), 6, 6)
    limbs = np.concatenate((pos[:, 2:], rot6[:, 2:]), axis=-1)
    return np.concatenate(
        (pos[:, 0], rot6[:, 0], rot6[:, 1], limbs.reshape(len(poses), 36), hands),
        axis=-1,
    )


def register_sparse5_action_space():
    """Register `id=6: robot_partymimic_sparse5` into `lambda0.models.action_specs`."""
    from lambda0.models import action_specs

    if ACTION_SPACE_ID in action_specs.ACTION_SPACE_SPECS:
        existing = action_specs.ACTION_SPACE_SPECS[ACTION_SPACE_ID]
        if existing.name != ACTION_SPACE_NAME or existing.action_dim != ACTION_DIM:
            raise ValueError(
                f"Conflicting action space at id={ACTION_SPACE_ID}: {existing}"
            )
        return existing

    spec = action_specs.ActionSpaceSpec(
        id=ACTION_SPACE_ID,
        name=ACTION_SPACE_NAME,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        blocks=(
            action_specs.ActionBlockSpec("pelvis_pos", 0, 3),
            action_specs.ActionBlockSpec("pelvis_rot6d", 3, 9),
            action_specs.ActionBlockSpec("head_rot6d", 9, 15),
            action_specs.ActionBlockSpec("left_wrist_pos", 15, 18),
            action_specs.ActionBlockSpec("left_wrist_rot6d", 18, 24),
            action_specs.ActionBlockSpec("right_wrist_pos", 24, 27),
            action_specs.ActionBlockSpec("right_wrist_rot6d", 27, 33),
            action_specs.ActionBlockSpec("left_ankle_pos", 33, 36),
            action_specs.ActionBlockSpec("left_ankle_rot6d", 36, 42),
            action_specs.ActionBlockSpec("right_ankle_pos", 42, 45),
            action_specs.ActionBlockSpec("right_ankle_rot6d", 45, 51),
            action_specs.ActionBlockSpec("hand_action", 51, 53),
        ),
    )
    action_specs.ACTION_SPACE_SPECS[spec.id] = spec
    action_specs.ACTION_SPACE_NAME_TO_ID[spec.name] = spec.id
    return spec


def _list_col(column, width: int, name: str) -> np.ndarray:
    array = column.combine_chunks()
    if array.null_count:
        raise ValueError(f"{name} contains null values.")
    values = array.values.to_numpy(zero_copy_only=False)
    if values.size != len(array) * width:
        raise ValueError(
            f"{name} must contain {width} values per row, got {values.size} across {len(array)} rows."
        )
    matrix = np.asarray(values, dtype=np.float32).reshape(len(array), width)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values.")
    return matrix


def load_sparse5_parquet(path: Path) -> dict[str, np.ndarray]:
    """Load synchronized world commands, 46D HUMANO-canonical proprio, measured pelvis, IMPEL, and task_index."""
    import pyarrow.parquet as pq

    cols = [
        "obs.proprio",
        "obs.hand_q",
        "obs.meas_pelvis_pose_w",
        "cmd.ref_kp_pose_w",
        "cmd.hand_action",
        "label.impel_engagement",
        "meta.stage_id",
        "task_index",
    ]
    table = pq.read_table(path, columns=cols, memory_map=True)
    n = len(table)
    p34 = _list_col(table["obs.proprio"], RAW_PROPRIO_DIM, "obs.proprio")
    hq14 = _list_col(table["obs.hand_q"], HAND_Q_DIM, "obs.hand_q")
    return {
        "proprio": compose_humano46_proprio(p34, hq14),
        "proprio_34": p34,
        "hand_q": hq14,
        "meas_pelvis": _list_col(
            table["obs.meas_pelvis_pose_w"], 7, "obs.meas_pelvis_pose_w"
        ),
        "cmd_ref_kp": _list_col(
            table["cmd.ref_kp_pose_w"], 42, "cmd.ref_kp_pose_w"
        ).reshape(n, 6, 7),
        "cmd_hand": _list_col(table["cmd.hand_action"], 2, "cmd.hand_action"),
        "impel": _list_col(
            table["label.impel_engagement"], IMPEL_DIM, "label.impel_engagement"
        ),
        "stage_id": np.asarray(
            table["meta.stage_id"].to_numpy(zero_copy_only=False), dtype=np.int32
        ),
        "task_index": np.asarray(
            table["task_index"].to_numpy(zero_copy_only=False), dtype=np.int64
        ),
    }


def _make_handler_class():
    try:
        import av
        import torch
        from PIL import Image
        from lambda0.data.domain_handler.base import DomainHandler
        from lambda0.data.normalization import DatasetNormalizer
        from lambda0.data.video import decode
        from lambda0.models.action_specs import get_action_space_spec
    except ImportError:
        return None

    register_sparse5_action_space()

    class Sparse5ParquetHandler(DomainHandler):
        """OpenLambda handler for PartyMimic Sparse5 50x53D hybrid-anchored chunks.

        Key differences from upstream generic `ParquetEpisodeHandler`:
          1. Samples actions starting at current observation tick `j = 0` (`index .. index+H-1`),
             NOT `index + 1`.
          2. Computes hybrid chunk anchoring (`cmd_pelvis_xy(index)` + `meas_pelvis_yaw(index)`
             + world Z) on the fly from raw world-frame `cmd.ref_kp_pose_w`.
          3. Marks repeated tail padding rows (`index + j >= T`) explicitly as `False` in
             `action_valid_mask` (never reusing the terminal frame's valid mask).
        """

        def __init__(self, meta: dict[str, Any], num_views: int) -> None:
            super().__init__(meta, num_views)
            register_sparse5_action_space()
            self.spec = get_action_space_spec(meta["action_space"])
            if (
                self.spec.name != ACTION_SPACE_NAME
                or self.spec.action_dim != ACTION_DIM
                or self.spec.proprio_dim != PROPRIO_DIM
            ):
                raise ValueError(
                    f"Sparse5ParquetHandler requires {ACTION_SPACE_NAME} "
                    f"({PROPRIO_DIM}D/{ACTION_DIM}D), got {self.spec}."
                )
            self.root = Path(str(meta["root_path"]))
            self.video_key = str(meta.get("video_key", "observation.images.ego_view"))
            self.task_map: dict[int, str] = {}
            tasks_file = self.root / "meta" / "tasks.jsonl"
            if tasks_file.is_file():
                for line in tasks_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        entry = json.loads(line)
                        self.task_map[int(entry["task_index"])] = str(
                            entry["task"]
                        ).strip()
            normalization_path = meta.get("normalization_path")
            normalization_contract = meta.get("normalization_contract")
            if (normalization_path is None) != (normalization_contract is None):
                raise ValueError(
                    "normalization_path and normalization_contract must be declared together."
                )
            self.normalizer = None
            if normalization_path is not None:
                path = Path(str(normalization_path))
                if not path.is_absolute():
                    path = self.root / path
                self.normalizer = DatasetNormalizer(
                    path,
                    str(meta["dataset_name"]),
                    expected_action_space=self.spec.name,
                    expected_coordinate_contract=str(meta["coordinate_contract"]),
                    expected_normalization_contract=str(normalization_contract),
                    action_dim=self.spec.action_dim,
                    proprio_dim=self.spec.proprio_dim,
                )

        def _episode_entry(self, traj_idx: int) -> dict[str, Any]:
            episodes = self.meta.get("_episodes", self.meta["datalist"])
            return episodes[traj_idx]

        def _load_episode(self, traj_idx: int):
            item = self._episode_entry(traj_idx)
            episode_index = int(item["episode_index"])
            chunk = episode_index // int(self.meta.get("chunks_size", 1000))
            parquet_path = self.root / self.meta["data_path"].format(
                episode_chunk=chunk,
                episode_index=episode_index,
            )
            video_path = self.root / self.meta["video_path"].format(
                episode_chunk=chunk,
                episode_index=episode_index,
                video_key=self.video_key,
            )
            data = load_sparse5_parquet(parquet_path)
            return item, video_path, data

        def _instruction_at(
            self,
            item: dict[str, Any],
            task_indices: np.ndarray,
            index: int,
            lang_aug_map: dict[str, list[str]] | None,
        ) -> str:
            tidx = int(task_indices[index])
            task = self.task_map.get(tidx)
            if not task:
                tasks = item.get("tasks")
                task = (
                    str(tasks[0]).strip()
                    if tasks
                    else "Perform the humanoid manipulation task."
                )
            return (
                random.choice(lang_aug_map[task])
                if lang_aug_map and task in lang_aug_map
                else task
            )

        def candidate_timestep_count(
            self,
            episode_index: int,
            *,
            num_actions: int,
        ) -> int:
            if num_actions <= 0:
                raise ValueError("num_actions must be positive.")
            return max(0, int(self._episode_entry(episode_index)["length"]))

        def _build_sample(
            self,
            *,
            index: int,
            frame: np.ndarray,
            data: dict[str, np.ndarray],
            instruction: str,
            num_actions: int,
            image_aug,
        ) -> dict[str, Any]:
            frame_count = len(data["proprio"])
            raw_indices = np.arange(index, index + num_actions, dtype=np.int64)
            in_episode = raw_indices < frame_count
            clamped = np.minimum(raw_indices, frame_count - 1)

            raw_action = encode_chunk_numpy(
                data["cmd_ref_kp"][clamped],
                data["cmd_hand"][clamped],
                data["meas_pelvis"][index],
            ).astype(np.float32)
            target_valid = np.broadcast_to(
                in_episode[:, None], (num_actions, ACTION_DIM)
            ).copy()
            proprio = data["proprio"][index].copy()
            proprio_valid = np.ones(PROPRIO_DIM, dtype=bool)
            impel = data["impel"][clamped].copy()
            impel[~in_episode] = 0.0

            if self.normalizer is not None:
                proprio = self.normalizer.normalize_proprio(proprio, proprio_valid)
                target_action = self.normalizer.normalize_action(
                    raw_action, target_valid
                )
            else:
                target_action = raw_action.copy()
                target_action[~target_valid] = 0.0

            image = image_aug(Image.fromarray(frame))
            views = [image] + [
                torch.zeros_like(image) for _ in range(max(0, self.num_views - 1))
            ]
            image_mask = torch.zeros(self.num_views, dtype=torch.bool)
            image_mask[0] = True
            return {
                "language_instruction": instruction,
                "image_input": torch.stack(views),
                "image_mask": image_mask,
                "proprio": torch.from_numpy(proprio),
                "proprio_valid_mask": torch.from_numpy(proprio_valid),
                "action": torch.from_numpy(target_action),
                "action_valid_mask": torch.from_numpy(target_valid),
                "impel_engagement": torch.from_numpy(impel),
                "impel_valid_mask": torch.from_numpy(in_episode.copy()),
                "stage_id": int(data["stage_id"][index]),
                "sample_index": index,
            }

        def sample_episode(
            self,
            episode_index: int,
            *,
            num_actions: int,
            image_aug,
            lang_aug_map: dict[str, list[str]] | None,
            sample_index: int | None = None,
        ) -> dict[str, Any] | None:
            item, video_path, data = self._load_episode(episode_index)
            frame_count = len(data["proprio"])
            if frame_count < 1:
                return None
            if sample_index is None:
                index = random.randrange(frame_count)
            else:
                index = int(sample_index)
                if not 0 <= index < frame_count:
                    raise IndexError(
                        f"Sample index {index} outside [0,{frame_count - 1})."
                    )
            frame = decode(video_path, [index])[0]
            instruction = self._instruction_at(
                item, data["task_index"], index, lang_aug_map
            )
            return self._build_sample(
                index=index,
                frame=frame,
                data=data,
                instruction=instruction,
                num_actions=num_actions,
                image_aug=image_aug,
            )

        def iter_episode(
            self,
            traj_idx: int,
            *,
            num_actions: int,
            training: bool,
            image_aug,
            lang_aug_map: dict[str, list[str]] | None,
            **kwargs,
        ):
            item, video_path, data = self._load_episode(traj_idx)
            frame_count = len(data["proprio"])
            if frame_count < 1:
                return
            container = av.open(str(video_path), options={"threads": "2"})
            decoded = 0
            try:
                for index, frame in enumerate(container.decode(video=0)):
                    decoded = index + 1
                    if index >= frame_count:
                        break
                    instruction = self._instruction_at(
                        item, data["task_index"], index, lang_aug_map
                    )
                    yield self._build_sample(
                        index=index,
                        frame=frame.to_ndarray(format="rgb24"),
                        data=data,
                        instruction=instruction,
                        num_actions=num_actions,
                        image_aug=image_aug,
                    )
            finally:
                container.close()
            if decoded < frame_count:
                raise ValueError(
                    f"Video ended at frame {decoded}, expected {frame_count}: {video_path}"
                )

        def iter_validation_episode(
            self,
            episode_index: int,
            *,
            num_actions: int,
            samples_per_episode: int,
            image_aug,
            lang_aug_map: dict[str, list[str]] | None,
        ):
            if samples_per_episode <= 0:
                raise ValueError("samples_per_episode must be positive.")
            item, video_path, data = self._load_episode(episode_index)
            frame_count = len(data["proprio"])
            if frame_count < 1:
                return
            sample_count = min(samples_per_episode, frame_count)
            offsets = np.minimum(
                (
                    (np.arange(sample_count, dtype=np.float64) + 0.5)
                    * frame_count
                    / sample_count
                ).astype(np.int64),
                frame_count - 1,
            )
            indices = [int(offset) for offset in offsets]
            frames = decode(video_path, indices)
            for index, frame in zip(indices, frames, strict=True):
                instruction = self._instruction_at(
                    item, data["task_index"], index, None
                )
                yield self._build_sample(
                    index=index,
                    frame=frame,
                    data=data,
                    instruction=instruction,
                    num_actions=num_actions,
                    image_aug=image_aug,
                )

    return Sparse5ParquetHandler


Sparse5ParquetHandler = _make_handler_class()

__all__ = [
    "ACTION_DIM",
    "ACTION_SPACE_ID",
    "ACTION_SPACE_NAME",
    "CHUNK_FRAMES",
    "COORDINATE_CONTRACT",
    "IMPEL_DIM",
    "NORMALIZATION_CONTRACT",
    "PROPRIO_DIM",
    "Sparse5ParquetHandler",
    "encode_chunk_numpy",
    "load_sparse5_parquet",
    "register_sparse5_action_space",
]
