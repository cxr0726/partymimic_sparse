"""Frozen PartyMimic Sparse5 adapter for native MuJoCo at 50 Hz."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from .scene import BODY_NAMES, A3Scene


class Sparse5Controller:
    def __init__(self, onnx: Path | str, scene: A3Scene, *, predictor=None):
        self.scene = scene
        onnx = Path(onnx)
        cfg = yaml.safe_load(onnx.with_suffix(".yaml").read_text())
        if (
            cfg["interface"]["name"] != "sparse5"
            or tuple(cfg["motion"]["body_names"]) != BODY_NAMES
            or tuple(cfg["policy_joint_names"]) != tuple(scene.robot.joint_names)
        ):
            raise ValueError("Expected a G1 deploy sparse5 ONNX and its matching YAML")
        self.default_q = np.asarray(
            [cfg["default_joint_pos"][j] for j in scene.robot.joint_names]
        )
        np.testing.assert_allclose(self.default_q, scene.default_q)
        np.testing.assert_allclose(
            [cfg["action_scale"][j] for j in scene.robot.joint_names], scene.scale
        )
        if predictor is None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(onnx), options, providers=["CPUExecutionProvider"]
            )
            dims = {i.name: i.shape for i in self.session.get_inputs()}
            predictor = self._onnx_action
        else:
            dims = {
                name: [size]
                for name, size in zip(("proprio", "root_quat_hist", "ref_kp"), predictor.widths, strict=True)
            }
        self.predict = predictor
        self.history = dims["proprio"][0] // 93
        self.future = dims["ref_kp"][0] // 42 - 1
        if dims != {
            "proprio": [self.history * 93],
            "root_quat_hist": [self.history * 8],
            "ref_kp": [(self.future + 1) * 42],
        }:
            raise ValueError(f"Unexpected deploy input dimensions: {dims}")
        self.reset()

    def _onnx_action(self, proprio, orientation, reference):
        return self.session.run(["action"], {
            "proprio": proprio, "root_quat_hist": orientation, "ref_kp": reference,
        })[0]

    def reset(self):
        self.proprio = np.zeros((self.history, 93), np.float32)
        self.orientations = np.zeros((self.history, 8), np.float32)
        self.previous = np.zeros(29, np.float32)
        self.fresh = True

    def snapshot(self):
        return (
            self.proprio.copy(),
            self.orientations.copy(),
            self.previous.copy(),
            self.fresh,
        )

    def restore(self, snapshot):
        proprio, orientations, previous, self.fresh = snapshot
        self.proprio[:] = proprio
        self.orientations[:] = orientations
        self.previous[:] = previous

    def act(self, ref_window):
        ref = np.asarray(ref_window, dtype=np.float32)
        if ref.shape != (self.future + 1, 6, 7) or not np.isfinite(ref).all():
            raise ValueError(
                f"Expected finite world-frame xyz+wxyz ({self.future + 1},6,7)"
            )
        s = self.scene
        d = s.data
        proprio = np.concatenate(
            (
                d.qpos[s.q_indices] - self.default_q,
                d.qvel[s.v_indices],
                d.qvel[s.root_vadr + 3 : s.root_vadr + 6],
                -d.xmat[s.body_ids[0]].reshape(3, 3)[2],
                self.previous,
            )
        )
        orientations = np.concatenate((d.xquat[s.body_ids[0]], ref[0, 0, 3:]))
        # The first observation fills the history exactly as in TrackingSim.reset.
        if self.fresh:
            self.proprio[:] = proprio
            self.orientations[:] = orientations
            self.fresh = False
        else:
            self.proprio[:-1] = self.proprio[1:]
            self.orientations[:-1] = self.orientations[1:]
            self.proprio[-1] = proprio
            self.orientations[-1] = orientations
        action = self.predict(self.proprio.ravel(), self.orientations.ravel(), ref.ravel())
        if not np.isfinite(action).all():
            raise FloatingPointError("Nonfinite sparse5 action")
        self.previous[:] = action
        return action
