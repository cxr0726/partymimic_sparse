"""Clock and data-contract tests independent of HuScale downloads and GPU drivers."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np

from partymimic.evokeypoint.openlambda_adapter import (
    encode_chunk_numpy,
    load_sparse5_parquet,
)
from partymimic.evokeypoint.t2 import export
from partymimic.evokeypoint.t2.replay import (
    STAGE_NAMES,
    certify,
    load_reference,
    save_reference,
    verify_reference,
)
from partymimic.evokeypoint.t2.scene import T2Scene
from partymimic.evokeypoint.vla_chunk import ReplayChunkSource
from partymimic.g1.g1_constants import G1_JOINT_NAMES


class _Scene:
    """Moving kinematic test fixture with a real MuJoCo integration snapshot and FK."""

    keypoints, restore, snapshot = T2Scene.keypoints, T2Scene.restore, T2Scene.snapshot
    state_spec = mj.mjtState.mjSTATE_INTEGRATION
    robot = SimpleNamespace(joint_names=G1_JOINT_NAMES)
    root_qadr = root_vadr = 0
    q_indices = np.arange(7, 36)
    v_indices = np.arange(6, 35)
    body_ids = np.arange(1, 7)
    hand_q = np.arange(36, 50).reshape(2, 7)
    hand_closed = np.arange(1, 15).reshape(2, 7) / 15

    def __init__(self):
        names = G1_JOINT_NAMES + [f"finger_{i}" for i in range(14)]
        links = "".join(
            f'<body pos="0 0 {i / 20}"><joint name="{name}"/><geom size=".01"/></body>'
            for i, name in enumerate(names, 1)
        )
        self.model = mj.MjModel.from_xml_string(
            '<mujoco><option timestep=".005"/><worldbody><body pos="1 0 1">'
            '<freejoint/><geom size=".01"/><camera name="ego"/>'
            + links
            + "</body></worldbody></mujoco>"
        )
        self.data = mj.MjData(self.model)
        mj.mj_forward(self.model, self.data)

    def step(self, action, hands):
        self.data.qpos[0] += 0.125
        self.data.qpos[self.hand_q] = hands[:, None] * self.hand_closed
        mj.mj_forward(self.model, self.data)


class _Controller:
    future = 10

    def reset(self):
        self.t = 0

    def snapshot(self):
        return self.t

    def restore(self, t):
        self.t = t

    def act(self, window):
        self.t += 1
        return window[0]


def _evaluate(scene, controller, steps):
    for window, target in steps:
        scene.step(controller.act(window), target)
    return {"accepted": True, "ticks": controller.t}


class T2ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / "run"
        self.path = self.run / "reference_1d.npz"
        self.scene, self.controller = _Scene(), _Controller()
        self.controller.reset()
        self.initial = self.scene.snapshot()
        n = 37
        self.cmd = np.tile(self.scene.keypoints(), (n, 1, 1))
        self.hand = np.column_stack((np.zeros(n), np.linspace(0, 1, n)))
        self.witness = np.tile(self.scene.data.qpos[:36], (n, 1))
        self.stages = np.arange(n) * len(STAGE_NAMES) // n
        self.qpos = []
        for h in self.hand:
            self.scene.step(None, h)
            self.qpos.append(self.scene.data.qpos.copy())
        self.qpos = np.asarray(self.qpos)

    def _certify(self, evaluate=_evaluate):
        return certify(
            self.scene,
            self.controller,
            self.initial,
            self.cmd,
            self.hand,
            self.witness,
            evaluate,
            expected_qpos=self.qpos,
        )

    def _save(self, cert):
        save_reference(
            self.path,
            self.scene,
            self.initial,
            self.cmd,
            self.hand,
            self.witness,
            self.qpos,
            self.stages,
            cert,
        )

    def test_oracle_clocks_fk_and_snapshot_restore(self):
        before = self.scene.snapshot()
        self.controller.t = 42
        cert = self._certify()
        self.assertTrue(cert["accepted"])
        self.assertEqual(cert["max_qpos_error"], 0)
        for name, count in (("50_15", 3), ("50_20", 2)):
            variant = cert["vla_replay"]["variants"][name]
            self.assertEqual(variant["chunks"], count)
            self.assertEqual(variant["task"]["ticks"], len(self.cmd))
        np.testing.assert_array_equal(self.scene.snapshot(), before)
        self.assertEqual(self.controller.t, 42)
        self._save(cert)
        self.assertTrue(
            verify_reference(self.path, self.scene, self.controller, _evaluate)[
                "accepted"
            ]
        )
        self.witness[1, 0] += 0.1
        self.assertFalse(self._certify()["accepted"])

    def test_rejects_qpos_drift_and_failed_second_oracle(self):
        self.qpos[-1, -1] += 1e-9
        self.assertFalse(self._certify()["deterministic"])
        self.qpos[-1, -1] -= 1e-9
        passed = iter((True, True, False))

        def evaluate(*args):
            return {**_evaluate(*args), "accepted": next(passed)}

        cert = self._certify(evaluate)
        self.assertFalse(cert["vla_replay"]["variants"]["50_20"]["passed"])
        with self.assertRaisesRegex(ValueError, "both Oracle"):
            self._save(cert)
        self.assertFalse(self.path.exists())

    def test_rejects_shifted_pelvis_observations(self):
        self._save(self._certify())
        with np.load(self.path) as z:
            packet = dict(z)
        packet["obs_meas_pelvis_pose_w"] = self.qpos[:, :7]
        np.savez(self.path, **packet)
        with self.assertRaisesRegex(ValueError, "out of sync"):
            load_reference(self.path, self.scene)

    def test_impel_contacts_count_bottle_wrist_and_ground(self):
        parts = [(2, "right"), (3, "right"), (5, "left"), (-1, "world"), (-1, "bottle")]
        pairs = [(0, 4), (4, 1), (2, 3), (0, 1), (3, 4)]
        scene = SimpleNamespace(
            model=None,
            geom_part=parts,
            data=SimpleNamespace(
                contact=[SimpleNamespace(geom1=i, geom2=j) for i, j in pairs]
            ),
        )

        def force(model, data, i, wrench):
            wrench[0] = [1, 2, 200, 1000, 1000][i]

        with patch.object(export.mj, "mj_contactForce", force):
            contacts = export._contacts(scene)
        self.assertEqual(contacts["object_hand_N"], 3)
        np.testing.assert_array_equal(contacts["foot_ground_N"], [200, 0])
        np.testing.assert_array_equal(contacts["forces"], [0, 0, 1, 2, 0, 200])

    def test_parquet_ego_and_unpadded_stats(self):
        cert = self._certify()
        self._save(cert)
        report = dict(cert, anchors={}, instruction="Move the test fixture")
        (self.run / "report.json").write_text(json.dumps(report))
        root = self.run.parent / "dataset"
        with (
            patch.object(export, "T2Scene", return_value=self.scene),
            patch.object(export, "Sparse5Controller", return_value=self.controller),
            patch.object(export.mj, "Renderer") as renderer,
        ):
            camera = renderer.return_value.__enter__.return_value
            camera.render.return_value = np.zeros((360, 640, 3), np.uint8)
            result = export.export_t2_dataset([self.run], out_root=root)
        n = len(self.cmd)
        self.assertEqual(camera.render.call_count, n)
        self.assertEqual(result["valid_action_rows"], n * (n + 1) // 2)
        info = json.loads((root / "meta/info.json").read_text())
        self.assertEqual(info["features"]["meta.stage_id"]["names"], list(STAGE_NAMES))
        data = load_sparse5_parquet(root / result["episodes"][0]["parquet"])
        self.assertEqual(data["proprio"].shape, (n, 46))
        np.testing.assert_allclose(data["proprio_34"][1:, 29:31], self.hand[:-1])
        np.testing.assert_array_equal(data["stage_id"], self.stages)
        source = ReplayChunkSource(self.path)
        np.testing.assert_allclose(data["meas_pelvis"], source.measured)
        for t in (0, 10, n - 1):
            labels, mask = source.action_chunk(t)
            actual = encode_chunk_numpy(
                data["cmd_ref_kp"][t:], data["cmd_hand"][t:], data["meas_pelvis"][t]
            )
            self.assertEqual(actual.shape, (n - t, 53))
            np.testing.assert_allclose(actual, labels[mask], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
